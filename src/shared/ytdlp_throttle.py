import subprocess
import sys
import threading
import time

from enum import Enum, auto

from shared import config, shutdown

_launch_lock = threading.Lock()
_last_launch = 0.0
_backoff_interval = 0.0
_MAX_BACKOFF_INTERVAL = 16.0

JS_RUNTIMES_OPT = {"deno": {"path": None}, "node": {"path": None}}


class YtdlpErrorKind(Enum):
    INTERRUPTED = auto()
    TERMINAL = auto()
    RATE_LIMIT = auto()
    BOT_OR_CLIENT = auto()


_BOT_WALL_MESSAGES = (
    "sign in to confirm you're not a bot",
    "youtube is requiring a captcha challenge before playback",
)
_TERMINAL_MESSAGES = (
    "private video", "this video is private",
    "this video has been removed", "removed by the uploader",
    "account associated with this video has been terminated", "copyright claim",
    "members-only", "not available in your country", "not made this video available in your country",
    "ffmpeg is not installed", "ffprobe and ffmpeg not found", "incomplete youtube id",
)
# A scheduled Premiere or live event has no media yet, but it will once it airs.
_NOT_AIRED_MESSAGES = ("premieres in", "live event will begin")
_RATE_LIMIT_MESSAGES = (
    "http error 429", "too many requests", "try again later", "rate limit", "rate-limited",
)


def is_bot_wall(message: str) -> bool:
    return any(pattern in message.lower().replace("’", "'") for pattern in _BOT_WALL_MESSAGES)


def is_not_aired(message: str) -> bool:
    return any(pattern in message.lower() for pattern in _NOT_AIRED_MESSAGES)


def classify_ytdlp_error(
    stderr_or_msg: str, *, shutdown_requested: bool = False,
) -> YtdlpErrorKind:
    message = stderr_or_msg.lower().replace("’", "'")
    if shutdown_requested or "interrupted by user" in message or "keyboardinterrupt" in message:
        return YtdlpErrorKind.INTERRUPTED
    if any(pattern in message for pattern in _RATE_LIMIT_MESSAGES):
        return YtdlpErrorKind.RATE_LIMIT
    if is_bot_wall(message) or "confirm your age" in message:
        return YtdlpErrorKind.BOT_OR_CLIENT
    if any(pattern in message for pattern in _TERMINAL_MESSAGES) or is_not_aired(message):
        return YtdlpErrorKind.TERMINAL
    if "video unavailable" in message and not any(
        marker in message for marker in ("sabr", "only images are available", "requested format is not available")
    ):
        return YtdlpErrorKind.TERMINAL
    return YtdlpErrorKind.BOT_OR_CLIENT


_SETTINGS = {
    "DOWNLOAD_ATTEMPT_TIMEOUT": config.ytdlp_download_attempt_timeout,
    "COOKIES_BROWSER": config.ytdlp_cookies_browser,
    # A cookie file works when the browser profile is locked or encrypted.
    "COOKIES_FILE": config.ytdlp_cookies_file,
    "POT_PROVIDER_BASE_URL": config.ytdlp_pot_base_url,
}


def __getattr__(name):
    if name in _SETTINGS:
        return _SETTINGS[name]()
    raise AttributeError(name)


_module = sys.modules[__name__]


def note_rate_limit() -> None:
    global _backoff_interval
    with _launch_lock:
        base = config.ytdlp_min_request_interval()
        max_backoff = max(_MAX_BACKOFF_INTERVAL, base * 8)
        _backoff_interval = min(max_backoff, 2 * max(1.0, base, _backoff_interval))


def note_success() -> None:
    global _backoff_interval
    with _launch_lock:
        _backoff_interval *= 0.75
        if _backoff_interval <= max(config.ytdlp_min_request_interval(), 0.1):
            _backoff_interval = 0.0


def throttle() -> None:
    """Claim the next launch slot at the current request interval."""
    global _last_launch
    while not shutdown.requested():
        with _launch_lock:
            interval = max(config.ytdlp_min_request_interval(), _backoff_interval)
            now = time.monotonic()
            wait = _last_launch + interval - now
            if wait <= 0:
                _last_launch = now
                return
        time.sleep(min(wait, 0.25))


def ytdlp_cmd(*args: str) -> list[str]:
    """Run yt-dlp with the active Python environment's plugins."""
    return [
        sys.executable, "-m", "yt_dlp",
        "--js-runtimes", "deno", "--js-runtimes", "node",
        *args,
    ]


def _interrupted_result() -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 1, "", "Interrupted by user")


def run_attempt(*args: str) -> subprocess.CompletedProcess:
    """Run one yt-dlp request and preserve stderr even on a timeout."""
    throttle()
    if shutdown.requested():
        return _interrupted_result()
    command = ytdlp_cmd(*pot_extractor_args(), *args)
    timeout = config.ytdlp_download_attempt_timeout()
    try:
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return subprocess.CompletedProcess(
            command, 1, "", f"{stderr}\n(timeout) yt-dlp exceeded {timeout:.0f}s",
        )


def attempt_error(result: subprocess.CompletedProcess) -> YtdlpErrorKind | None:
    stopping = shutdown.requested()
    if not result.returncode and not stopping:
        note_success()
        return None
    kind = classify_ytdlp_error(result.stderr or "", shutdown_requested=stopping)
    if kind is YtdlpErrorKind.RATE_LIMIT:
        note_rate_limit()
    return kind


def run_with_fallback(attempt, *, clients=None, cookies=None):
    """Run default, alternate clients, and cookies until an attempt succeeds or must stop."""
    def attempts():
        yield []
        for client in (clients or download_fallback_clients)():
            yield ["--extractor-args", f"youtube:player_client={client}"]
        if args := (cookies or cookie_args)():
            yield args

    for args in attempts():
        if shutdown.requested():
            return _interrupted_result(), YtdlpErrorKind.INTERRUPTED
        result = attempt(args)
        kind = attempt_error(result)
        if kind is not YtdlpErrorKind.BOT_OR_CLIENT:
            return (_interrupted_result() if kind is YtdlpErrorKind.INTERRUPTED else result), kind
    return result, kind


def run_ytdlp(*args: str) -> subprocess.CompletedProcess:
    result, _ = run_with_fallback(lambda extra: run_attempt(*extra, *args))
    result.check_returncode()
    return result


# Alternate guest client used when the default client rotation fails.
DOWNLOAD_FALLBACK_CLIENTS = ["web_embedded"]


def download_fallback_clients() -> list[str]:
    """Player-client fallbacks available after the default client rotation."""
    return list(DOWNLOAD_FALLBACK_CLIENTS)


def quality_upgrade_clients() -> list[str]:
    """Player-client fallbacks that can upgrade a low-resolution cached clip."""
    return list(DOWNLOAD_FALLBACK_CLIENTS)


def cookie_args() -> list[str]:
    """yt-dlp CLI args for the cookies fallback tier: a cookies.txt file
    if one's configured, else falling back to reading the browser's own
    (often locked/undecryptable) cookie store directly."""
    cookies_file = _module.COOKIES_FILE
    if cookies_file:
        return ["--cookies", cookies_file]
    if browser := _module.COOKIES_BROWSER:
        return ["--cookies-from-browser", browser]
    return []


def pot_extractor_args() -> list[str]:
    """Extra --extractor-args when the POT server isn't on the default URL.

    Empty when using the plugin default (127.0.0.1:4416) so we don't pass
    a redundant arg on every call. Non-default base_url is required for
    the HTTP provider to find the server.
    """
    base_url = _module.POT_PROVIDER_BASE_URL
    if base_url.rstrip("/") == config.DEFAULT_POT_BASE_URL:
        return []
    return ["--extractor-args", f"youtubepot-bgutilhttp:base_url={base_url}"]
