# SongRanking

SongRanking tracks music video views by genre, computes music charts, renders 16:9 countdown videos and 9:16 YouTube Shorts, generates thumbnails, and uploads finished videos to YouTube.

## Table of contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Commands](#commands)
- [Charts configuration](#charts-configuration)
- [Channel curation and genres](#channel-curation-and-genres)
- [Git-synced registry database](#git-synced-registry-database)
- [YouTube upload and thumbnails](#youtube-upload-and-thumbnails)
- [Song grouping and audits](#song-grouping-and-audits)
- [API spend safeguards](#api-spend-safeguards)
- [Clip selection and yt-dlp fallback](#clip-selection-and-yt-dlp-fallback)
- [Tuning worker pools](#tuning-worker-pools)
- [Data files](#data-files)
- [Tests](#tests)
- [License and policies](#license-and-policies)

## Overview

SongRanking has four stages:

1. **Discovery and registry** (`src/registry/`): Discovers genre channels from Wikidata and manual YAML lists, indexes official music uploads through the YouTube Data API, groups uploads of the same song so their views combine into one entry, and records daily view snapshots in a git-synced SQLite registry.
2. **Chart engine** (`src/charts.py`): Computes named charts from `data/charts.yaml` by all-time views (`cumulative`), views gained over a rolling window (`gained`), or release date (`newest`).
3. **Render pipeline** (`src/render/`): Downloads high-resolution clips, selects sung-chorus sections using loudness profiles, SponsorBlock exclusions, replay heatmaps, and optional YAMNet audio classification, renders 16:9 long-form videos with intro and outro bookends or 9:16 vertical Shorts, and generates 1280x720 thumbnails.
4. **YouTube uploader** (`src/shared/youtube_upload.py`): Uploads rendered MP4 files through the YouTube Data API v3 with OAuth 2.0 Desktop App credentials, chapter timestamps, song links, tags, custom thumbnails, and scheduled publish times.

```
Wikidata   -+
manual YAML +-> discovery.py -> channels table -> catalog.py -> videos + songs
exclude    -+                                                          |
                                                                       v
                                                 snapshot.py -> view_snapshots
                                                                       |
                                                                       v
                                                    charts.py -> ranked song list
                                                                       |
                                                                       v
                    render pipeline -> MP4 + thumbnail -> youtube_upload.py
                    (the render pipeline also accepts `csv` and `search` inputs)
```

## Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) on `PATH`
- [Git](https://git-scm.com/) for registry sync (`sync`, `pull`, `push`)
- [Node.js](https://nodejs.org/) 22+ (optional fallback runtime for yt-dlp; `requirements.txt` installs `yt-dlp[default,deno]` with bundled Deno)

## Setup

```bash
git clone https://github.com/tranbao0/SongRanking.git
cd SongRanking
cp .env.example .env
pip install -r requirements.txt
```

Set these environment variables in `.env`:

- `YOUTUBE_API_KEY`: Required for `sync`; optional for `chart`, `csv`, and `search` (these fall back to yt-dlp when the key is missing or over quota).
- `GEMINI_API_KEY`: Optional; enables Gemini song grouping and bilingual or romanized title cleanup.
- `REGISTRY_DATA_REPO_URL`: Required for `sync`, `pull`, and `push` (see [Git-synced registry database](#git-synced-registry-database)).

## Commands

### Registry sync and chart rendering

```bash
python run.py sync                                  # refresh channels, videos, and snapshots for active genres
python run.py sync --genre kpop                     # refresh one genre (repeatable)
python run.py sync --published-after 2026-12-01     # check only uploads published on or after this date
python run.py sync --no-ai --skip-audit             # skip Gemini grouping and post-sync audit

python run.py chart --name kpop_alltime             # compute and render a chart from data/charts.yaml
python run.py chart --name kpop_alltime --limit 20  # cap the chart at 20 songs
python run.py chart --name kpop_released_today --date 2026-12-06  # render a date-scoped Short
python run.py chart --name kpop_new_week --no-bookends            # skip intro and outro bookends
python run.py chart --name kpop_alltime --debut                   # render the first episode without movement, view gains, or badges, with 1 month on charts per song
```

A `sync` without `--genre` updates every genre already in the registry, or all supported genres when the registry is empty.
`sync` updates the registry without downloading clips or rendering video.

### Thumbnails and YouTube upload

```bash
python run.py thumbnail --chart kpop_new_week
python run.py thumbnail --chart kpop_new_week --date 2026-12-06 --no-remote

python run.py upload assets/clips/kpop_alltime/final_compilation.mp4 --title "Top K-Pop Songs" --tracklist-csv data/charts/kpop_alltime.csv --chart-name kpop_alltime --dry-run
python run.py upload assets/clips/kpop_alltime/final_compilation.mp4 --title "Top K-Pop Songs" --tracklist-csv data/charts/kpop_alltime.csv --chart-name kpop_alltime --privacy unlisted
```

### CSV and search workflows

```bash
python run.py csv                                                 # rank and render data/songs.csv
python run.py csv --limit 10                                      # render the top 10 rows
python run.py csv --file data/charts/kpop_alltime.csv --offline   # rebuild a chart video from its saved CSV values with no live metadata requests

python run.py search --q "blackpink songs" --limit 10             # search YouTube and render results
python run.py clean                                               # clean titles in data/songs.csv in place
```

Render commands (`chart`, `csv`, `search`) accept `--limit`, `--style`, `--clip-duration`, `--header-title`, `--intro-title`, `--download-workers`, `--encode-workers`, `--render-backend`, `--no-bookends`, and `--no-segment-cache`.
`--intro-title` sets the 9:16 Shorts intro title. One value wraps to fit. Repeat the option to set each line.
`search` also accepts `--no-filter` to skip MV title and duration filtering.
Repeat renders reuse encoded song and transition segments from `~/.cache/SongRanking/segments` when all inputs are the same (clip, text, style, fonts, encoder, and ffmpeg build).
`clean-cache` removes segments that no render used for `--unused-days` days.

### Registry maintenance and cache cleanup

```bash
python run.py pull                           # rebuild data/.registry_working.db from the data repo
python run.py push                           # publish data/.registry_working.db to the data repo

python run.py clean-db                       # normalize titles, clean duplicates, and archive legacy non-song rows
python run.py merge-versions --genre kpop    # merge already-grouped version pairs (remix, acoustic, language)
python run.py decouple --genre kpop          # clear song assignments for a genre (writes a local backup first)
python run.py regroup --genre kpop           # run free grouping and the configured CLI audit
python run.py regroup --genre kpop --ai      # run free grouping and Gemini classification
python run.py audit                          # run a grouping audit on data/.registry_working.db
python run.py audit --prompt "..."           # append extra instructions to the audit prompt

python run.py clean-cache                    # preview rebuildable cache, unused clip, and backup cleanup
python run.py clean-cache --apply            # delete planned cache items and record untracked clips
```

Only `sync`, `pull`, and `push` communicate with the remote data repository.
Every other registry command updates `data/.registry_working.db` locally until you run `python run.py push`.
Pass `--yes` to `clean-db`, `merge-versions`, or `decouple` to skip interactive confirmation.

Press `Ctrl+C` once during a run to finish the current step cleanly before exiting.
Press `Ctrl+C` a second time to stop immediately and terminate helper processes.

## Charts configuration

Named charts live in `data/charts.yaml`.
The repository ships with eleven K-pop and J-pop charts (`kpop_alltime`, `kpop_weekly_gainers`, `kpop_newest`, `kpop_new_week`, `kpop_released_today`, `kpop_top_year`, `kpop_songs_of_year`, `kpop_girl_group_songs_of_year`, `kpop_girl_group_acts_of_year`, `jpop_alltime`, and `jpop_newest`).

```yaml
- name: kpop_released_today
  genre: kpop
  metric: cumulative                  # cumulative | gained | newest
  window_days: null                   # rolling days for "gained"; null otherwise
  published_within_days: null         # optional inclusive calendar-day release window
  latest_release_date_only: false     # optional; keep only the newest eligible release date
  target_date_only: true              # optional; match songs released on the target date
  ranked: false                       # true (default) shows ranks, movement, and badges
  required_video_kinds: [mv, live_clip]
  min_unconfirmed_distributor_views: 2000
  views_delta_days: null              # baseline retention in days for overlay views-gained text
  style: style_shorts.json            # template under assets/templates/ or a file path
  clip_duration: 9.0                  # clip length in seconds (default 15.0)
  header_title: "NEW K-POP TODAY"     # header text for vertical layouts
  playback_order: forward             # reverse (default countdown) | forward
  description_links: true             # include original song links in upload descriptions
  limit: 6
```

Each song group selects its representative upload for rendering from its eligible uploads, preferring visual formats and highest views.
`required_video_kinds` accepts `mv`, `live_clip`, `audio`, `performance`, `dance_practice`, `stage`, `lyric`, `visualizer`, and `other`.
For `gained` charts, `window_days` depends on daily snapshot history accumulated by `sync`.

Release-year, category, and act charts use three more keys:

```yaml
- name: kpop_girl_group_acts_of_year
  genre: kpop
  metric: cumulative
  window_days: null
  release_year: current               # current (this KST year) or a four-digit year
  act_category: girl_group            # girl_group | boy_group | female | male | female_solo | male_solo
  entity: act                         # song (default) | act
  views_delta_days: 30
  style: style_acts.json
```

`release_year` keeps songs released in that KST calendar year.
Use `python run.py chart --name kpop_songs_of_year --year 2025` to chart another year.
Each year keeps its own state CSV, `data/charts/<name>-<year>.csv`.
`act_category` keeps songs credited to an act of that category.
Co-billed leads across genders count only toward `female` and `male`.
A `feat.` guest counts toward `female` and `male` but does not change the lead's group or solo category.
Acts listed under `external_acts` in the act types file never make a song a group or solo song.
An act chart ranks acts by the summed views of their qualifying songs and features each act's highest-viewed song.
Songs billed with `x`, `&`, or `(with ...)` credit each act; `feat.` credits only the lead act.
An act chart saves its ranking without a video until its style template exists.
`limit` defaults to 10 for act charts, 50 for category song charts, and 100 for release-year song charts.

## Channel curation and genres

Wikidata (`P2397`) supplies artist channels for each genre.
Official label, distributor, and broadcaster channels are maintained in YAML files under `data/channels/`:

- `data/channels/<genre>_manual.yaml`: Official artist, label, distributor, and broadcaster channels (set `shared: true` on multi-artist channels such as `1theK` or `HYBE LABELS`).
- `data/channels/<genre>_exclude.yaml`: Channel IDs excluded from the genre, removing each channel and its videos from the registry and re-anchoring affected songs.
- `data/channels/<genre>_exclude_artists.yaml`: Artists excluded from shared-channel ingestion and charts.
- `data/channels/<genre>_aliases.yaml`: Solo members, subunits, and stage-name aliases mapped to a tracked artist's display name for shared-channel attribution.
- `data/channels/<genre>_manual_videos.yaml`: Individual pinned video IDs hosted on off-genre channels (such as film studio soundtrack uploads) without indexing the rest of that channel.

Precedence is Wikidata, then manual additions, then exclusions.

To add a new genre:

1. Find the genre's Wikidata QID on [wikidata.org](https://www.wikidata.org) (for example, `Q213665` for K-pop) and add entries for the genre to both `GENRE_QIDS` and `_GENRE_ANCHORS` (`country_qid`, `lang_qid`, and `wiki_prefix`) in `src/registry/providers/wikidata.py`.
2. Create `data/channels/<genre>_manual.yaml` and `data/channels/<genre>_exclude.yaml` using the existing `kpop_*` or `jpop_*` files as templates.
3. Run `python run.py sync --genre <genre>`.
4. Add chart entries for the new genre in `data/charts.yaml`.

## Git-synced registry database

The registry (`channels`, `videos`, `songs`, `view_snapshots`, and `rejected_videos`) is stored as deterministic SQL text in a Git repository (`REGISTRY_DATA_REPO_URL`).
`channels`, `songs`, and `videos` are written in sorted key order, while `view_snapshots` and `rejected_videos` are stored in append-only monthly chunk files.
One writer machine pushes updates and any other machine pulls a read-only copy.

The K-pop registry is public at [DB-SongRanking-K-pop](https://github.com/tranbao0/DB-SongRanking-K-pop) under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.
To pull a read-only copy of the K-pop dataset:

1. Set `REGISTRY_DATA_REPO_URL=https://github.com/tranbao0/DB-SongRanking-K-pop.git` in `.env`.
2. Run `python run.py pull`.

All commands operate on a local SQLite working copy (`data/.registry_working.db`).
`pull` and `sync` save a timestamped pre-pull backup (`data/registry.<timestamp>.pre-pull.db`, retaining the 3 most recent backups) before rebuilding `data/.registry_working.db` from the data repository.
Push local edits with `python run.py push` before running `pull` or `sync`.

To set up your own data repository:

1. Create an empty Git repository.
2. Add `REGISTRY_DATA_REPO_URL=<your-repo-url>` to `.env`.
3. Run `python run.py sync` or `python run.py push` to populate it.

## YouTube upload and thumbnails

`python run.py thumbnail --chart <name>` renders a 1280x720 JPEG thumbnail. It features the first of the five most-viewed songs that shows one main face in sharp focus against a softer background. When no song shows such a face, it features the first of these songs that shows a clear face, or else the most-viewed song. For each song, it uses the frame of the cached chorus clip with the best single face, or the official YouTube thumbnail when the song has no cached clip. Pass `--no-remote` to stay local.

`python run.py upload` uploads rendered videos directly from your computer to the YouTube Data API v3 using the `https://www.googleapis.com/auth/youtube` scope. This scope also lets SongRanking create playlists and add videos to them.

For a landscape video, `python run.py upload` attaches the first thumbnail it finds beside the video: `thumbnail.jpg`, `<video name>-thumb.jpg`, or `<video name>-thumb.png`. Vertical Shorts upload without a custom thumbnail. Use `--thumbnail PATH` to choose a different image. Use `--no-thumbnail` to upload without a custom thumbnail.

1. Create an OAuth 2.0 Desktop App client in Google Cloud Console with the YouTube Data API v3 enabled and download `client_secret.json`.
2. Save `client_secret.json` in `~/.config/SongRanking/` (or the directory set in `SONGRANKING_CONFIG_DIR`), or pass `--client-secret PATH`.
3. Run `python run.py upload ... --dry-run` to validate titles, tags, chapter timestamps, and descriptions before uploading.
4. Run `python run.py upload` without `--dry-run` to authorize in your browser on the first run and store `youtube_token.json` locally.

After an upload of a public video, SongRanking adds the video to the chart's `playlist` from `data/charts.yaml`. If the channel does not have that playlist, SongRanking creates it as a public playlist. SongRanking does not add an unlisted or private video to a playlist, because a public playlist shows its videos to everyone. After you publish the video, run `python run.py playlists --apply`. Use `--playlist NAME` to choose a different playlist. Use `--no-playlist` to skip this step. If the playlist step fails, the upload still succeeds and SongRanking shows a warning.

`python run.py playlists` lists the uploads on your channel and shows the playlist for each video. It adds only public videos and skips unlisted and private videos. It matches each title against the `upload_title_pattern` values in `data/charts.yaml`. The command changes nothing and shows the estimated quota cost. Run `python run.py playlists --apply` to create the missing playlists and add the matched public videos.

A token saved before playlist support allows uploads only. Run `python run.py playlists` in a terminal to sign in again and allow playlist changes. Until then, uploads continue and SongRanking shows a warning for the playlist step.

See [PRIVACY.md](PRIVACY.md) and [TERMS.md](TERMS.md) for Google user data handling and terms of service.

## Song grouping and audits

Catalog sync assigns each video a `song_id` once so daily syncs process only new uploads:

1. Deterministic normalization matches new uploads against existing songs and clusters new uploads locally.
2. When `GEMINI_API_KEY` is set, Gemini classifies remaining ambiguous uploads and tags shared-channel uploads with their confirmed artist.
3. All presentation formats, arrangements, remixes, live stages, and language or `Ver.` variants of the same song by the same artist merge into one song entry.

`src/registry/grouping_audit.py` can also run a headless CLI agent (`GROUPING_AGENT_CLI`, defaulting to `claude -p`) using the rules in `docs/manual-grouping-prompt.md` to catch cross-channel duplicates and ambiguous titles.
During `sync`, an audit triggers when a new channel is added, when one channel exceeds `GROUPING_AUDIT_VOLUME_THRESHOLD` new uploads, or every `GROUPING_AUDIT_EVERY_N_SYNCS` syncs.
If the configured CLI is absent or unauthenticated, the audit logs a warning and skips cleanly.

## API spend safeguards

`src/shared/api_budget.py` tracks daily YouTube Data API units and Gemini API requests in `data/.api_usage.json` and stops cleanly before exceeding limits.
Configure both caps in `.env`:

```bash
YOUTUBE_DAILY_QUOTA=10000
GEMINI_DAILY_LIMIT=100
```

Leave `GEMINI_API_KEY` unset to run with deterministic local grouping and raw or cached titles.
A budget-stopped `sync` resumes from the least-recently-synced channel on the next run.

## Clip selection and yt-dlp fallback

Clip downloads prefer HLS streams up to 2160p and verify each raw clip against `YTDLP_MIN_RAW_HEIGHT` or the template canvas height (1440p default).
Cached clips track their best known source height for seven days and reuse the selected section window across runs.

When picking a song section, the renderer combines 100 ms RMS loudness profiles, SponsorBlock non-music exclusions, YouTube replay heatmaps, and optional YAMNet vocal/music scoring (cached under `~/.cache/SongRanking/models/yamnet.onnx`, overridable via `SONGRANKING_CACHE_DIR`).

Metadata, search, and clip downloads share this retry order on YouTube client errors or bot checks:

`default client -> web_embedded -> cookies`

Configure fallback behavior in `.env`:

- `YTDLP_COOKIES_FILE`: Path to a Netscape-format `cookies.txt` export, which stays git-ignored because it holds a live YouTube session (recommended on Windows, where browsers lock and encrypt profile cookies).
- `YTDLP_COOKIES_BROWSER`: Browser name for `--cookies-from-browser` when `YTDLP_COOKIES_FILE` is unset (default `edge`; set empty to disable).
- `YTDLP_POT_BASE_URL`: Custom URL for a local `bgutil-ytdlp-pot-provider` server (default `http://127.0.0.1:4416`).
- `YTDLP_MIN_REQUEST_INTERVAL`: Minimum seconds between yt-dlp launches (default `8`).
- `YTDLP_DOWNLOAD_ATTEMPT_TIMEOUT`: Per-attempt timeout in seconds (default `60`).

Online `chart`, `csv`, and `search` runs check PyPI once every 24 hours and print an upgrade command when a newer `yt-dlp` release is available.

## Tuning worker pools

`src/render/pipeline.py` uses separate download and encode thread pools (`--download-workers`, default `2`; `--encode-workers`, default sized from the render backend and CPU cores).
Renders decode, scale, and encode song clips on the GPU when ffmpeg supports it, and use the CPU when it cannot. Overlays always use the CPU. `python run.py render-backend` shows what works on this machine; `--render-backend` selects one.

| Session type | `--download-workers` | `--encode-workers` (GPU) | `--encode-workers` (CPU) | Primary limit |
|---|:---:|:---:|:---:|---|
| Guest (no cookies) | 1-2 | 3 | 2-3 | YouTube guest rate limit |
| Cached clips or cookies | 4-6 | 3-4 | 2-3 | Encode hardware |

## Data files

| Path | Purpose | Tracked in Git |
|---|---|---|
| `data/charts.yaml` | Named chart definitions | Yes |
| `data/channels/<genre>_*.yaml` | Manual channels, exclusions, artist exclusions, aliases, and pinned videos | Yes |
| `data/songs.csv` | Manual and search workflow input and history | Yes |
| `data/charts/<chart_name>.csv` | Per-chart run state and history | Yes |
| `data/.registry-data/` | Local checkout of the registry data repository | No |
| `data/.registry_working.db` | Local SQLite working copy of the registry | No |
| `data/registry.*.pre-*.db` | Timestamped local registry backups | No |
| `data/.api_usage.json` | Daily API budget counters | No |
| `data/.grouping-audit/` | Grouping audit state, logs, and session files | No |

## Tests

```bash
python -m unittest discover -s tests -t .
```

The test suite uses the Python standard library `unittest` runner with in-memory databases and stubbed network, YouTube, and Gemini calls.
Running tests makes zero network requests, spends zero API quota, and leaves `data/.registry_working.db` untouched.

## License and policies

- [MIT License](LICENSE) (code)
- [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (public K-pop dataset in [DB-SongRanking-K-pop](https://github.com/tranbao0/DB-SongRanking-K-pop))
- [Privacy Policy](PRIVACY.md)
- [Terms of Service](TERMS.md)
