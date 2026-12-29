# SongRanking

Automated music-chart data pipeline, GPU-accelerated video renderer, and YouTube publisher powering the **[K-Total](https://www.youtube.com/@K-Total)** channel.

[![K-Total on YouTube](https://img.shields.io/badge/YouTube-@K--Total-FF0000?logo=youtube&logoColor=white)](https://www.youtube.com/@K-Total)
[![YouTube Views](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftranbao0%2FSongRanking%2Fbadges%2Fyoutube-views.json&logo=youtube&logoColor=white)](https://www.youtube.com/@K-Total)
[![YouTube Videos](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftranbao0%2FSongRanking%2Fbadges%2Fyoutube-videos.json)](https://www.youtube.com/@K-Total)
[![YouTube Subscribers](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Ftranbao0%2FSongRanking%2Fbadges%2Fyoutube-subscribers.json)](https://www.youtube.com/@K-Total)
[![CI](https://github.com/tranbao0/SongRanking/actions/workflows/ci.yml/badge.svg)](https://github.com/tranbao0/SongRanking/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

SongRanking discovers official music channels by genre, aggregates views across every official upload of a song, computes 50+ ranked charts, renders 1440p 16:9 countdown videos and 9:16 YouTube Shorts with ML-assisted clip and thumbnail selection, and publishes finished episodes to YouTube.

## Live in production

- **YouTube channel:** [K-Total (@K-Total)](https://www.youtube.com/@K-Total) - runs on this pipeline end to end, from daily registry syncs to rendered 16:9 countdowns, 9:16 Shorts, thumbnails, chapters, and playlists.
- **Public dataset:** [DB-SongRanking-K-pop](https://github.com/tranbao0/DB-SongRanking-K-pop) (CC BY-NC-SA 4.0) - tracks 870+ official channels, 44,000+ indexed videos, 14,600+ deduplicated songs, and 216,000+ daily view snapshots while filtering out 560,000+ non-song uploads.
- **Test suite:** 2,000+ offline unit tests across 95 modules running in GitHub Actions CI with zero network calls or API spend.

## Architecture

```
Wikidata + YAML curation
        |
        v
Registry & Deduplication (src/registry/)
  - YouTube Data API catalog, Art Track sync, official TV/award performance discovery
  - Multi-stage song grouping (deterministic + Gemini + optional audit pass)
  - Daily view snapshots stored as deterministic SQL in a Git-backed registry
        |
        v
Chart Engine (src/charts.py, data/charts.yaml)
  - 54 chart definitions: all-time, rolling gainers, daily/weekly releases,
    yearly marathons, debut generations, act categories, and Top 10 Shorts
        |
        v
Render & ML/CV Pipeline (src/render/)
  - Chorus picking: 100 ms RMS loudness + SponsorBlock + replay heatmaps + YAMNet ONNX
  - Visual polish: YuNet ONNX face-aware thumbnails and #2 Shorts hooks, studio-audio pairing,
    cinema-bar detection, intro/outro bookends, and seamless Shorts loop dissolves
  - Parallel download/encode pools, FFmpeg GPU acceleration, content-addressed segment cache
        |
        v
YouTube Publisher (src/shared/youtube_upload.py, youtube_playlists.py)
  - OAuth 2.0 resumable uploads with chapters, song links, tags, thumbnails, and playlists
```

## Key engineering highlights

- **Git-synced SQLite registry:** Stores `channels`, `songs`, and `videos` as sorted deterministic SQL plus append-only monthly chunks for `view_snapshots` and `rejected_videos`, keeping full version history without a managed database server.
- **Cross-channel song grouping:** Combines official MVs, Art Tracks, dance practices, lyric videos, and official TV/award stages of the same song into one ranked entry while tracking per-source view breakdowns.
- **On-device ML & CV:** Runs local ONNX Runtime inference with bundled **YuNet** for sharp single-face and multi-face thumbnail/hook framing and **YAMNet** for vocal/music chorus gating.
- **Fast repeatable renders:** Splits clip downloads and FFmpeg encodes across separate thread pools, detects available GPU encoders automatically (`python run.py render-backend`), and reuses content-addressed encoded segments across runs.
- **Quota & rate-limit resilience:** Enforces daily YouTube Data API and Gemini budgets (`data/.api_usage.json`) with resumable channel syncs, plus throttled `yt-dlp` client fallback (`default -> web_embedded -> cookies`).

## Quick start

### Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) on `PATH`
- [Git](https://git-scm.com/) for registry sync (`sync`, `pull`, `push`)
- [Node.js](https://nodejs.org/) 22+ (optional fallback runtime for `yt-dlp`; `requirements.txt` installs `yt-dlp[default,deno]`)

### Setup

```bash
git clone https://github.com/tranbao0/SongRanking.git
cd SongRanking
cp .env.example .env
pip install -r requirements.txt
```

Configure `.env`:

- `YOUTUBE_API_KEY`: Required for `sync`; optional for `chart`, `csv`, and `search` (falls back to `yt-dlp`).
- `GEMINI_API_KEY`: Optional; enables Gemini song grouping and bilingual or romanized title cleanup.
- `REGISTRY_DATA_REPO_URL`: Required for `sync`, `pull`, and `push` (see [Git-synced registry database](#git-synced-registry-database)).

To try the pipeline with the public K-pop registry:

```bash
# In .env:
# REGISTRY_DATA_REPO_URL=https://github.com/tranbao0/DB-SongRanking-K-pop.git
python run.py pull
python run.py chart --name kpop_alltime --limit 10
python run.py thumbnail --chart kpop_alltime
```

## Commands

### Sync, charts, thumbnails, and upload

```bash
# Registry sync (updates local DB and pushes to the data repo; no video rendering)
python run.py sync
python run.py sync --genre kpop --published-after 2026-12-01
python run.py sync --no-ai --skip-audit

# Compute and render named charts from data/charts.yaml
python run.py chart --name kpop_alltime
python run.py chart --name kpop_alltime --limit 20 --debut
python run.py chart --name kpop_songs_of_year --year 2025
python run.py chart --name kpop_released_today --date 2026-12-06

# Generate thumbnails, upload videos, and file playlists
python run.py thumbnail --chart kpop_new_week
python run.py upload assets/clips/kpop_alltime/final_compilation.mp4 \
  --title "Top K-Pop Songs" --tracklist-csv data/charts/kpop_alltime.csv \
  --chart-name kpop_alltime --dry-run
python run.py playlists --apply
```

### Standalone CSV, search, and diagnostics

```bash
python run.py csv --file data/charts/kpop_alltime.csv --offline  # rebuild from saved CSV with no live requests
python run.py search --q "blackpink songs" --limit 10            # search YouTube and render directly
python run.py clean                                              # clean titles in data/songs.csv in place
python run.py render-backend                                     # inspect available GPU and CPU encoders
```

Render commands (`chart`, `csv`, `search`) accept `--limit`, `--style`, `--clip-duration`, `--header-title`, `--intro-title`, `--download-workers`, `--encode-workers`, `--render-backend`, `--no-bookends`, and `--no-segment-cache`.

### Registry maintenance and cache cleanup

```bash
python run.py pull                           # rebuild data/.registry_working.db from the data repo
python run.py push                           # publish local working DB changes to the data repo

python run.py sync-art-tracks                # discover and sync official YouTube Music Art Tracks
python run.py discover-performances          # discover official TV, award, radio, and session stages
python run.py sync-act-types                 # backfill channel act categories and debut years
python run.py audit-acts                     # audit act-type and debut-year coverage (read-only)
python run.py recheck-rejected --dry-run     # re-evaluate rejected uploads against current rules

python run.py clean-db                       # normalize titles, clean duplicates, archive non-songs
python run.py merge-versions --genre kpop    # merge remix, acoustic, and language version pairs
python run.py decouple --genre kpop          # clear song assignments for a genre (writes backup first)
python run.py regroup --genre kpop           # re-run deterministic grouping and optional audit/AI
python run.py audit                          # run grouping-quality audit on the local working DB
python run.py clean-cache                    # preview cache, unused clip, and backup cleanup (--apply to delete)
```

Only `sync`, `pull`, and `push` touch the remote data repository; every other registry command edits `data/.registry_working.db` locally until you run `python run.py push`. Press `Ctrl+C` once to finish the current step cleanly, or twice to exit immediately.

## Git-synced registry database

The registry (`channels`, `videos`, `songs`, `view_snapshots`, and `rejected_videos`) is stored as deterministic SQL in a separate Git repository (`REGISTRY_DATA_REPO_URL`).
One writer machine pushes updates and any other machine pulls a read-only copy.

To pull a read-only copy of the public K-pop dataset ([DB-SongRanking-K-pop](https://github.com/tranbao0/DB-SongRanking-K-pop)):

1. Set `REGISTRY_DATA_REPO_URL=https://github.com/tranbao0/DB-SongRanking-K-pop.git` in `.env`.
2. Run `python run.py pull`.

To use your own data repository, point `REGISTRY_DATA_REPO_URL` at an empty Git repository and run `python run.py sync` or `python run.py push`.
`pull` and `sync` save timestamped pre-pull backups (`data/registry.<timestamp>.pre-pull.db`, retaining the 3 most recent) before rebuilding `data/.registry_working.db`.

## Reference

<details>
<summary><strong>Charts configuration (<code>data/charts.yaml</code>)</strong></summary>

`data/charts.yaml` defines 54 K-pop and J-pop charts across `cumulative`, `gained`, and `newest` metrics, including:

- All-time, weekly gainers, daily/weekly new releases, and single-year or multi-year (`release_years`) marathons.
- Act-category (`girl_group`, `boy_group`, `female`, `male`, `female_solo`, `male_solo`), debut-generation (`1st_gen` through `5th_gen`), `max_per_act`, curated `video_list`, and `entity: act` charts.
- Landscape 16:9 templates (`style.json`, `style_gen_acts.json`) and vertical 9:16 Shorts templates (`style_shorts.json`, `style_shorts_ranked.json`).

```yaml
- name: kpop_released_today
  genre: kpop
  metric: cumulative                  # cumulative | gained | newest
  window_days: null                   # rolling days for "gained"
  target_date_only: true              # match songs released on the target KST date
  ranked: false                       # false omits ranks, movement, and badges
  required_video_kinds: [mv, live_clip]
  min_unconfirmed_distributor_views: 2000
  style: style_shorts.json
  clip_duration: 9.0
  header_title: "NEW K-POP TODAY"
  playback_order: forward             # reverse (default countdown) | forward
  description_links: true
  limit: 6
```

Each song group chooses its representative upload for rendering from eligible kinds (`mv`, `live_clip`, `audio`, `performance`, `dance_practice`, `stage`, `lyric`, `visualizer`, `other`), preferring visual formats and highest views. Full key documentation lives in the header of [data/charts.yaml](data/charts.yaml).

</details>

<details>
<summary><strong>Channel curation and adding genres</strong></summary>

Wikidata (`P2397`) supplies artist channels per genre, layered with YAML curation under `data/channels/` (precedence: Wikidata -> manual additions -> exclusions):

- `<genre>_manual.yaml`: Official artist, label, distributor, and broadcaster channels (`shared: true` for multi-artist channels like `1theK` or `HYBE LABELS`).
- `<genre>_exclude.yaml` / `<genre>_exclude_artists.yaml` / `<genre>_exclude_songs.yaml`: Channel, artist, and song exclusions.
- `<genre>_aliases.yaml`: Soloists, subunits, and stage-name aliases mapped to tracked artists.
- `<genre>_manual_videos.yaml`: Pinned video IDs on off-genre channels (for example, soundtrack uploads).
- `<genre>_act_types.yaml` & `<genre>_performance_sources.yaml`: Act categories, debut generations, and allowlisted performance channels.

To add a new genre:
1. Add its Wikidata QID and anchor metadata to `GENRE_QIDS` and `_GENRE_ANCHORS` in `src/registry/providers/wikidata.py`.
2. Create `data/channels/<genre>_manual.yaml` and `data/channels/<genre>_exclude.yaml`.
3. Run `python run.py sync --genre <genre>` and add chart entries in `data/charts.yaml`.

</details>

<details>
<summary><strong>YouTube upload, OAuth 2.0, and thumbnails</strong></summary>

`python run.py thumbnail --chart <name>` renders a 1280x720 JPEG thumbnail (single-face focus or 4-column `multi_face` layout) using bundled YuNet ONNX face detection on cached chorus clips, falling back to official YouTube thumbnails when uncached (`--no-remote` stays local).

`python run.py upload` uploads directly from your machine via the YouTube Data API v3 (`https://www.googleapis.com/auth/youtube` scope):

1. Create an OAuth 2.0 Desktop App client in Google Cloud Console with the YouTube Data API v3 enabled and download `client_secret.json`.
2. Save it in `~/.config/SongRanking/` (or `SONGRANKING_CONFIG_DIR`), or pass `--client-secret PATH`.
3. Validate titles, tags, chapters, and descriptions with `--dry-run`, then run without `--dry-run` to authorize and save `youtube_token.json` locally.

Landscape uploads automatically attach a sibling thumbnail (`thumbnail.jpg`, `<video>-thumb.jpg`, or `<video>-thumb.png`); Shorts upload without a custom thumbnail. Public uploads are filed into the chart's configured `playlist` (created automatically if missing); unlisted and private videos are skipped until published and filed via `python run.py playlists --apply`.

</details>

<details>
<summary><strong>Song grouping, API budgets, yt-dlp fallback, and worker tuning</strong></summary>

- **Song grouping:** New uploads are grouped deterministically first, then optionally disambiguated with Gemini (`GEMINI_API_KEY`) and reviewed by an optional headless CLI audit (`GROUPING_AGENT_CLI`, using `docs/manual-grouping-prompt.md`).
- **API spend safeguards:** `src/shared/api_budget.py` enforces `YOUTUBE_DAILY_QUOTA` (default `10000`) and `GEMINI_DAILY_LIMIT` (default `100`) in `data/.api_usage.json`. Budget-stopped syncs resume from the least-recently-synced channel.
- **Clip downloads & fallback:** Prefers HLS up to 2160p (verified against `YTDLP_MIN_RAW_HEIGHT`, default `1440`) and retries bot checks in order: `default -> web_embedded -> cookies` (`YTDLP_COOKIES_FILE`, `YTDLP_COOKIES_BROWSER`, `YTDLP_POT_BASE_URL`, `YTDLP_MIN_REQUEST_INTERVAL`, `YTDLP_DOWNLOAD_ATTEMPT_TIMEOUT`).
- **Worker pools:**

| Session type | `--download-workers` | `--encode-workers` (GPU) | `--encode-workers` (CPU) | Primary limit |
|---|:---:|:---:|:---:|---|
| Guest (no cookies) | 1-2 | 3 | 2-3 | YouTube guest rate limit |
| Cached clips or cookies | 4-6 | 3-4 | 2-3 | Encode hardware |

</details>

<details>
<summary><strong>Data files</strong></summary>

| Path | Purpose | Tracked in Git |
|---|---|---|
| `data/charts.yaml` | Named chart definitions | Yes |
| `data/channels/<genre>_*.yaml` | Channel curation, exclusions, aliases, act types, and pinned videos | Yes |
| `data/chart_lists/*.yaml` | Curated video-list charts (debuts, seasonal) | Yes |
| `data/release_date_overrides.yaml` | Manual release-date, merge, and clip overrides | Yes |
| `data/songs.csv` | Standalone `csv` and `search` workflow input | Yes |
| `data/charts/<chart_name>.csv` | Per-chart run state and history | Yes |
| `data/.registry-data/` | Local checkout of the registry data repository | No |
| `data/.registry_working.db` | Local SQLite working copy of the registry | No |
| `data/registry.*.pre-*.db` | Timestamped local registry backups | No |
| `data/.api_usage.json` | Daily API budget counters | No |
| `data/.grouping-audit/` | Grouping audit state, logs, and session files | No |

</details>

## Tests

```bash
python -m unittest discover -s tests -t .
```

All tests use in-memory SQLite databases and stubbed network, YouTube, and Gemini calls - zero network requests, zero API quota, and no writes to `data/.registry_working.db`.

## License and policies

- [MIT License](LICENSE) (code)
- [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (public K-pop dataset in [DB-SongRanking-K-pop](https://github.com/tranbao0/DB-SongRanking-K-pop))
- [Privacy Policy](PRIVACY.md)
- [Terms of Service](TERMS.md)
