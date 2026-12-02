# Song Ranking Video Automation Engine

Pipeline for tracking music video popularity across genres and rendering countdown-style compilation videos from the results.
Three components: a discovery/data layer, a chart engine, and a render pipeline.

## Table of contents

- [Before you start](#before-you-start)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Git-synced registry database](#git-synced-registry-database)
- [Commands](#commands)
- [Guide: adding a new genre](#guide-adding-a-new-genre)
- [Guide: adding or customizing a chart](#guide-adding-or-customizing-a-chart)
- [Guide: manual channel curation](#guide-manual-channel-curation)
- [Guide: pinning individual videos](#guide-pinning-individual-videos)
- [Guide: keeping song grouping accurate](#guide-keeping-song-grouping-accurate)
- [API spend safeguards](#api-spend-safeguards)
- [yt-dlp bot-check fallback](#yt-dlp-bot-check-fallback)
- [Automated grouping audits](#automated-grouping-audits)
- [Data files](#data-files)
- [Tuning worker pools](#tuning-worker-pools)
- [Tests](#tests)

## Before you start

This is a working pipeline, not a turnkey product. Cloning it and running `sync` produces *something*, but not something good, until a few things are done by hand - none of these are bugs waiting to be fixed later, they're inherent to what this project is doing:

- **Channel coverage requires manual curation, not just Wikidata.** Wikidata only links artists to their *own* channel; label, distributor, and broadcaster channels - which carry a large share of real uploads - have no entry there at all and have to be added to `data/channels/<genre>_manual.yaml` by hand. Skip this and your registry is missing most of what actually charts. See [manual channel curation](#guide-manual-channel-curation).
- **The automated grouping tiers alone are not good enough for a fresh channel.** They merge the easy cases; a channel's first sync still leaves real duplicates (the same song as separate chart entries) that need an actual read-through to catch, especially cross-channel duplicates and judgment-heavy presentation-format calls no regex or one-shot AI chunk can resolve. Budget for either running the manual review process yourself (see [keeping song grouping accurate](#guide-keeping-song-grouping-accurate)) or setting up the [automated audit hook](#automated-grouping-audits) - which itself needs a coding-agent CLI installed and authenticated separately, it is not covered by your `.env` API keys.
- **API keys have separate quotas.**
  Google sets the YouTube API quota, and `sync` requires `YOUTUBE_API_KEY`.
  Chart updates, CSV runs, and searches use yt-dlp if the key is missing or Google rejects the key or quota.
  `GEMINI_API_KEY` is optional and improves song grouping on a large first sync.
  See [API spend safeguards](#api-spend-safeguards).
- **YouTube can ask you to sign in to confirm that you are not a bot.**
  When this happens, the pipeline tries other player clients before using cookies.
  See [yt-dlp bot-check fallback](#yt-dlp-bot-check-fallback).
- **You have to define your own charts.** `data/charts.yaml` ships empty - see [adding or customizing a chart](#guide-adding-or-customizing-a-chart).
- **Render workers need tuning to your own hardware/connection**, or the render step bottlenecks somewhere you didn't expect - see [tuning worker pools](#tuning-worker-pools).

If you only do the [Setup](#setup) steps below and nothing else, `sync` will run without erroring - it just won't produce a registry worth charting from.

## Architecture

### 1. Discovery & data layer

Tracks genre-tagged artists and their view-count history. Everything it produces lives in a private git repo, as SQL text - see [Git-synced registry database](#git-synced-registry-database) - shared across every machine that runs `sync`/`chart`.

Channel discovery, per genre:

- **Wikidata** - SPARQL query for artists tagged with the genre and a linked YouTube channel (`P2397`). Includes solo artists, not just groups/bands. The only automated source, and authoritative.
- **Manual yaml** - `data/channels/<genre>_manual.yaml` (additions) and `data/channels/<genre>_exclude.yaml` (exclusions).
  Wikidata links an artist to their *own* channel, so label, distributor and broadcaster channels have no entry there however much of the genre they carry. Those are curated by hand.

> Channel discovery decides genre membership per channel via Wikidata and the two yaml files, because official label uploads cannot be separated by genre from their titles alone.

`catalog.py`:
- Walks each channel's uploads via the YouTube Data API.
- Filters to official MVs (`mv_filter.py`: duration window, blocklist for compilations/playlists/etc).
- Groups uploads that are the same underlying song (`song_grouping.py`) so their views aggregate into one chart entry.
  Additive: a video's `song_id` is set once and never re-derived, so a sync only classifies that channel's new uploads, not its full history.
  Three tiers, cheapest first: exact normalized-title match against existing videos, local clustering among new uploads, then a Gemini pass for whatever is left.
  The first two tiers are free and deterministic, and normalization strips upload-type markers whether or not they are bracketed (`'Dynamite' Official MV` and `'Dynamite' Dance Practice` resolve to the same key), so most same-song pairs never reach the AI at all.
  On large multi-artist channels the AI tier also tags each title with its Wikidata-confirmed artist, to keep different artists' same-titled songs from merging.
  A re-arranged or other-language version counts as the same song: remixes, acoustic, instrumental, sped-up and language versions add their views to the original's entry.

`snapshot.py` records each tracked video's current view count once per run (`view_snapshots` table).

Run with `python run.py sync`.

### 2. Chart engine

A chart = genre + metric + time window, defined in `data/charts.yaml`, computed by `charts.py` from the local database after refreshing view counts for its candidate videos.

| Metric | Meaning |
|---|---|
| `cumulative` | All-time view count, highest first. |
| `gained` | Views gained over the last `window_days` days, highest first. |
| `newest` | Most recently published, regardless of views. |

A song group's `url`/`title` for rendering come from its highest-individual-views member. Adding a chart is a config change - see [the customization guide](#guide-adding-or-customizing-a-chart).

### 3. Render pipeline

Given a ranked list of songs: download a clip of each, overlay rank/title/artist/badge graphics, concatenate into `final_compilation.mp4`.
Same renderer regardless of ranking source (chart engine, live search, or manual CSV). Each source keeps its own run-history CSV for rank-change/new-entry/re-entry badges: `data/songs.csv` (legacy manual/search workflow) or `data/charts/<chart_name>.csv` (per named chart).

```
Wikidata ─┐
manual    ─┼─> discovery.py ─> channels table ─┐
exclude   ─┘                                    │
                                                 v
                                          catalog.py ─> videos + songs tables
                                                 │
                                                 v
                                          snapshot.py ─> view_snapshots table
                                                 │
                                                 v
                                          charts.py ─> ranked song list (per data/charts.yaml)
                                                 │
                                                 v
                                   render pipeline ─> final_compilation.mp4
                          (same renderer also used directly by `csv` / `search`)
```

## Prerequisites

- [yt-dlp](https://github.com/yt-dlp/yt-dlp) (installed as `yt-dlp[default,deno]` through `requirements.txt`)
- [FFmpeg](https://ffmpeg.org/)
- Python 3.10+
- [Node.js](https://nodejs.org/) ≥ 20 for the optional PO Token server.
  yt-dlp can also use Node.js ≥ 22 if Deno is unavailable.
- [Git](https://git-scm.com/) - the registry database itself is git-synced (see below), so `sync`/`pull`/`push` shell out to it directly.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/SongRanking.git
cd SongRanking
cp .env.example .env   # add your GEMINI_API_KEY, YOUTUBE_API_KEY, and REGISTRY_DATA_REPO_URL
pip install -r requirements.txt   # install all Python dependencies
```

`YOUTUBE_API_KEY`: required for `sync`; optional for `chart`, `csv`, and `search`.
`GEMINI_API_KEY`: optional, used for AI title cleanup and song grouping; both fall back to non-AI behavior if unset.
`REGISTRY_DATA_REPO_URL`: required for `sync`, `pull`, and `push` - see below.

## Git-synced registry database

The registry (`channels`, `videos`, `songs`, `view_snapshots`, `rejected_videos`) lives in a private git repo (the "data repo") as deterministic SQL text.
The data repo has one writer, and everyone else pulls a read-only copy.

Text, not a binary database file, is what actually makes git a good fit here: an unchanged row produces a byte-identical line, so git's own diffing/delta compression carries the "what actually changed" signal - a raw SQLite file's binary layout re-diffs almost entirely on nearly any change, which would make the repo's history balloon fast at this registry's scale (hundreds of thousands of rows). `channels`/`songs`/`videos` are small and re-dumped in full on every push; `rejected_videos`/`view_snapshots` are the two tables with real long-term growth, so those are append-only chunk files (one per calendar month) that a routine push only appends to, never rewrites. See `src/registry/db.py`'s module docstring for the full reasoning.

Registry commands work against a local SQLite working copy (`data/.registry_working.db`) at local-disk speed with zero git operations during catalog or grouping work.
`sync` is the only work command that pulls and pushes on its own: it pulls the data repo into `data/.registry_working.db` at the start and commits and pushes the updated state at the end.
Apart from `sync`, `pull`, and `push`, all other registry commands work on `data/.registry_working.db` only and do not pull or push.
Their changes stay local until you run `python run.py push`.
Running `pull` or `sync` before pushing rebuilds `data/.registry_working.db` from the data repo and overwrites unpushed local changes in the working copy (after saving a pre-pull backup).

**One-time setup** (once per registry, not per machine): create a new private git repo (e.g. on GitHub) to hold the registry data - it starts empty, `push_from_local()` populates it on the first `sync`/`push`.

Add its URL to `.env`:

```bash
REGISTRY_DATA_REPO_URL=git@github.com:your-org/your-registry-data-repo.git
```

**Every other machine** just needs the same `.env` value and read access to that repo - no shared local file, no per-machine setup beyond that; `pull` (or `sync` on the writer machine) builds a fresh working copy for itself.

**Read-only demo access** - for people who want to try the system without building their own registry from scratch - is self-service: [tools/demo-access](tools/demo-access) is a small Cloudflare Worker that auto-invites anyone who signs in with GitHub as a pull-only collaborator on the data repo, no manual per-person invite needed. See that directory's README for one-time setup.

`decouple`'s backup (see [Redoing grouping](#redoing-grouping)) is a plain copy of `data/.registry_working.db` taken before `decouple` changes it.
Restoring it means copying it back to `data/.registry_working.db`, then running `python run.py push` if you already pushed the decoupled state.

`sync` pulls and pushes automatically, while `pull` and `push` run the two halves on their own (including publishing local edits from any other command):

```bash
python run.py pull    # rebuild the local working copy from the data repo's current state
python run.py push    # publish the local working copy's current state to the data repo
```

`pull` (and `sync` at startup) writes a timestamped backup of `data/.registry_working.db` (`data/registry.<timestamp>.pre-pull.db`) before rebuilding it, keeping only the 3 most recent backups - restoring one means putting it back at `data/.registry_working.db` before `push` runs.
`push` has no equivalent backup on the data-repo side, since the data repo's own git history is the durable copy - its commit log is itself a point-in-time record of every previous state.

## Commands

### Legacy manual workflow (unaffected by the genre system below)

```bash
python run.py csv                                   # rank and render all songs in data/songs.csv
python run.py csv --limit 10                        # top 10 from that CSV only

python run.py search                                # search YouTube for "kpop songs"
python run.py search --q "blackpink songs"          # custom query, top 20
python run.py search --q "blackpink songs" --limit 10

python run.py clean                                  # re-run AI title cleanup over data/songs.csv in place
```

### Genre-aware workflow

```bash
python run.py sync                          # refresh channels, videos, and view counts for active genres
python run.py sync --genre kpop              # refresh a single genre (repeatable: --genre kpop --genre jpop)

python run.py chart --name kpop_alltime      # compute + render a named chart from data/charts.yaml
python run.py chart --name kpop_alltime --limit 10
python run.py csv --file data/charts/kpop_alltime.csv --offline  # rebuild a chart video from its saved CSV with no network calls
```

A sync with no genre uses the genres already in the registry.
An empty registry starts with all supported genres.
Use `--genre <name>` to add a genre.
A chart CSV under `data/charts/` in `csv` mode keeps that chart's active songs, saved order, and `ranked` setting.

### Redoing grouping

```bash
python run.py decouple                  # clear song assignments for every genre
python run.py decouple --genre kpop     # one genre only
python run.py decouple --yes            # skip the confirmation (scripts)

python run.py regroup                   # re-derive groupings decouple cleared
python run.py regroup --genre kpop      # one genre only
python run.py regroup --ai              # use Gemini for uploads that need it

python run.py merge-versions            # merge already-grouped remix/acoustic/language/etc. version pairs
python run.py merge-versions --genre kpop  # one genre only

python run.py audit                     # force a grouping-quality audit on the local working DB
python run.py audit --prompt "..."      # same, with extra one-off instructions appended to the audit prompt
```

### Clean the local registry

```bash
python run.py clean-db                  # back up and clean the local registry
```

Run `python run.py clean-db` to normalize titles, clear duplicate rejected records, and move legacy non-song uploads out of the video list.
Review the counts and sample titles before confirming, or use `--yes` to apply the cleanup directly.
The command saves a timestamped backup before changing the local registry.
It updates `data/.registry_working.db` locally without pulling or pushing; run `python run.py push` when ready to publish the cleaned state.
If an ungrouped upload has a snapshot from the newest date, run `regroup` before retrying the legacy upload cleanup.

### Manual registry pull/push

Only `sync`, `pull`, and `push` reach the data repo; `sync` pulls and pushes around its work.
Every other registry command works on `data/.registry_working.db` only, so local changes stay there until you run `python run.py push`.
Running `pull` or `sync` before pushing rebuilds `data/.registry_working.db` from the data repo and overwrites unpushed local changes in the working copy (saving a pre-pull backup first).
Use `pull` and `push` directly to sync the local working copy, publish local edits, or inspect and restore the registry:

```bash
python run.py pull                      # rebuild the local working copy from the data repo's current state
python run.py push                      # publish the local working copy's current state to the data repo
```

Grouping is additive: a video's `song_id` is set once and never re-derived, which is what keeps a daily `sync` cheap.
The consequence is that a registry grouped under settings you have since changed - or grouped without the AI tier because a budget ran out mid-run - cannot be improved by syncing again, because a sync only looks at videos it has never seen.
`decouple` is the escape hatch: it clears the assignments so grouping can be made afresh.

It never deletes videos. Only the grouping goes.

**Read the confirmation before answering.** The cost is asymmetric:

- A song holding one video loses nothing - re-deriving it is a local normalisation pass.
- A song holding several videos is a real decision, and any made by the AI tier cost API calls to make again.

The prompt reports both counts, and requires you to type `decouple` rather than accept a `y`.
A timestamped local backup (`data/registry.<timestamp>.pre-decouple.db`) is written before anything changes, so an accidental run costs no quota to undo (see [Git-synced registry database](#git-synced-registry-database) for how to restore it).

`regroup` finds songs for unassigned videos already in the registry.
By default, it matches titles locally and sends new songs to the configured CLI agent for review.
With `--ai`, Gemini classifies uploads that local matching cannot resolve and records rejected uploads separately.
Gemini uses the daily request budget, and videos from failed requests stay available for a later run.

- `sync` only updates the registry - no download/render.
- `chart` refreshes view counts for the videos it needs from the local registry.
- A channel's first `sync` walks its full upload history; later syncs only check for new uploads (see [API spend safeguards](#api-spend-safeguards)).

Shared flags: `--limit` (cap song count), `--download-workers` / `--encode-workers` (see [Tuning worker pools](#tuning-worker-pools)), `--no-filter` (search mode only, skips MV/duration filtering).

## Guide: adding a new genre

1. **Find the genre's Wikidata QID.** [wikidata.org](https://www.wikidata.org) (e.g. "K-pop" is `Q213665`). Add it to `GENRE_QIDS` in `src/registry/providers/wikidata.py`.
2. **Create manual curation files:** `data/channels/<genre>_manual.yaml` and `data/channels/<genre>_exclude.yaml` (copy structure from existing `kpop_*`/`jpop_*` files).
3. **Run discovery:** `python run.py sync --genre <genre>`.
4. **Review results**, then curate. Wikidata gives you artists; add the genre's label/distributor channels to the manual file yourself, since those carry a large share of the catalogue and Wikidata has no entry for them.
5. **Add chart definitions** in `data/charts.yaml`.

No other code changes required - catalog sync, view snapshots, chart computation, and rendering are genre-generic.

## Guide: adding or customizing a chart

Charts are configuration in `data/charts.yaml`. Each entry:

```yaml
- name: kpop_weekly_gainers   # used as: python run.py chart --name kpop_weekly_gainers
  genre: kpop                 # must match a genre channels are tracked under
  metric: gained               # cumulative | gained | newest
  window_days: 7                # only used by "gained"; use null otherwise
  published_within_days: null   # optional; keep only songs released in the last N days
  views_delta_days: null        # overlay "views gained" baseline retention; 30 = monthly
  ranked: true                  # optional; false treats the chart as an ordered list without badges
  limit: 50                     # how many songs to include
```

`views_delta_days` controls the CSV overlay delta, not chart ranking.
`null` (default) rewrites the baseline every chart run, so gained is only since the last run.
A value like `30` keeps one fixed `views_baseline` for that many days so gained accumulates across runs in the period, then resets.
`ranked` defaults to `true`.
Set `ranked: false` for an ordered list that skips rank movement, peaks, and badges.

Adding a chart = adding an entry, for any combination of an existing genre + metric.

```yaml
- name: jpop_monthly_gainers
  genre: jpop
  metric: gained
  window_days: 30
  limit: 50

- name: kpop_yearly_gainers
  genre: kpop
  metric: gained
  window_days: 365
  limit: 100
```

`gained`'s `window_days` accuracy is bounded by how long `sync` has been run daily - a new 90-day window needs 90 days of recorded history first.

Adding a new **metric** (not "sum," "delta," or "most recent") requires a code change in `charts.py`'s `compute_chart()`.

## Guide: manual channel curation

`data/channels/<genre>_manual.yaml` / `_exclude.yaml` are hand-edited directly; `sync` re-reads them every run.

**Manual additions:**

```yaml
- channel_id: UCxxxxxxxxxxxxxxxxxxxxxx
  display_name: Artist Name
```

Set `shared: true` on an entry in `data/channels/kpop_manual.yaml` for a channel that hosts several artists.
For example, `1theK` is a shared channel and MEOVV is an artist channel.

**Exclusions** (drops a channel regardless of source):

```yaml
- channel_id: UCxxxxxxxxxxxxxxxxxxxxxx
```

Precedence: manual additions override Wikidata; exclusions are applied last and win over everything.

Excluding a channel also deletes it and everything catalogued from it - its videos, and any song left with no videos.
That matters because charts read videos joined to channels, so an excluded channel's uploads would otherwise keep charting under the genre they were wrongly tagged with.

Only official artist, label, distributor or broadcaster channels belong in the manual file.
Fan lyric-video channels and re-uploaders carry the right genre but the wrong uploads: their views are separate from the official release, so counting them splits a song's audience across copies instead of measuring it.

## Guide: pinning individual videos

Sometimes exactly one song lives on a channel that's mostly a *different* genre entirely - a movie studio's channel, a late-night talk show's channel - so adding it to `<genre>_manual.yaml` would also adopt everything else that channel has ever posted (trailers, unrelated interviews, other shows' clips). `data/channels/<genre>_manual_videos.yaml` pins the individual video ID(s) instead:

```yaml
- video_id: xxxxxxxxxxx
  channel_id: UCxxxxxxxxxxxxxxxxxxxxxx
  display_name: Free-text label, for readability only
```

`sync` still needs a `channels` row for the video's real channel (videos have a foreign key to it), so one is created automatically with `source: manual_video` - but that channel's upload history is never walked, and its pinned video(s) skip the MV title/duration filter entirely (a pinned video is already a deliberate, one-by-one choice, not something a heuristic should second-guess).

Keep this to the same *kind* of channel `<genre>_manual.yaml` already allows - a label, distributor, or other channel acting as the release's own official source - not a talk show or awards show's performance clip of it. No song in the registry has its broadcaster performances tracked, since that content isn't reachable through any artist's own or label channel; pinning it for one song but not the rest would count that song by a looser standard than everything else on the chart. (If a pinned song's official upload and another pinned upload of the same song end up on two different channels regardless, `sync` does still share grouping context across every `manual_video` channel in a genre, so they merge into one entry rather than charting separately.)

Real example, from `data/channels/kpop_manual_videos.yaml`: the *KPop Demon Hunters* soundtrack sits on Sony Pictures Animation's channel, which otherwise posts unrelated film content and would never be added there as a full manual channel.

## Guide: keeping song grouping accurate

`sync`'s deterministic + AI grouping tiers (see [Architecture](#architecture)) handle the common case cheaply, but they are structurally limited, not just imperfectly tuned:

- The AI tier only ever sees one chunk of one channel at a time, so it cannot catch the same song uploaded to a *different* channel (an artist's own channel and a label/aggregator channel like a broadcaster both posting the same MV).
- Neither tier can judge genuinely ambiguous titles directly, such as whether a bracketed `[Artist TV Behind]` show name is behind-the-scenes footage or a real performance video released under a branded show.
  Those calls come from reading the title and any native-script text directly.

`docs/manual-grouping-prompt.md` holds the grouping rules, a "Worked examples" section, and the exact SQL for applying a fix.
Paste its prompt into a coding-agent session (Claude Code or similar) pointed at `data/.registry_working.db`.

**When you need this:**
- After a channel's *first* sync (its whole catalog is unreviewed).
- After any sync that adds an unusually large batch to one channel (e.g. a full back-catalog dump).
- Periodically, regardless of volume, to catch cross-channel duplicates the per-channel tiers structurally can't see.

[Automated grouping audits](#automated-grouping-audits) use those triggers during `sync`, and the same agent also runs on demand via `python run.py audit` or at the end of default `python run.py regroup`.
It reads `docs/manual-grouping-prompt.md` and applies the same rules a manual session uses.

## API spend safeguards

`src/shared/api_budget.py` tracks daily usage for the YouTube Data API and Gemini API in `data/.api_usage.json` (resets at midnight, git-ignored).
`sync` and AI-assisted steps (title cleanup, song grouping) stop before exceeding budget instead of erroring mid-run.

Set daily budgets in `.env` (copied from `.env.example`):

```bash
YOUTUBE_DAILY_QUOTA=10000
GEMINI_DAILY_LIMIT=100
```

`api_budget.py` only reads those env vars (fallback: YouTube 10,000 units/day, Gemini 100 requests/day if unset).

`YOUTUBE_DAILY_QUOTA` matches YouTube's standard free-tier allocation.
That allocation is fixed - raising it goes through a quota extension request rather than billing - so cloud credit does not lift it and there is rarely a reason to change this value.

`GEMINI_DAILY_LIMIT` is a spend guard, not an estimate of any tier's rate limit.
The default is sized to sit under a typical Gemini API free-tier Flash RPD (check your project's live RPD in Google AI Studio; raise the env var if yours is higher).
Gemini bills per token, so the request count isn't the cost directly, but capping requests bounds a runaway loop - which is the failure worth insuring against on a small prepaid balance.
`regroup --ai` uses this budget.
On a first full `sync` this value, not wall-clock speed, is what caps how many channels complete per day - raise it if the bootstrap keeps stopping before you want it to.

### Running without Gemini at all

Leave `GEMINI_API_KEY` unset and the AI steps are skipped entirely, reporting once rather than per call.
Grouping still runs its two free tiers; anything they can't match stays its own song, and nothing is dropped.

On the current registry that costs less than it sounds.
The free tiers already merge the predictable cases, and the residue the AI tier would judge is dominated by different songs by one artist whose titles overlap because the artist's name dominates them.

A budget-stopped `sync` resumes from the least-recently-synced channel on the next run - no completed work is redone.

## yt-dlp bot-check fallback

The install includes Deno and the JavaScript scripts yt-dlp needs for YouTube.
yt-dlp uses Deno first and can fall back to Node.js.

Metadata, search, and clip downloads share the same retry order when the first client fails:

`mweb` → `web_embedded` → `android` → cookies

`mweb` is available when the PO Token server is reachable.
`android` usually provides a clip at about 360p.
Set `YTDLP_COOKIES_FILE` to use an exported cookie file, or set `YTDLP_COOKIES_BROWSER` to choose a browser (default `edge`).
Set `YTDLP_COOKIES_BROWSER` to an empty value to disable browser cookies.

`YTDLP_DOWNLOAD_ATTEMPT_TIMEOUT` sets the time limit for each attempt (default 60 seconds).
`YTDLP_MIN_REQUEST_INTERVAL` sets the minimum time between launches (default 1 second).
A YouTube rate limit stops retries for that request and increases the interval for later requests.
A private or removed video, missing media tools, or a stop request also ends retries.

The replay heatmap comes from the watch page and retries once with cookies if YouTube shows a bot check.
If the heatmap is unavailable, the clip uses its default start time.

The pipeline checks whether a cached clip meets `YTDLP_MIN_RAW_HEIGHT` or the canvas height, whichever is greater (1440p by default).
If the clip falls short, it checks for a taller source and keeps the best clip.
The cache records the highest source it found, so repeat runs can reuse that clip for up to seven days.
The cache also saves the section window so a quality upgrade uses the same time range.

### PO Token provider (one-time setup)

Needed for the high-res `mweb` tier. Without it that client degrades and the run falls through to android (360p) or cookies sooner.

1. `pip install -U bgutil-ytdlp-pot-provider` (also listed in `requirements.txt`).
2. Clone and build the HTTP server (Node ≥ 20):
   ```bash
   git clone --single-branch --branch 1.3.1 https://github.com/Brainicism/bgutil-ytdlp-pot-provider.git %USERPROFILE%\bgutil-ytdlp-pot-provider
   cd %USERPROFILE%\bgutil-ytdlp-pot-provider\server
   npm ci
   npx tsc
   ```
3. Keep the server running while you render (default `http://127.0.0.1:4416`):
   ```bash
   node build/main.js
   ```
4. Optional: override the URL in `.env` with `YTDLP_POT_BASE_URL=...` if you published it elsewhere.

`python run.py chart` / `csv` / `search` prints whether the provider is reachable at startup for online runs.
The pipeline uses the yt-dlp and PO Token plugin installed in the active Python environment.

### Cookies fallback (last resort)

That last resort needs a one-time export, since reading cookies directly out of a running browser's profile is unreliable on Windows: the profile's cookie DB is locked while the browser is open, and recent Chrome/Edge encrypt cookies with App-Bound Encryption, which yt-dlp cannot decrypt from a separate process ([yt-dlp#10927](https://github.com/yt-dlp/yt-dlp/issues/10927)) even once the lock is out of the way.

**One-time setup:**

1. Install the **"Get cookies.txt LOCALLY"** extension (Chrome Web Store, also installs on Chromium Edge).
2. Log into YouTube in that browser, go to youtube.com, click the extension, export cookies for the site. It writes Netscape format directly (starts with `# Netscape HTTP Cookie File`) - no conversion needed.
3. Save the export as `cookies.txt` in the repo root (git-ignored already).
4. Add to `.env`:
   ```bash
   YTDLP_COOKIES_FILE=cookies.txt
   ```

Never commit that file - it carries a live YouTube session. If `YTDLP_COOKIES_FILE` is unset, the fallback instead tries `--cookies-from-browser` on `YTDLP_COOKIES_BROWSER` (default `edge`), which works only if that browser is closed and its cookies aren't App-Bound-encrypted - the file-based export is the reliable path.

## Automated grouping audits

`src/registry/grouping_audit.py` hands the local registry to a subscription-based coding-agent CLI (Claude Code by default) for the judgment-heavy review described in [keeping song grouping accurate](#guide-keeping-song-grouping-accurate).
It runs automatically during `sync` when a trigger fires, on demand via `python run.py audit` (with `--prompt "..."` for extra one-off instructions), and at the end of default `python run.py regroup` when free-tier grouping creates new songs.

**This needs its own one-time setup and does nothing out of the box.**
It shells out to a CLI (`claude -p` by default) that must be installed and authenticated on the machine running the audit; the subprocess inherits that CLI's login state and uses no `.env` API key.
The agent reads and writes the local SQLite working copy (`data/.registry_working.db`, see [Git-synced registry database](#git-synced-registry-database)) directly with no git operations.
If the agent CLI is unavailable, the audit logs a warning and is skipped without failing the calling command.

During `sync`, three independent triggers are checked before pushing, any one of which is enough:

| Trigger | Fires when | Scope handed to the agent |
|---|---|---|
| New channel | A channel appeared in `channels` this sync | Just that channel's full catalog |
| Volume spike | One channel's new-upload count this sync ≥ `GROUPING_AUDIT_VOLUME_THRESHOLD` | Just that channel |
| Periodic backstop | `GROUPING_AUDIT_EVERY_N_SYNCS` syncs have passed since the last audit | A general cross-channel duplicate sweep |

Override in `.env`:

```bash
GROUPING_AGENT_CLI=claude -p          # which CLI to invoke - point elsewhere if you use a different agent
GROUPING_AUDIT_EVERY_N_SYNCS=7        # periodic backstop cadence, in number of syncs
GROUPING_AUDIT_VOLUME_THRESHOLD=50    # new uploads on one channel in one sync that counts as a "spike"
GROUPING_AGENT_TIMEOUT=3600           # seconds to wait before giving up on the agent
```

The agent runs headless (prompt piped over stdin, one shot), reads `docs/manual-grouping-prompt.md` for the grouping rules, and applies fixes directly to the local working copy.
During `sync`, those edits are included when `sync` pushes to the data repo.
After `python run.py audit` or `python run.py regroup`, the edits stay local until you run `python run.py push`.
It also adds any new judgment call not already covered to that doc's "Worked examples" section, so later audits apply it instead of re-deriving it.

It's safe to run alongside routine syncs, and safe to skip a cycle if the agent CLI isn't available: a missed correction just sits as a minor chart inaccuracy until the next audit catches it. `view_snapshots` keys on `video_id`, not `song_id`, and a chart re-aggregates through `videos.song_id` at render time - so a late grouping fix never loses or corrupts anything already collected.

State (which trigger last fired, how many quiet syncs since) lives in `data/.grouping-audit/state.json`, git-ignored like the other sidecar caches under `data/.grouping-audit/`.

### What a run actually spends

**YouTube** costs 1 unit per 50 videos walked, and again 1 unit per 50 durations checked.
A channel's first sync walks its entire upload history, so a 4,000-upload channel costs ~160 units on its own; later syncs cost 1 unit when the video count hasn't changed.
Titles the blocklist already rejects are dropped before their durations are fetched, so no quota is spent resolving videos that cannot qualify.

**Gemini** is billed per token, and a request's instruction preamble, candidate-song list and thinking cost are all paid per call regardless of how many titles it carries.
Grouping therefore sends large chunks (`CHUNK_SIZE` in `src/shared/gemini_client.py`) rather than many small ones - see the measured table in that file.
Failures are retried at the transport layer inside `gemini_client`.
If a Gemini request fails after retries, the videos stay unassigned for a later `regroup` or `regroup --ai` run.
Rate limits and transient server errors use jittered backoff.
Grouping requests pass a JSON Schema via Interactions `response_format`, so the API enforces parseable output.
Errors that cannot succeed - a bad key, a malformed request - are not retried at all, since every attempt is a billed request.

## Data files

| Path | What it is |
|---|---|
| Data repo (`REGISTRY_DATA_REPO_URL`) | channels, videos, songs (same-song groupings), view_snapshots, rejected_videos - the durable source of truth, as SQL text. See [Git-synced registry database](#git-synced-registry-database). |
| `data/.registry-data/` | Local checkout of the data repo `sync`/`pull`/`push` use. Its own separate git repository. Git-ignored. |
| `data/.registry_working.db` | Local SQLite working copy used by registry commands and `chart`. `pull` and `sync` rebuild it from the data repo; `push` and `sync` publish it back; every other command that uses it works locally without pulling or pushing. Safe to delete once local changes are pushed. Git-ignored. |
| `data/registry.<timestamp>.pre-decouple.db` | Local backup written before a `decouple`. Git-ignored. |
| `data/registry.<timestamp>.pre-pull.db` | Local backup of the working copy written before `pull` or `sync` overwrites it. Only the 3 most recent are kept. Git-ignored. |
| `data/channels/<genre>_manual.yaml` | Hand-curated channel additions per genre. Tracked in git. |
| `data/channels/<genre>_exclude.yaml` | Hand-curated channel exclusions per genre. Tracked in git. |
| `data/channels/<genre>_manual_videos.yaml` | Hand-curated individually pinned videos per genre. Tracked in git. |
| `data/charts.yaml` | Named chart definitions. Tracked in git. |
| `data/songs.csv` | Legacy manual/search workflow's working file and run-history. Tracked in git. |
| `data/charts/<chart_name>.csv` | Per-chart working file and run-history, one per entry in `charts.yaml`. |
| `data/.api_usage.json` | Today's API spend counters. Git-ignored, resets daily. |

## Tuning worker pools

Sync and `regroup --ai` send Gemini requests in sequence for each channel.
Each request can match songs created by earlier requests.

### Download and encode

`src/render/pipeline.py` downloads and encodes clips through two independent thread pools: `--download-workers` (default 6), `--encode-workers` (default 3).

- **Download workers**: bounded by network bandwidth and YouTube's per-IP rate limiting.
- **Encode workers**: bounded by hardware - GPU encode session capacity (NVENC/QSV/AMF) or CPU core count (`libx264` fallback).

### Rule of thumb by connection speed

Assuming ~15s clips at 1440p, default frame rate (roughly 10-25 MB per clip):

| Connection speed | `--download-workers` | `--encode-workers` (GPU) | `--encode-workers` (CPU only) | Bottleneck |
|---|:---:|:---:|:---:|---|
| < 25 Mbps | 2-3 | 2 | 1-2 | Network |
| 25-100 Mbps | 4-6 (default) | 3 (default) | 2-3 | Balanced |
| 100-300 Mbps | 6-8 | 3-4 | 3-4 | YouTube-side rate limiting |
| 300+ Mbps / very fast link | 8-10 | 4-6 | ~physical cores / 2 | Encode hardware |

For a 200 Mbps connection: `python run.py csv --download-workers 6 --encode-workers 4` (GPU).

### Estimating manually

- Per-clip download time ≈ `clip_size_MB × 8 / per_connection_mbps` + ~3-5s fixed overhead (connection setup, format negotiation).
- Per-clip encode time ≈ 2-5s on GPU, 10-30s on CPU (`libx264 -preset fast`).
- Encode workers beyond `download_workers × (download_time_per_clip / encode_time_per_clip)` sit idle.

## Tests

```bash
python -m unittest discover -s tests -t .
```

Standard library `unittest`, no extra dependencies and no test runner to install.

No test reaches the network, spends API quota, or touches `data/.registry_working.db` - every one builds its own in-memory database, and the YouTube and Gemini calls are stubbed.
The suite is therefore safe to run while a `sync` is in progress.

Several tests are differential: they keep a simple reference implementation as an oracle and assert the production implementation matches it across randomized inputs.
That is how the SQL view lookup and the artist-matching index are pinned, and any test whose docstring says *"Do not optimise"* is one of those oracles.

> **Note:** Video clips and databases are excluded from version control via `.gitignore` (GitHub file size limits).
>
> Online `csv`, `search`, and `chart` runs check PyPI for a newer yt-dlp release.
> A successful check is cached for 24 hours.
> If a newer release is available, the run prints `pip install -U "yt-dlp[default,deno]"` so you can upgrade when ready.
> Other dependencies: `pip install -r requirements.txt --upgrade`.
