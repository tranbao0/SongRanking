# Manual song-grouping prompt

For grouping the registry's songs with Claude Code instances.

Making, Behind, reaction, commentary, trailer, teaser, and similar non-song uploads are filtered at catalog time (`shared/mv_filter.py`) and recorded in `rejected_videos` (`src/registry/catalog.py`) so they never receive a `songs` row.
Existing non-song rows in `videos` are handled by an excision pass that sets `song_id = NULL` and deletes empty `songs` rows (see `## How to excise`).

## How to shard

Grouping is sharded by a song's **anchor channel** (`songs.channel_id`), never by an arbitrary row range.
Two uploads of one song can only be merged if the same instance sees both.
A song's variants all share one anchor, and no valid merge crosses artists, so sharding by anchor channel cannot split a song across instances.
Sharding by `song_id` or `LIMIT/OFFSET` can split a song permanently, because grouping is additive and never revisits a video.

Run each terminal instance in the repo root with a different `SHARD` and the same `SHARD_COUNT`.

```
SHARD_COUNT = 6      SHARD = 0, 1, 2, 3, 4, 5
```

Shard sizes are uneven because a distributor's catalogue dwarfs a single artist's, which is fine because shards are independent.

For large sweeps run with parallel agent shards, give each shard a disjoint list of `channel_id`s and batch by total song count rather than channel count.
Pack many small channels (1-10 songs) into one shard and give large label or aggregator channels smaller channel counts.
Give each parallel shard its own scratch file (`data/.grouping-audit/shards/scratch-{N}.txt`) and progress log (`data/.grouping-audit/shards/progress-{N}.json`) rather than writing concurrently to `data/.grouping-audit/progress.json`, which can corrupt it.
Merge each shard's progress file into `progress.json` and delete the shard file only after that shard finishes.
Keep parallel shard count within the account's usage ceiling; if a shard is interrupted mid-run, resume it from its shard progress file rather than starting a fresh agent without its channel list.

## Before starting any instance

The registry lives in a git-synced data repo (see README's "Git-synced registry database" section).
Its git history keeps a full record of every pushed state, so no separate dump step is needed.
For an extra local copy before a large multi-session pass, copy the local working copy aside:

```bash
cp data/.registry_working.db "data/registry-backup-$(date +%Y%m%d-%H%M%S).db"
```

Check whether `data/.registry_working.db` holds unpushed local work before running `python run.py pull` or any command that calls `db.pull_to_local()` (such as `sync`).
A pull always rebuilds the local working copy from scratch from the data repo and discards unpushed local edits (commands that operate on the local working copy only - `decouple`, `regroup`, `merge-versions`, `clean-db`, and `audit` - do not pull or push automatically).
Look for signs of unpushed work (such as a lower `songs` count than expected or a recent `progress.json` entry with no matching push) before pulling.
If a pull overwrites local work, `db.pull_to_local()` keeps the 3 most recent `data/registry.<timestamp>.pre-pull.db` backups before rebuilding.

Run applying instances **one at a time** unless concurrent application is explicitly guarded.
Concurrent writers to the same local SQLite file can corrupt it, and interleaved edits are hard to untangle if a batch fails mid-shard.
The safest pattern is to let instances produce plans in parallel and apply them in sequence.
If sibling shards run `python run.py push` concurrently, a transient `git pull --ff-only` conflict can occur and resolves on a short wait-and-retry (~5s).

### Session file layout

All grouping-audit sidecars live under `data/.grouping-audit/` (gitignored as a unit - never commit this directory).
Do not write audit scratch next to `data/.registry_working.db` or as loose `data/.audit_*` files.

```
data/.grouping-audit/
  progress.json              # durable "channels already reviewed" log
  state.json                 # headless grouping_audit trigger state
  log.jsonl                  # headless agent transcript (when audit runs)
  shards/
    progress-{N}.json        # per-shard progress while parallel agents run
    scratch-{N}.txt          # per-shard working notes
  candidates/                # candidate-list dumps for a session
  scripts/                   # one-off apply/precheck scripts for a session
  reports/                   # session summaries / reports
```

Rules for agents writing files here:
- Durable progress -> `progress.json` (or `shards/progress-{N}.json` while a parallel shard is in flight; merge into `progress.json` and delete the shard file when that shard finishes).
- Freeform notes and title dumps while reading -> `shards/scratch-{N}.txt` (or a file under `reports/` for a whole-registry sweep).
- Generated candidate lists -> `candidates/`.
- One-off Python scripts to apply a batch -> `scripts/` (delete after the session's merges are verified - see Procedure step 7).
- Lasting rules and worked examples -> this doc, not a scratch file.

---

## The prompt

Paste this into each instance, replacing `SHARD` and `SHARD_COUNT`.

````
You are grouping songs in the local working-copy SQLite file at
data/.registry_working.db (see src/registry/db.py's module docstring).
Edit only that file, because db.push_from_local() publishes from it to the
data repo. Before you start, confirm the working copy is current: if it
does not hold unpushed local edits and was not just refreshed by `sync` or
`python run.py pull`, pull it yourself:

    python -c "from registry import db; db.pull_to_local()"

Commands that edit only the local working copy (`decouple`, `regroup`,
`merge-versions`, `audit`) do not pull or push automatically. Check for
unpushed local work before pulling, because a pull rebuilds the working
copy from scratch from the data repo.

When your session's approved batches are applied, push them back so the
data repo (the source of truth every machine reads) has them:

    python -c "from registry import db; db.push_from_local()"

Push at the end of each session, not only at the end of a multi-session
pass, so an interrupted session does not leave completed merges sitting
only in the local file.

You are instance SHARD of SHARD_COUNT. Work ONLY on your shard.

## Session files

All audit sidecars go under `data/.grouping-audit/` (gitignored). Do not
write loose `data/.audit_*` / `data/.apply_*` files. Layout:

- `progress.json` - durable reviewed-channel log (this instance: also
  `shards/progress-SHARD.json` while in flight; merge into `progress.json`
  when done and delete the shard file)
- `shards/scratch-SHARD.txt` - working notes
- `candidates/` - candidate-list dumps
- `scripts/` - one-off apply/precheck scripts (delete after verified)
- `reports/` - session summaries

See the doc's "Session file layout" section for the full convention.

## Your shard

Songs whose anchor channel falls in your shard:

    SELECT s.song_id, s.canonical_title, s.channel_id
    FROM songs s
    WHERE (SELECT rowid FROM channels ch WHERE ch.channel_id = s.channel_id) % SHARD_COUNT = SHARD

For each of those songs, also fetch its videos:

    SELECT video_id, title, channel_id FROM videos WHERE song_id = ?

Note that a channel's own uploads are not identical to `songs.channel_id`
(the anchor). A song's anchor often sits on the artist's own channel even
when one of its videos was uploaded to a label or broadcaster channel. To
inspect every song represented in a specific channel's uploads, query
through `videos`:

    SELECT DISTINCT s.song_id, s.canonical_title
    FROM videos v
    JOIN songs s ON s.song_id = v.song_id
    WHERE v.channel_id = ?
    ORDER BY s.song_id

## What you are deciding

Each song row is one or more video uploads. Some songs that belong in a
single entry are split across several song rows because the free matching
tiers only merge titles that normalize identically. Your job is to find
those splits and merge them, and to excise non-song uploads.

You are NOT re-grouping everything from scratch. Existing groupings are
generally valid; you are merging split song rows, excising non-song rows,
and splitting obvious over-merges when you spot them.

Check `data/.grouping-audit/progress.json` before reading a channel. An
already-reviewed channel only needs re-reading when its video count has
grown.

If `songs` is empty or nearly every video has `song_id IS NULL`, the
registry was decoupled (see `src/registry/decouple.py`) and has not been
regrouped. Stop and run `python run.py regroup` first (add `--genre` to
scope it) so the free deterministic tiers run before manual review.

`videos.tags` stores each video's uploader-supplied YouTube tags (empty or
NULL when absent). Treat tags only as a supporting hint, never as grounds
to override the title or native-script text.

## Do this by reading, not by writing matching code

Do the matching yourself by reading titles and applying judgment, including
reading Hangul, Japanese, and Chinese script directly. Do NOT write a
script, regex, or fuzzy-matching heuristic to generate merge candidates
within a single channel you are reading. Plain `SELECT` queries to pull
titles are expected; code that scores or clusters single-channel titles for
you is not.

**Whole-registry candidate sweeps (narrow exception):** a script is
appropriate to surface candidates at whole-registry scope for fixed rules
that per-channel reading structurally cannot reach:

1. **Cross-channel duplicate detection.** Reading one channel's uploads
   (`WHERE videos.channel_id = ?`) misses duplicates uploaded to a
   different channel and anchored to the same artist channel. Pull every
   `(song_id, channel_id, canonical_title)` from `songs`, normalize each
   title (starting with `unicodedata.normalize('NFC', title)`), strip
   bracket/parenthetical content and common presentation-format words
   (Live Clip, MV, Dance Practice, Official Video, etc.), group by
   `(songs.channel_id, normalized_title)`, and inspect every group with
   more than one `song_id`. Confirm each candidate by reading before
   merging; never auto-apply.
2. **Non-song excision sweep.** Matching non-song keywords broadly across
   the registry by regex and then reading the full candidate list to
   hand-exclude real song titles (such as "Behind U", "Behind The Shine",
   "Talk that Talk") is appropriate for binary non-song classification.
   For "behind", anchoring to a production noun (mv, stage, clip, practice,
   vcr, concert, shooting, bonus, encore, performance) avoids false
   positives on real song titles.

**Unicode normalization caution:** any candidate-generation script must
call `unicodedata.normalize('NFC', title)` before applying regexes or
character classes. Decomposed (NFD) Hangul uses Jamo (`\u1100-\u11ff`)
rather than precomposed Hangul syllables (`가-힣`), so filtering with
`가-힣` without NFC normalization strips the Korean title and collapses
unrelated songs on the same channel into one false cluster.

The boundary: a script may surface candidates at whole-registry scope for
your reading, never decide a merge or classification.

## Rules

### MERGE (same song by the same artist)

Merge uploads of the same underlying song by the same artist:

- **Every presentation format:** official MV, M/V, lyric video, ENG lyric
  video, dance practice (any camera: fix, moving cam, close-up, front cam,
  vertical, horizontal, onetake, day 1/2/3 progress), choreography video or
  demo, performance MV/video/film, special or conceptual performance film
  and its rehearsal, stage practice, live clip, stage, stage cam, broadcast
  stage, encore, showcase, concert or festival stage, fancam, member focus
  cam, visualizer, lyric ASMR, lyric calligraphy video, plain audio, self
  MV, fan music video project, member-produced alternate edit, and game or
  avatar dance video (such as ZEPETO).
- **Intro performances, special stages, and award-show/year-end stages** of
  the artist's own song, and their practice videos.
- **Channel series clips** (such as BANGTAN BOMB, T:TIME) showing a stage
  or practice of one named song, dance-practice or performance-video sketch
  clips of one song, and combined talk-and-stage broadcasts that include an
  actual performance of the song.
- **Different live occasions and repeat broadcasts** of the same song
  (differing by date, show name, or event), and cross-edit (`교차 편집`)
  compilations of one song's stages.
- **Every arrangement and mix:** remix (including named producer/DJ remixes
  and numbered remix-EP rollouts), acoustic, instrumental (`Inst.`), vocal,
  karaoke, a cappella, sped-up, slowed, band ver., piano ver., live ver.,
  drama ver., busking ver.
- **Every `(... Ver.)` or `(... Version)` tag, with no exception:** bare
  numbered or lettered tags (`Ver. A` / `Ver. B`, `Ver.1` / `Ver.2`),
  themed or concept tags (`Winter ver.`, `SKZOO ver.`, `Halloween ver.`),
  producer or DJ alias tags, member-name tags, tags inside the quoted song
  title (`"CEREMONY (KARMA Version)"`), and arrangements for a named
  occasion (`(Rock Ver.)` at a festival, `(Christmas Ver.)` at an awards
  show). Also alternate official cuts and rollouts: `Director's Cut`,
  `Extended ver.`, `Uncut`, `B-side`, `Plan A` / `Plan B`,
  `Part.1` / `Part.2`, `#1 MV` / `#2 Performance Video`, and alternate
  lighting cuts (`Sunlight` / `Moonlight`).
- **Language versions:** `(Japanese Ver.)`, `(English Ver.)`,
  `(Chinese Ver.)`, `(Korean Ver.)`, and explicit translated title pairs
  (`Love Shot` / `宣告 (Love Shot)`).
- **Romanization, native script, and title formatting:** the same song in
  another romanization or in native script (`Supernova` / `슈퍼노바`),
  stylized punctuation, spacing, brackets, an `[MV]` prefix, abbreviation
  or expansion, and an upload that names the song only by an unambiguous
  hashtag (`#babystep`).
- **Same artist across scripts, formatting, or persona:** `PLAVE` and
  `PLAVE(플레이브)`, `Eric Nam` and `Eric Nam (에릭남)`, `MIMI (OH MY GIRL)`
  and `MIMI(미미) (OH MY GIRL)`, or a known solo persona and group-member
  name (`Agust D` and `SUGA`).
- **Equivalent collaborator credits:** a producer credit and a `feat.`
  credit naming the same collaborator (`Produced by X` vs. `feat. X`), and
  two uploads of the same language version where one omits the headline
  `feat.` credit in its title.

### DO NOT MERGE (keep separate)

Each of these is still a song upload: keep it in its own song row (merging
only with other uploads of that same cover, medley, or solo take) and never
excise it:

- **Different artists**, even with identical titles, including two artists'
  takes on one OST title.
- **Numbered or qualified sequels:** `"Supernova"` and `"Supernova 2"`.
- **Native-script (Hangul, Japanese, Chinese) titles that differ by even
  one character**, unless they are an explicit language-version pair.
  Compare them character by character.
- **Different `feat.` or collaboration credits:** `feat. X` vs. `feat. Y`,
  or a version with an added guest verse and one without.
- **Covers and parodies:** `"Original Song by X"` or `"Original Song: X"`,
  special stages of another artist's song, cover contests, survival-show
  contestants, variety-segment self-cam covers, and comedic MV parody
  series.
- **Medleys or combo videos** that name two or more songs
  (`"Candle" & "I Feel You"`). Never merge a medley into one of the songs
  it names.
- **Per-member solo `"Original Stage"` takes** where each member performs
  the whole song alone.
- **Uncertain identity:** when unsure, DO NOT merge. A wrong merge silently
  corrupts a chart entry by fusing two songs' view counts; a missed merge
  only leaves them separate and recoverable later.

### EXCISE (non-song content - `song_id = NULL`)

Non-song uploads get no `songs` row (see `## How to excise`):

- Behind the scenes, making, MV behind, stage behind, MV shooting, MV
  shooting sketches, `메이킹`, `비하인드`, `촬영 현장`, `촬영기`,
  `MV 촬영 브이로그`, filming-set footage, pre-shoot clips, NG cuts,
  bloopers, and 2010s titles where `BTS` means "Behind The Scenes"
  (`'SHOCK' (BTS: Music Video pt.1)`).
- MV commentary, `코멘터리`, `MV 해석`, `MV Theory`, and on-camera
  opinions about stages.
- Reactions, `리액션`, watch-alongs, and nostalgia/retrospective series
  that revisit other artists' MVs without a cover credit.
- Fanchant and `응원법` guides.
- Release countdowns, MV event milestone celebrations (`달성 영상`),
  subscriber-milestone or fan-naming-contest clips, and view-milestone or
  pledge (`공약`, `[공약영상]`) videos, even when their title names a
  content type.
- Poster, MD, and jacket shoots.
- Vlogs, talk segments, episodes of the artist's own variety or vlog shows,
  dorm logs, afterparty talks, standby or monitoring footage, greetings,
  announcements, staff features, and episodic MV documentaries.
- Teasers, trailers, movie sneak peeks, `미리보기` previews, multi-track
  audio snippets or audio guides, promotional spots, viewing guides, tech
  demos, casting or fan-event promos, farewell or encore VCRs naming no
  song, and concert history retrospectives.

**Judge the content, not the keyword:** real song titles contain words like
"Behind" (`"Behind U"`, `"Behind The Shine"`) and "Talk" (`"Talk that Talk"`,
`"Small Talk"`, `"BODY TALK"`, `"Love Talk"`). Covers, medleys, special
stages, stage cams, lyric clips that play the song, MV parodies, and
talk-and-stage broadcasts with a performance are song uploads - never
excise them.

### Worked examples

#### Presentation formats and camera tags

- **Live/lyric/performance/choreography formats against plain MV - MERGE:**
  `Live Clip`, `Lyric Video`, `ENG Lyric Video` (captions on the same
  recording), `Performance Video`, `Performance Film`, `Conceptual
  Performance Film` and its `Rehearsal`, `Choreography Video`, `Dance
  Practice`, `Dance Ver.`, `Performance Ver.`, `Choreography Ver.`,
  `Visual ver.`, `Close-up ver.`, `Onetake Ver.`, `Front-cam Choreography`,
  `Moving Cam ver.` (e.g. VIXX `"향 (Scentist)"` Dance Practice Video
  `(Moving Cam ver.)` with its Official M/V), and `[MV]`-prefixed or
  bracket/underscore-restyled uploads all merge with the plain MV.
- **Per-member focus cuts and fancams - MERGE:** `[#JAEHYUN Focus] ...
  Dance Practice`, `[Jackson 직캠(Fancam)] ... Stage`, vertical
  dance-practice cuts, and visual-only `"Special Lyric Video (Member Ver.)"`
  montages over the same audio track merge with the group version.
- **Official-rollout cuts and alternate edits - MERGE:** `Plan A` /
  `Plan B`, `#1 MV` / `#2 Performance Video` / `#3 Performance Video`,
  `Part.1` / `Part.2`, `(B-side)`, `(Extended ver.)`, `(Vertical ver.)`,
  `(Uncut Ver.)`, `(Director's Cut)`, and alternate lighting/color-grade
  cuts (`"Sunlight/Fixed"` vs. `"Moonlight/Fixed"`) merge into the one
  song.
- **Multi-day and multi-part practice rollouts - MERGE:** `"Day 1/2/3"`
  (`일차`) dance-practice progress uploads, and themed multi-part dance
  practice rollouts such as `평민에서 왕까지 EP.01/02/03` (a 3-part
  costumed Dance Practice of one song, not a making-of series), merge into
  the song.
- **Self MVs and fan/member alternate edits - MERGE:** `"Self MV"`, `"Fan
  Music Video Project"`, and member-produced alternate edits merge with
  the song (unless framed as a view-milestone/pledge `[공약영상]` clip,
  which is excised).
- **Game/avatar-rendered dance videos - MERGE:** `BLACKPINK X Selena Gomez
  - 'Ice Cream' DANCE PERFORMANCE VIDEO (in ZEPETO)` renders the same audio
  and choreography through a virtual-avatar game; merge with the plain M/V.
- **Hashtag-only song identification - MERGE:** a title with no readable
  song name in the visible text but an unambiguous hashtag (such as
  `#babystep`) matches that song's existing group.

#### Ver. tags

Every `(... Ver.)` or `(... Version)` tag merges with the plain song,
whether bare, themed, member-named, producer-named, occasion-named, or
inside the quoted title:

- **Bare numbered or lettered tags - MERGE:** TRAX `"초우(初雨) (Cold Rain)
  MV Ver. A/B"`, Chu Ga Yeoul `"나 같은 건 없는 건가요 MV Ver. 1/2"`, OH MY
  GIRL `"LIAR LIAR (ver.2)"`, and B1A4 `"LONELY(없구나) (Ver.2)"` merge
  with their plain counterparts.
- **Themed, concept, and sub-brand tags - MERGE:** SUPER JUNIOR
  `"Callin' (Winter ver.)"` / `"(Winter for Spring ver.)"`, DIA
  `"Paradise (Hope ver.)"` / `"(Dream ver.)"`, aespa `(æ-aespa Ver.)`,
  `"NEXZOO ver."`, `"SKZOO ver."`, `"GROUND SOCCER Ver."`, `"ZOMBIE
  PERFORMANCE"`, `"Halloween ver."`, and ATEEZ `"Ice On My Teeth"`
  `(Double Pepperoni Ver.)` / `(OIive Alive Ver.)` / `(TELL ME BYE Ver.)`
  and `"Lemon Drop (TOPPINGS Drift Ver.)"` all merge with the plain song.
- **Tags inside or outside the quoted title - MERGE:** both `"CEREMONY"
  Dance Practice (Marching Band Ver.)` and `"CEREMONY (KARMA Version)"`
  merge with `"CEREMONY"`.
- **Occasion-named arrangement tags - MERGE:** `"(Rock Ver.)"` performed
  at a festival and `"(Christmas Ver.)"` performed at a year-end awards
  show merge with the plain song.
- **Performance-style and member tags - MERGE:** `(Live Ver.)`,
  `(Band Ver.)`, `(Drama Ver.)`, `(Busking Ver.)`, `(Onetake Ver.)`,
  `(Piano Ver.)`, `Adrenaline Choreography Demo (SAN Ver.)`, and
  `[LYRIC ASMR] "Song" (Member Ver.)` (such as GOT7 `"Miracle"`) merge with
  the plain song.

#### Arrangements and remixes

- **Standard arrangements - MERGE:** `(Acoustic Ver.)`, `(Instrumental)`,
  `(Inst.)`, `(Vocal Ver.)`, `(Karaoke Ver.)`, `(Remix)`, `(Sped Up Ver.)`,
  `(Slowed)`, and a cappella uploads merge with the plain song and with
  each other (for example, `Vocal Ver.` with `Band Ver.`, instrumental
  audio uploads such as Maywish's, and sped-up uploads such as Lee
  Ju-eun's).
- **Named producer/DJ remixes - MERGE:** `(Sara Landry Remix)`,
  `(Champions Remix)`, `"LEMONADE (2Spade Remix)"` with `"LEMONADE"`, and
  Monsta X `WHO DO U LOVE? (will.i.am REMIX - Audio) ft. French Montana`
  with `WHO DO U LOVE?` (same headline feature) all merge with the plain
  song.
- **Producer/DJ names as bare Ver. tags - MERGE:** ATEEZ
  `BAD (Steve Aoki Ver.)` / `(Ofenbach Ver.)` / `(James Carter Ver.)` /
  `(LEEZ Ver.)` / `(Ollounder Ver.)` merge with `BAD`.
- **Numbered remix-EP rollouts - MERGE:** `WORK Pt.2 - ATEEZ X Don Diablo`,
  `Pt.3 - ... X Eden-ary`, and `Pt.4 - ... X G-Eazy` merge with `WORK`.

#### Language versions

- **Same-artist language versions - MERGE:** `(Korean Ver.)`,
  `(Chinese Ver.)`, `(Japanese Ver.)`, `(English Ver.)`, and explicit
  translated title pairs (`Love Shot` / `宣告 (Love Shot)`) merge with the
  original-language song regardless of video format. This includes sung
  language versions (such as AleXa's English-Ver. vocal take), dance
  practices (RIIZE `"Love 119 (Japanese Ver.)"` Dance Practice), and
  paired performance videos (ZHOUMI Chinese-Ver. / Korean-Ver. `"Uncontact
  LIVE Performance Video"`).
- **Dual-language sub-units - MERGE:** SM's `EXO-K` Korean Ver. and
  `EXO-M` Chinese Ver. of the same song (`"MAMA"`, `"History"`) are a
  language-version pair of one artist, EXO; merge them together with each
  unit's MV, Dance Practice, and version uploads.

#### Live occasions and broadcasts

- **Repeat broadcasts differing by date or show name - MERGE:**
  `KBS WORLD TV 250711` vs. `...250704`, and `Stage @ SBS Inkigayo
  2015.11.01` vs. `...2015.10.25` (common on KBS WORLD TV, JYP, and TXT,
  where one song often has 5-15 stage uploads).
- **Different live occasions with distinct titles - MERGE:** `"End of Year
  Stage"` and `"Christmas Special Stage"`, award-show Stage CAMs, and
  concert stages of the same song all merge (for example, BTS `"Dynamite"`,
  `"Black Swan"`, `"FAKE LOVE"`, `"Boy With Luv"`, `"Dionysus"`, `"IDOL"`,
  `"Life Goes On"`, `"DNA"`, `"ON"`, and `"MIC Drop"`; BLACKPINK
  `"DDU-DU DDU-DU"`, `"Kill This Love"`, `"BOOMBAYAH"`, `"Pink Venom"`,
  `"Shut Down"`, `"Typa Girl"`, `"JUMP"`, `"Ready For Love"`, and
  JENNIE/LISA/ROSE solo stages).
- **Broadcaster lyrics-overlay and re-aired clips mixed with official
  uploads - MERGE:** on channels such as SEVENTEEN's (which mixes PLEDIS
  official uploads with KBS WORLD TV re-broadcasts), Official MV, Official
  Audio, Dance Practice, Performance Video, Director's Note, KBS
  lyrics-overlay clips, and ENG Lyric Videos of the same song all merge
  (e.g. `MAESTRO`, `LOVE MONEY FAME`, `손오공`, `HOME;RUN`, `Rock with
  you`, `HOT`, `THUNDER`).
- **Single-song stage cross-edits - MERGE:** a `"교차 편집"` (cross-edit)
  compilation of one song's live broadcast stages merges into that song
  (it compiles one song's performances, not multiple songs).
- **Channel series single-song stage or practice clips - MERGE:** BANGTAN
  BOMB, T:TIME, and similar clips that show a stage or practice of one
  named song (`Last day of 'FAKE LOVE' stage`, `V's hard dance practice`)
  merge into that song.
- **Combined talk-and-stage broadcasts - DO NOT EXCISE (MERGE if single
  song):** KBS WORLD TV `"TALK & STAGE"` broadcasts (2AM, SOLAR, KISS OF
  LIFE, HYOLYN & RALRAL) and NCT `"Behind Story & Live Stage"` contain a
  real live performance; keep them as song uploads rather than excising
  them as talk/behind content.

#### Medleys and intro performances

- **Medleys and multi-song stages - KEEP SEPARATE:** `"Candle" & "I Feel
  You" Comeback Stage` and `Intro & 딱 좋아` (when `Intro` is a separate
  track) name two or more songs; keep each as its own song row, never
  merged into one of the named songs and never excised.
- **Single-song intro and award-show stages - MERGE:** `'IDOL' Intro
  Performance @2018 MMA` and `2019 MMA 'Dionysus' Intro Performance Dance
  Practice` are performances or practices of one song by that artist; merge
  into that song.

#### Covers, parodies, and solo stages

- **Covers by another performer - KEEP SEPARATE:** titles marked `"Original
  Song by X"` or `"Original Song: X"`, special stages of another artist's
  song, fan choreography-cover-contest winners, survival-show and
  competition-show contestants (including `EP`-numbered performances on
  shows like `THE ORIGIN` or `KandiSilkWayStar`), and variety-segment
  self-cam covers stay separate from the original artist's song and are
  never excised.
- **Comedic MV parodies - KEEP SEPARATE (do not excise):** a full
  comedic reenactment of another artist's MV (such as the `하와유.MOV`
  series) is a parody performance, not Making/Behind footage; give it its
  own song row.
- **Per-member solo `"Original Stage"` takes - KEEP SEPARATE:** when each
  member performs the entire song solo (not a camera angle on one shared
  group performance), keep the solo takes separate. Contrast with
  per-member `"Stage Cam (focus)"` cuts of one group performance, which
  merge.
- **Same OST title by different artists - KEEP SEPARATE:** when a drama
  OST has several named artists release separate takes under the same
  title, keep each artist's take separate.
- **`"Various Artists"` vs. a named artist - KEEP SEPARATE:** an identical
  title credited to `"Various Artists"` may be a compilation rather than
  that artist's own upload; keep separate unless identity is certain.

#### Feat. and collaboration credits

- **Different `feat.` credits or added guest verse - KEEP SEPARATE:**
  `(feat. GURU RANDHAWA)` vs. `(feat. SANTOS BRAVOS)` vs. no feature, and
  BTS `"IDOL"` vs. `"IDOL (Feat. Nicki Minaj)"` (where she raps an added
  verse), stay separate because the guest collaboration differs.
- **Same `feat.` credit, different camera cut - MERGE:**
  `(Choreo Close-up ver.)` and `(Choreo Full Shot ver.)` carrying the same
  feature credit merge.
- **Producer credit vs. `feat.` credit for the same collaborator - MERGE:**
  `"Produced by X"` and `"feat. X"` on an otherwise identical title name
  the same collaborator on the same recording; merge.
- **Headline `feat.` credit omitted on another video format of the same
  language version - MERGE:** LE SSERAFIM `"HOT (English Ver.) feat. JADE"`
  (MV) and `"HOT (English Ver.) Performance Film"` (no feat. credit in the
  title) are the same English recording in different video formats; merge.

#### Native script, romanization, and artist names

- **Romanization vs. native script - MERGE:** `"Supernova"` / `"슈퍼노바"`
  and BTS `Stage SELF CAM '앙팡맨 by BTS'` / `'Anpanman' Stage CAM`
  (`앙팡맨` is a Korean phonetic rendering of `"Anpanman"`) merge despite
  sharing no Latin characters.
- **Same artist under solo persona vs. group-member name - MERGE:** Agust D
  `'대취타' Live Clip` and BTS `SUGA's Daechwita Sword Dance Practice`
  combine native script (`대취타`) vs. romanization (`Daechwita`) with two
  names for the same artist; merge.
- **Artist names across scripts and formatting - SAME ARTIST:** `PLAVE` /
  `PLAVE(플레이브)`, `Eric Nam` / `Eric Nam (에릭남)`, and `MIMI (OH MY
  GIRL)` / `MIMI(미미) (OH MY GIRL)` each refer to one artist.
- **Different native-script titles sharing an English title - KEEP
  SEPARATE:** Minseo has two different songs both titled `"Growing Up"` in
  English with different Korean parentheticals; native script differs, so
  keep them separate.

#### Cross-channel duplicates

- **Artist channel vs. aggregator, label, or broadcaster channel - MERGE:**
  a song already grouped on the artist's own channel often has an unmerged
  duplicate on an aggregator or broadcaster channel - most commonly 1theK
  (`UCweOkPb1wVVH0Q0Tlj4a5Pw`), HYBE LABELS, or KBS WORLD TV - because
  bracket or underscore styling differed enough to miss the exact-match
  tier (for example, IVE `"Supernova Love"` on both IVE's own channel and
  1theK, and unmerged Live Clip or Stage Clip uploads on channels such as
  Weeekly, IU, CNBLUE, NCT DREAM, GFRIEND, SF9, and N.Flying). Use the
  whole-registry normalize-and-cluster sweep by `(songs.channel_id,
  normalized_title)` to surface these rather than relying on per-channel
  `LIKE` queries.

#### Non-song content shapes

- **Behind, Making, Commentary, Reaction - EXCISE:** `(Making Ver.)`,
  `MV Behind`, `MV Making`, `MV Commentary`, `Self MV 촬영 현장 BEHIND`,
  `MV Shooting Behind`, `Stage Behind`, `Back Stage Behind`, `Live Clip
  Behind`, `VCR Behind`, `Music Video Behind`, `메이킹`, `비하인드`,
  `촬영 현장`, `촬영기`, `MV 촬영 브이로그`, `"Before shooting MV"`,
  `나 혼자 산다 Reaction | KEY 'BAD LOVE' MV`,
  `놀라운 토요일(Amazing Saturday) Reaction | ...`, `MV 리액션`, and
  `MV 해석` / `MV Theory`.
- **2010s `BTS` meaning "Behind The Scenes" - EXCISE:** in older
  Cube/BEAST-era titles such as `'SHOCK' (BTS: Music Video pt.1)`, `BTS`
  means behind-the-scenes footage, not the group BTS. Excise it, and detach
  it if title normalization fused it into the plain MV.
- **Shooting and filming-set footage without "Behind"/"Making" - EXCISE:**
  BTS `'FIRE' MV Shooting - <thing>` / `'FIRE' MV Shooting- '<Member>'
  Follow ver.`, `"@MV Filming Set"` per-member clips (contrast with
  `"@ [Stage Name]"` and `"@ Debut Showcase"` focus cams, which are real
  performances and merge), and `"Choreographers BTS"` staff features.
- **Episodic production documentaries, vlogs, and talk segments - EXCISE:**
  tripleS `MV ep.01`-`ep.11`, `EP.14 M/V BEHIND`, `Ep.31 ... 코멘터리`,
  `Ep.11 ... 촬영기`, `Talk Marathon.mp4 ⏵ 'X' MV Filming`, `JINHO-LOG
  EP.06/07 ... 촬영 Behind`, dorm-log `"뒤풀이 TALK"`, afterparty/talk
  vlogs, fan-lyric-rewrite bits, performance-tips discussions,
  `"[Member] is directing a new music video?!"` vlogs, backstage `"standby
  time"` and `"monitoring time"`, on-camera member opinions about other
  members' solo stages, and general artist vlog/variety shows (MONSTA X
  `"몬채널"`, ITZY `"ITZY? ITZY!"`) even when an episode title mentions
  `"Dance Practice"`.
- **Promos, milestones, previews, and VCRs - EXCISE:** `MV EVENT 달성 영상`,
  `미리보기`, view-milestone or pledge (`공약`, `[공약영상]`) videos even
  when their title names a content type (`"...MV 200만뷰 안무영상"`, pledge
  `"Self MV"`), subscriber-milestone/fan-naming-contest clips, multi-track
  `"Audio Snippet"` / `"Audio Guide"` previews, movie `"Sneak Peek"`
  trailers, tour/event `"Spot"` promos naming no song, `"viewing guide"` /
  `"how to watch"` clips, `"360 Reality Audio"` tech demos,
  casting-call/fan-participation promos, NG-cut blooper reels, farewell or
  encore VCRs naming no song, between-song New Year's stage greetings,
  `"SOLO CONCERT HISTORY"` retrospectives, watch-alongs, and nostalgia
  series revisiting other artists' MVs without a `"Cover by"` credit.
- **Real song titles containing "Behind" or "Talk" - DO NOT EXCISE:**
  `"Behind U"`, `"Behind You"`, `"Behind The Shine"`, `"Behind the page"`,
  `"Hands Behind My Back"`, `"GOTTA TALK TO YOU/U"`, `"BODY TALK"`,
  `"Small Talk"`, `"Talk that Talk"`, `"Talk Saxy"`, `"Love Talk"`,
  `"Can We Talk Again"`, `"We don't talk together"`, and `"Cherry Talk"`
  are real song titles.

#### Over-merges and channel metadata

- **True over-merges to split:** if a deterministic or AI pass wrongly
  fused two different songs (such as KNK's `SUNSET` performance video fused
  into `RIDE`, or Minseo's two different `"Growing Up"` songs with
  different Korean parentheticals) or fused a non-song upload into a real
  song (such as N.O.M's `"I'm so sexy"` M/V with a `[BEHIND]` video fused
  in), fix it opportunistically using the split SQL in `## How to apply a
  merge` or per-`video_id` excision in `## How to excise`.
- **Wrong channel `display_name` metadata:** a broadcaster or artist
  channel's `display_name` can be wrong (for example, a Wikidata error
  giving `"Tacos de asada y cebollin"` for TXT's channel). This does not
  affect grouping, which keys on `channel_id` and video titles; report it
  separately as a channel-metadata issue.
- **Wrong anchor channel:** a song anchored to the wrong channel from a
  coincidental artist-name match (such as a Weeekly song anchored to the
  `"After School"` channel) is an anchor-assignment issue outside a
  merge/excise pass. Flag it rather than doing a cross-shard manual edit
  (`python run.py clean-db` handles misplaced anchors).

## How to apply a merge

Keep the LOWEST `song_id` of the group as the survivor.

    UPDATE videos SET song_id = <survivor> WHERE song_id IN (<others>);
    UPDATE songs SET canonical_title = <shortest title among all the
        group's videos> WHERE song_id = <survivor>;
    DELETE FROM songs WHERE song_id NOT IN
        (SELECT song_id FROM videos WHERE song_id IS NOT NULL);

`canonical_title` renders on the chart overlay, and the convention is the
shortest title in the group.

To split a genuinely different song out of an over-merged group:

    INSERT INTO songs (channel_id, canonical_title, grouped_at)
    VALUES (<same anchor channel_id>, <that video's title>,
        strftime('%Y-%m-%dT%H:%M:%f','now'));
    UPDATE videos SET song_id = last_insert_rowid()
    WHERE video_id = '<video_id>';

## How to excise Making/Behind (or any other non-song content)

Non-song rows stay in `videos` during a grouping pass, with `song_id` set
to `NULL` so they do not form a song entry:

    UPDATE videos SET song_id = NULL WHERE video_id IN (<the video_ids>);
    DELETE FROM songs WHERE song_id NOT IN
        (SELECT song_id FROM videos WHERE song_id IS NOT NULL);

Always excise by `video_id`, not `song_id`: when a Making/Behind video sits
merged with real song uploads under one `song_id`, detaching only its
`video_id` leaves the real song intact. The cleanup `DELETE` removes any
`songs` row that becomes empty while leaving populated groups untouched.

Never `DELETE` from `videos`. Never touch a song outside your shard.

## Procedure

1. Read your shard's songs and their video titles.
2. Work through it in batches you can reason about carefully (~100 songs).
   Accuracy matters far more than speed here. A shard can contain thousands
   of songs - that is expected, not a reason to shortcut per-title reading
   with a single-channel clustering script (see above). If a shard is
   large, say so plainly rather than quietly scoping down.
3. For each batch, list the proposed merges (`song_id`s, titles, one line
   of reasoning each) and get confirmation before applying that batch
   rather than accumulating the whole shard into one giant dry-run. Once
   given standing permission to apply without asking each time, keep the
   same batch size and quality and report what you applied.
4. Apply each approved batch in its own transaction (survivor selection,
   `canonical_title` recompute, empty-song cleanup), and verify integrity
   after every batch, not only at the end.
5. On a large registry, work spans more than one session. Maintain
   `data/.grouping-audit/progress.json` (gitignored with the rest of
   `data/.grouping-audit/` - see "Session file layout" above) recording
   which channels are fully reviewed and where you stopped in the current
   one, so a resumed session does not re-read finished channels or skip
   unfinished ones. Put all other session scratch (candidate dumps,
   one-off scripts, reports, shard notes) under the matching subdirectory
   there - never as loose `data/.audit_*` / `data/.apply_*` files.
6. Verify and report, both per batch and at the end of a session:

    -- must both be 0
    SELECT COUNT(*) FROM videos v WHERE v.song_id IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM songs s WHERE s.song_id = v.song_id);
    SELECT COUNT(*) FROM songs s WHERE NOT EXISTS
      (SELECT 1 FROM videos v WHERE v.song_id = s.song_id);

    -- and the video count must be unchanged from when you started
    SELECT COUNT(*) FROM videos;

   Report: songs before, songs after, merges applied, and any case you
   deliberately left alone because you were not confident.
7. Clean up session scratch before treating the session as done. Files
   under `data/.grouping-audit/candidates/`, `scripts/`, `reports/`, and
   `shards/` are local working notes only - they must never land in this
   repo (the whole `data/.grouping-audit/` tree is gitignored). Delete
   session scratch once the session's merges are verified so a later agent
   cannot re-run an apply script against an updated database. Keep
   `data/.grouping-audit/progress.json` (durable reviewed-channel log) and
   `state.json` / `log.jsonl` when the headless auditor wrote them. Keep
   timestamped DB backups under `data/` only until after a successful push,
   then delete them. Any new judgment call not already covered belongs in
   this doc's "Worked examples" section under the fitting topic, written as
   an undated present-tense example, not in a scratch file.
````

---

## After all shards finish

```bash
python -m unittest discover -s tests -t .
python -c "import sqlite3; print(sqlite3.connect('data/.registry_working.db').execute('pragma integrity_check').fetchone()[0])"
python -c "from registry import db; db.push_from_local()"
```

Confirm every shard has pushed (or push once here after applying all shards' changes to the local working copy) before treating the pass as done, because the data repo is what the next sync/chart run and every other machine reads.
Delete leftover session scratch under `data/.grouping-audit/{candidates,scripts,reports,shards}/` and any pre-merge DB backups once the push succeeds (same cleanup as Procedure step 7).
Keep `progress.json` (and `state.json` / `log.jsonl` if present).

Cross-shard merges are not attempted by design.
A song split across two anchors is rare and indicates a misplaced anchor, which should be fixed at the source or via `python run.py clean-db` rather than by hand here.
