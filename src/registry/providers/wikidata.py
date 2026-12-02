"""
Wikidata SPARQL-based channel discovery. Authoritative source: any artist
Wikidata tags with the target genre and links to a YouTube channel (P2397)
is included. This is the only automated discovery source; label and
distributor channels, which have no artist entry here, are curated in
data/channels/<genre>_manual.yaml instead.

Deliberately does not filter on "instance of" (P31) - restricting to
"musical group" would exclude solo artists (e.g. PSY), so the only
requirement is the genre tag itself.
"""

import random
import re
import time
from datetime import date

import requests

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"

# A transient blip (timeout, connection reset, a 5xx) shouldn't cost an
# entire sync's channel discovery for every genre - see discover_channels.
_MAX_ATTEMPTS = 3
_BACKOFF_BASE = 2.0

# One YouTube channel ID (P2397) per artist is typical; genre (P136) subclass
# reasoning (P279*) catches artists tagged with a more specific sub-genre.
# Require at least one country, language, work-location, group-origin, or
# genre-language Wikipedia anchor so mistagged foreign acts do not enter.
_QUERY = """
SELECT ?artist ?artistLabel ?youtubeChannel WHERE {{
  ?artist wdt:P136/wdt:P279* wd:{genre_qid} .
  ?artist wdt:P2397 ?youtubeChannel .
  FILTER(
    EXISTS {{ ?artist (wdt:P495|wdt:P27|wdt:P17) wd:{country_qid} }}
    || EXISTS {{ ?artist wdt:P1412 wd:{lang_qid} }}
    || EXISTS {{ ?artist wdt:P937/wdt:P17* wd:{country_qid} }}
    || EXISTS {{ ?artist wdt:P463/wdt:P495 wd:{country_qid} }}
    || EXISTS {{ ?sitelink schema:about ?artist ; schema:isPartOf <https://{wiki_prefix}.wikipedia.org/> }}
  )
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
}}
"""

# Wikidata's usage policy asks for a descriptive User-Agent identifying the
# tool and a contact point, rather than a generic client string.
_HEADERS = {
    "User-Agent": "SongRankingBot/1.0 (https://github.com/tranbao0/SongRanking)",
    "Accept": "application/sparql-results+json",
}

GENRE_QIDS = {
    "kpop": "Q213665",
    "jpop": "Q131578",
}

_GENRE_ANCHORS = {
    "kpop": {"country_qid": "Q884", "lang_qid": "Q9176", "wiki_prefix": "ko"},
    "jpop": {"country_qid": "Q17", "lang_qid": "Q5287", "wiki_prefix": "ja"},
}

_QID_RE = re.compile(r"Q\d+$")


def _query_bindings(query: str) -> list[dict]:
    """
    Run the SPARQL query, retrying a transient failure (timeout, connection
    error, a 5xx) up to _MAX_ATTEMPTS times before letting it propagate.
    Raises requests.RequestException if every attempt fails - the caller
    (discovery.sync_channels) decides how to treat one genre's discovery
    failing without taking the rest of the run down with it.
    """
    last_exc: requests.RequestException | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = requests.get(
                SPARQL_ENDPOINT,
                params={"query": query, "format": "json"},
                headers=_HEADERS,
                timeout=30,
            )
            response.raise_for_status()
            return response.json()["results"]["bindings"]
        except requests.RequestException as e:
            last_exc = e
            if attempt == _MAX_ATTEMPTS - 1:
                break
            delay = _BACKOFF_BASE * (2 ** attempt) + random.uniform(0, 1.0)
            print(f"  [wikidata] Query failed ({e}) - retrying in {delay:.1f}s")
            time.sleep(delay)
    raise last_exc


def discover_channels(genre: str) -> list[dict]:
    """
    Return channel entries for `genre` found via Wikidata.
    Each entry: {channel_id, genre, display_name, source, source_ref, added_date}
    """
    genre_qid = GENRE_QIDS.get(genre)
    if genre_qid is None:
        return []

    anchor = _GENRE_ANCHORS[genre]
    bindings = _query_bindings(_QUERY.format(genre_qid=genre_qid, **anchor))

    missing = sorted({
        row.get("artist", {}).get("value", "")
        for row in bindings
        if _QID_RE.search(row.get("artistLabel", {}).get("value", ""))
        and row.get("artist", {}).get("value", "")
    })
    if missing:
        values = " ".join(f"wd:{_QID_RE.search(uri).group(0)}" for uri in missing)
        label_query = (
            "SELECT ?artist ?label WHERE { VALUES ?artist { "
            f"{values} }} ?artist rdfs:label ?label }}"
        )
        labels = {}
        for row in _query_bindings(label_query):
            label = row.get("label", {})
            choice = (label.get("xml:lang", ""), label.get("value", ""))
            artist = row.get("artist", {}).get("value", "")
            if artist in missing and choice[1] and (artist not in labels or choice < labels[artist]):
                labels[artist] = choice
        for row in bindings:
            artist = row.get("artist", {}).get("value", "")
            if artist in labels and _QID_RE.search(row.get("artistLabel", {}).get("value", "")):
                row["artistLabel"] = {"value": labels[artist][1]}

    channels = []
    for row in bindings:
        channel_id = row.get("youtubeChannel", {}).get("value", "").strip()
        if not channel_id:
            continue
        artist_uri = row.get("artist", {}).get("value", "")
        qid_match = _QID_RE.search(artist_uri)
        channels.append({
            "channel_id":   channel_id,
            "genre":        genre,
            "display_name": row.get("artistLabel", {}).get("value", channel_id),
            "source":       "wikidata",
            "source_ref":   qid_match.group(0) if qid_match else None,
            "added_date":   date.today().isoformat(),
        })
    return channels
