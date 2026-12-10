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
from collections.abc import Iterable
from datetime import date

import requests

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"
_WBGETENTITIES_BATCH_SIZE = 50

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
_USER_AGENT = "SongRankingBot/1.0 (https://github.com/tranbao0/SongRanking)"
_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "application/sparql-results+json",
}
_API_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "application/json",
}

GENRE_QIDS = {
    "kpop": "Q213665",
    "jpop": "Q131578",
}

_GENRE_ANCHORS = {
    "kpop": {"country_qid": "Q884", "lang_qid": "Q9176", "wiki_prefix": "ko"},
    "jpop": {"country_qid": "Q17", "lang_qid": "Q5287", "wiki_prefix": "ja"},
}

# Title script of each genre's native-language names. Uploads on shared
# channels often credit an artist only in this script (정서주, not Jung Seo Joo).
_NATIVE_NAME_LANGS = {
    "kpop": ("ko", re.compile(r"^[가-힣0-9]+(?: [가-힣0-9]+)*$")),
}
_NATIVE_NAMES_BATCH_SIZE = 150

_QID_RE = re.compile(r"Q\d+$")
_EXACT_QID_RE = re.compile(r"^Q\d+$")
_TIME_YEAR_RE = re.compile(r"^\+(\d{4})-")
_START_YEAR_PROPS = ("P571", "P2031")

_HUMAN_QID = "Q5"
_FEMALE_P21 = frozenset({"Q6581072", "Q1052281"})
_MALE_P21 = frozenset({"Q6581097", "Q2449503"})
_GIRL_GROUP_P31 = frozenset({"Q641066", "Q11446438", "Q109289221"})
_BOY_GROUP_P31 = frozenset({"Q216337", "Q11578153"})
_COED_GROUP_P31 = frozenset({"Q28503947"})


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
    if genre in _NATIVE_NAME_LANGS:
        try:
            names = fetch_native_names(genre, [c["source_ref"] for c in channels if c["source_ref"]])
        except requests.RequestException as e:
            print(f"  [wikidata] Native-name lookup failed ({e}), keeping stored names")
        else:
            for channel in channels:
                channel["native_names"] = names.get(channel["source_ref"], [])
    return channels


def fetch_native_names(genre: str, qids: Iterable[str]) -> dict[str, list[str]]:
    """
    Return each QID's labels and aliases in the genre's native language,
    keeping only names written fully in that language's script. Whitespace
    runs (including ideographic spaces) collapse to one space.
    """
    lang, script = _NATIVE_NAME_LANGS[genre]
    clean_qids = list(dict.fromkeys(
        q.strip() for q in qids if isinstance(q, str) and _EXACT_QID_RE.match(q.strip())
    ))
    names: dict[str, list[str]] = {}
    for start in range(0, len(clean_qids), _NATIVE_NAMES_BATCH_SIZE):
        values = " ".join(f"wd:{q}" for q in clean_qids[start:start + _NATIVE_NAMES_BATCH_SIZE])
        query = (
            f"SELECT ?artist ?name WHERE {{ VALUES ?artist {{ {values} }} "
            "{ ?artist rdfs:label ?name } UNION { ?artist skos:altLabel ?name } "
            f'FILTER(LANG(?name) = "{lang}") }}'
        )
        for row in _query_bindings(query):
            qid_match = _QID_RE.search(row.get("artist", {}).get("value", ""))
            name = " ".join(row.get("name", {}).get("value", "").split())
            if qid_match and script.match(name):
                found = names.setdefault(qid_match.group(0), [])
                if name not in found:
                    found.append(name)
    return {qid: sorted(found) for qid, found in names.items()}


def _claim_entity_ids(entity: dict, prop: str) -> list[str]:
    """Extract non-deprecated entity QIDs from a Wikidata claims property."""
    ids: list[str] = []
    for statement in entity.get("claims", {}).get(prop, []):
        if statement.get("rank") == "deprecated":
            continue
        value = statement.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(value, dict):
            target_id = value.get("id")
            if isinstance(target_id, str) and _EXACT_QID_RE.match(target_id):
                ids.append(target_id)
    return ids


def _fetch_entities_batch(qids: list[str]) -> dict[str, dict]:
    """Fetch claims for up to 50 Wikidata QIDs via wbgetentities with retry/backoff."""
    last_exc: requests.RequestException | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = requests.get(
                WIKIDATA_API_ENDPOINT,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(qids),
                    "props": "claims",
                    "format": "json",
                },
                headers=_API_HEADERS,
                timeout=20,
            )
            response.raise_for_status()
            raw_entities = response.json().get("entities", {})
            entities: dict[str, dict] = {}
            for key, ent in raw_entities.items():
                if not isinstance(ent, dict):
                    continue
                entities[key] = ent
                redirect_from = (ent.get("redirects") or {}).get("from")
                if isinstance(redirect_from, str) and redirect_from:
                    entities[redirect_from] = ent
            return entities
        except requests.RequestException as e:
            last_exc = e
            if attempt == _MAX_ATTEMPTS - 1:
                break
            delay = _BACKOFF_BASE * (2 ** attempt) + random.uniform(0, 1.0)
            print(f"  [wikidata] wbgetentities failed ({e}) - retrying in {delay:.1f}s")
            time.sleep(delay)
    raise last_exc


def _fetch_entities_chunked(qids: list[str]) -> dict[str, dict]:
    entities: dict[str, dict] = {}
    for start in range(0, len(qids), _WBGETENTITIES_BATCH_SIZE):
        chunk = qids[start:start + _WBGETENTITIES_BATCH_SIZE]
        entities.update(_fetch_entities_batch(chunk))
    return entities


def _classify_gender_pair(has_female: bool, has_male: bool, *, solo: bool) -> str | None:
    if solo:
        if has_female and not has_male:
            return "female_solo"
        if has_male and not has_female:
            return "male_solo"
        return None
    if has_female and has_male:
        return "coed_group"
    if has_female:
        return "girl_group"
    if has_male:
        return "boy_group"
    return None


def fetch_act_types(qids: Iterable[str]) -> dict[str, str]:
    """
    Classify Wikidata entity QIDs into act types via the Action API
    (wbgetentities, up to 50 QIDs per request).

    Humans (P31=Q5) resolve via P21 to female_solo / male_solo.
    Groups resolve via P31, group-level P21, or member (P527) P21 genders
    to girl_group / boy_group / coed_group. Unknown entities are omitted.
    """
    clean_qids = list(dict.fromkeys(
        q.strip() for q in qids if isinstance(q, str) and _EXACT_QID_RE.match(q.strip())
    ))
    if not clean_qids:
        return {}

    entities = _fetch_entities_chunked(clean_qids)
    classified: dict[str, str] = {}
    pending_members: dict[str, list[str]] = {}

    for qid in clean_qids:
        ent = entities.get(qid)
        if not ent or "missing" in ent:
            continue
        p31 = set(_claim_entity_ids(ent, "P31"))
        p21 = set(_claim_entity_ids(ent, "P21"))

        if _HUMAN_QID in p31:
            act_type = _classify_gender_pair(bool(p21 & _FEMALE_P21), bool(p21 & _MALE_P21), solo=True)
            if act_type:
                classified[qid] = act_type
            continue

        if p31 & _COED_GROUP_P31:
            classified[qid] = "coed_group"
            continue
        is_girl_p31 = bool(p31 & _GIRL_GROUP_P31)
        is_boy_p31 = bool(p31 & _BOY_GROUP_P31)
        if is_girl_p31 or is_boy_p31:
            act_type = _classify_gender_pair(is_girl_p31, is_boy_p31, solo=False)
            if act_type:
                classified[qid] = act_type
            continue

        group_p21_type = _classify_gender_pair(bool(p21 & _FEMALE_P21), bool(p21 & _MALE_P21), solo=False)
        if group_p21_type:
            classified[qid] = group_p21_type
            continue

        members = _claim_entity_ids(ent, "P527")
        if members:
            pending_members[qid] = members

    if pending_members:
        missing_member_qids = list(dict.fromkeys(
            member_qid
            for member_qids in pending_members.values()
            for member_qid in member_qids
            if member_qid not in entities
        ))
        if missing_member_qids:
            entities.update(_fetch_entities_chunked(missing_member_qids))

        for qid, member_qids in pending_members.items():
            has_female = False
            has_male = False
            for member_qid in member_qids:
                member_ent = entities.get(member_qid)
                if not member_ent or "missing" in member_ent:
                    continue
                member_p21 = set(_claim_entity_ids(member_ent, "P21"))
                if member_p21 & _FEMALE_P21:
                    has_female = True
                if member_p21 & _MALE_P21:
                    has_male = True
            act_type = _classify_gender_pair(has_female, has_male, solo=False)
            if act_type:
                classified[qid] = act_type

    return classified


def _claim_years(entity: dict, prop: str) -> list[int]:
    """Extract years from non-deprecated time claims dated to at least year precision."""
    years: list[int] = []
    for statement in entity.get("claims", {}).get(prop, []):
        if statement.get("rank") == "deprecated":
            continue
        value = statement.get("mainsnak", {}).get("datavalue", {}).get("value")
        if not isinstance(value, dict) or not isinstance(value.get("time"), str) or value.get("precision", 0) < 9:
            continue
        match = _TIME_YEAR_RE.match(value["time"])
        if match:
            years.append(int(match.group(1)))
    return years


def fetch_start_years(qids: Iterable[str]) -> dict[str, int]:
    """Return the earliest inception (P571), else work period start (P2031), year for each QID."""
    clean_qids = list(dict.fromkeys(
        q.strip() for q in qids if isinstance(q, str) and _EXACT_QID_RE.match(q.strip())
    ))
    if not clean_qids:
        return {}
    entities = _fetch_entities_chunked(clean_qids)
    years: dict[str, int] = {}
    for qid in clean_qids:
        ent = entities.get(qid) or {}
        for prop in _START_YEAR_PROPS:
            if found := _claim_years(ent, prop):
                years[qid] = min(found)
                break
    return years
