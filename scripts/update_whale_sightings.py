#!/usr/bin/env python3
"""
Update whale_sightings.json from curated sources.

Deterministic:
- No "search the whole web"
- Pulls from curated URLs in config/sources.yml
- Parses pages with:
  - orcanetwork_recent_sightings (custom)
  - generic_dated_page (generic HTML parsing)
  - rss_feed (RSS/Atom parsing via feedparser)
  - inaturalist_api (iNaturalist public API: taxon + place + date window)

Enforces:
- Pins must be in water (uses global-land-mask; nudges offshore if needed)

Outputs JSON array entries that match your Swift model, now with optional photo fields:
id, name, species, info, date, latitude, longitude, area, source, behaviors,
photoURL, photoLicense, photoAttribution
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests
import yaml
from bs4 import BeautifulSoup
from dateutil import tz

# Requires: pip install feedparser
import feedparser

# Requires: pip install global-land-mask
try:
    from global_land_mask import globe
except Exception:
    globe = None


# Southern Right Whale and Bryde's Whale added Aug 2026 for Australia / New Zealand
# coverage. Both were previously missing from this set, which meant every record for
# them was silently dropped by the `species not in ALLOWED_SPECIES` filters below —
# including the whole obis_southern_right_whale_australia source, which had never
# produced a single sighting. Southern rights are the iconic AU/NZ winter whale and
# Bryde's is the resident species of the Hauraki Gulf (Auckland).
#
# No app release is required to display these: the app derives its species filter
# chips from the data, falls through to the raw species name, and uses a default pin.
# The \u00a0 (non-breaking space) before "Whale" is DELIBERATE. App builds up to and
# including v31 treat any species containing "right whale" as "Southern Right Whale"
# (Whale.swift isSouthernRight). The non-breaking space looks identical on screen but
# does not match that check, so shipped apps show the correct name. Always use this
# constant (and the same escape in sources.yml); do not retype the name by hand.
NORTH_ATLANTIC_RIGHT = "North Atlantic Right\u00a0Whale"

ALLOWED_SPECIES = {
    "Orca", "Humpback", "Sperm whale", "Blue Whale", "Gray Whale", "Fin Whale",
    "Great White Shark", "Southern Right Whale", "Bryde's Whale",
    NORTH_ATLANTIC_RIGHT,
}

DEAD_KEYWORDS = frozenset([
    "dead", "deceased", "carcass", "stranded", "beached", "washed up",
    "washed ashore", "mortality", "decompos", "dead whale", "whale carcass",
    "dead animal", "entangled and dead", "found dead",
])

# Known individually-catalogued whales: individual_id → display name
KNOWN_INDIVIDUALS: Dict[str, str] = {
    # Southern Resident orcas (Center for Whale Research)
    "orca_j02": "Granny", "orca_j16": "Slick", "orca_j17": "Princess Angeline",
    "orca_j19": "Shachi", "orca_j22": "Oreo", "orca_j26": "Mike",
    "orca_j27": "Blackberry", "orca_j28": "Polaris", "orca_j34": "Doublestuf",
    "orca_j35": "Tahlequah", "orca_j36": "Alki", "orca_j37": "Hy'Shqa",
    "orca_j38": "Cookie", "orca_j39": "Mako", "orca_j40": "Suttles",
    "orca_j41": "Eclipse", "orca_j42": "Echo", "orca_j45": "Se-Yi'-Chn",
    "orca_j46": "Star", "orca_j47": "Notch", "orca_j51": "Nova",
    "orca_j52": "Sonic", "orca_j53": "Kiki", "orca_j56": "Tofino",
    "orca_k11": "Georgia", "orca_k12": "Sequim", "orca_k13": "Skagit",
    "orca_k20": "Spock", "orca_k21": "Cappuccino", "orca_k22": "Deadhead",
    "orca_k25": "Scoter", "orca_k26": "Lobo", "orca_k33": "Tika",
    "orca_k34": "Cali", "orca_k35": "Sonata", "orca_k36": "Comet",
    "orca_k38": "Coho", "orca_k39": "Sooke", "orca_k42": "Kelp",
    "orca_l84": "Nyssa", "orca_l87": "Onyx", "orca_l88": "Wave Walker",
    "orca_l90": "Ballena", "orca_l92": "Crewser", "orca_l94": "Calypso",
    "orca_l95": "Nigel", "orca_l98": "Luna", "orca_l105": "Fluke",
    "orca_l109": "Solstice", "orca_l119": "Joy",
    # Gulf of Maine humpbacks (Stellwagen Bank NMS catalog)
    "humpback_salt": "Salt", "humpback_pepper": "Pepper",
    "humpback_freckles": "Freckles", "humpback_braid": "Braid",
    "humpback_nile": "Nile", "humpback_putter": "Putter",
    "humpback_infinity": "Infinity", "humpback_tornado": "Tornado",
    "humpback_colt": "Colt", "humpback_reflection": "Reflection",
    "humpback_monkey": "Monkey",
    # PCFG gray whales (Oregon Coast Aquarium / GEMM Lab)
    "gray_earhart": "Earhart", "gray_patch": "Patch",
    "gray_cascade": "Cascade", "gray_scarlett": "Scarlett",
    "gray_roller": "Roller", "gray_limpet": "Limpet",
    # Bremer Canyon orcas (Australia)
    "orca_au_el_notcho": "El Notcho", "orca_au_blade": "Blade",
    "orca_au_hookfin": "Hookfin", "orca_au_nibbles": "Nibbles",
    # Dominica sperm whales (Project CETI / Shane Gero)
    "sperm_digit": "Digit", "sperm_fingers": "Fingers",
    "sperm_pinchy": "Pinchy", "sperm_mysterio": "Mysterio",
    # Gulf of St. Lawrence blue whales
    "blue_ol_blue": "Ol' Blue",
}

# Regex patterns to extract catalog numbers from iNaturalist text
CATALOG_PATTERNS = [
    # Southern/Northern Residents: J35, K21, L87
    (re.compile(r'\b([JKL])[-\s]?0*(\d{1,3})\b'),
     lambda m: f"orca_{m.group(1).lower()}{int(m.group(2)):02d}"),
    # Bigg's / Transient orcas: T046, T123A
    (re.compile(r'\b(T\d{2,3}[A-Z]?\d*)\b'),
     lambda m: f"orca_biggs_{m.group(1).lower()}"),
    # PCFG gray whales: PCFG-047 or PCFG 47
    (re.compile(r'\bPCFG[-\s]?0*(\d{1,3})\b', re.IGNORECASE),
     lambda m: f"gray_pcfg_{int(m.group(1)):03d}"),
    # North Atlantic right whales: #1234
    (re.compile(r'#(\d{4})\b'),
     lambda m: f"rightwhale_{m.group(1)}"),
]

# iNaturalist OFV field names that carry individual whale IDs
OFV_ID_FIELDS = {
    "whale id", "individual id", "catalog number", "catalog #",
    "photo id", "photo-id", "cetacean id", "whale catalog", "animal id",
}

MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
)

# Set in main() from config.max_days so parsers can use it
GLOBAL_MAX_DAYS = 14

# Set in main() from config.allowed_inat_photo_licenses
GLOBAL_ALLOWED_INAT_PHOTO_LICENSES: Optional[set[str]] = None


# -------------------------
# OBIS API constants
# -------------------------

OBIS_BASE = "https://api.obis.org/v3"

# Maps OBIS WoRMS AphiaID -> species name used in the pipeline
# WoRMS AphiaIDs used to QUERY OBIS. Each verified against marinespecies.org Dec 2026.
# The old table had Orca as 137013 (the genus Balaenoptera), Gray Whale as 137119
# (sperm whale) and Sperm whale as 137117 (harbour porpoise).
OBIS_APHIA_IDS: Dict[str, int] = {
    "Orca":                 137102,  # Orcinus orca
    "Humpback":             137092,  # Megaptera novaeangliae
    "Gray Whale":           137112,  # Eschrichtius robustus
    "Blue Whale":           137090,  # Balaenoptera musculus
    "Fin Whale":            137091,  # Balaenoptera physalus
    "Sperm whale":          137119,  # Physeter macrocephalus
    "Southern Right Whale": 220222,  # Eubalaena australis
    "Bryde's Whale":        137089,  # Balaenoptera edeni
    NORTH_ATLANTIC_RIGHT:   159023,  # Eubalaena glacialis
}

# Scientific name -> the name shown in the app.
SCIENTIFIC_TO_SPECIES: Dict[str, str] = {
    "orcinus orca":           "Orca",
    "megaptera novaeangliae": "Humpback",
    "physeter macrocephalus": "Sperm whale",
    "physeter catodon":       "Sperm whale",
    "balaenoptera musculus":  "Blue Whale",
    "eschrichtius robustus":  "Gray Whale",
    "balaenoptera physalus":  "Fin Whale",
    "eubalaena australis":    "Southern Right Whale",
    "eubalaena glacialis":    NORTH_ATLANTIC_RIGHT,
    "balaenoptera edeni":     "Bryde's Whale",
    "balaenoptera brydei":    "Bryde's Whale",
    "carcharodon carcharias": "Great White Shark",
}

def species_from_scientific(*names: Optional[str]) -> Optional[str]:
    """The app species for a record's OWN scientific name, or None if we don't show it.

    Database records (OBIS, GBIF, ALA) must be labelled with this and never with the
    source's force_species. force_species says what we ASKED for; when a taxon ID in
    the query was wrong, stamping it on the results put one Risso's dolphin on the map
    as five different whales, and fin whales on it as orcas.
    """
    for n in names:
        words = (n or "").lower().split()
        if len(words) >= 2:
            sp = SCIENTIFIC_TO_SPECIES.get(f"{words[0]} {words[1]}")
            if sp:
                return sp
    return None


# -------------------------
# Land / ocean enforcement
# -------------------------

def require_landmask() -> None:
    if globe is None:
        raise RuntimeError(
            "global-land-mask is not available. Ensure 'global-land-mask' is in requirements.txt and installed."
        )

def wrap_lon(lon: float) -> float:
    while lon > 180:
        lon -= 360
    while lon < -180:
        lon += 360
    return lon

def is_land(lat: float, lon: float) -> bool:
    require_landmask()
    return bool(globe.is_land(lat, lon))

_OFFSHORE_OFFSETS: List[Tuple[float, float]] = [
    (0.00, 0.00),
    (0.02, 0.00), (-0.02, 0.00),
    (0.00, 0.02), (0.00, -0.02),
    (0.03, 0.03), (0.03, -0.03),
    (-0.03, 0.03), (-0.03, -0.03),
    (0.05, 0.00), (-0.05, 0.00),
    (0.00, 0.05), (0.00, -0.05),
    (0.08, 0.00), (-0.08, 0.00),
    (0.00, 0.08), (0.00, -0.08),
    (0.12, 0.00), (-0.12, 0.00),
    (0.00, 0.12), (0.00, -0.12),
    (0.18, 0.00), (-0.18, 0.00),
    (0.00, 0.18), (0.00, -0.18),
    (0.22, 0.00), (-0.22, 0.00),
    (0.00, 0.22), (0.00, -0.22),
]

def ensure_ocean(lat: float, lon: float) -> Optional[Tuple[float, float]]:
    try:
        lat = float(lat)
        lon = wrap_lon(float(lon))
    except Exception:
        return None

    if not (-90.0 <= lat <= 90.0):
        return None

    if not is_land(lat, lon):
        return lat, lon

    for dlat, dlon in _OFFSHORE_OFFSETS[1:]:
        la = lat + dlat
        lo = wrap_lon(lon + dlon)
        if -90.0 <= la <= 90.0 and not is_land(la, lo):
            return la, lo

    return None


# -------------------------
# Helpers
# -------------------------

def now_local(tz_name: str) -> datetime:
    return datetime.now(tz.gettz(tz_name))

def to_date_str(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")

def slugify(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s

def species_key(species: str) -> str:
    return {
        "Orca": "orca",
        "Humpback": "humpback",
        "Sperm whale": "sperm",
        "Blue Whale": "blue",
        "Gray Whale": "gray",
        "Fin Whale": "fin",
    }.get(species, slugify(species))

def clamp_nudge(lat: float, lon: float, dlat: float, dlon: float) -> Tuple[float, float]:
    dlat = max(-0.05, min(0.05, dlat))
    dlon = max(-0.05, min(0.05, dlon))
    return lat + dlat, lon + dlon

def infer_behaviors(text: str) -> List[str]:
    t = (text or "").lower()
    out = ["reported"]
    if any(k in t for k in ["hunt", "predation", "prey", "kill"]):
        out.append("hunting")
    if any(k in t for k in ["feed", "feeding", "lunge", "krill"]):
        out.append("feeding")
    if "breach" in t:
        out.append("breaching")
    if any(k in t for k in ["call", "hydrophone", "vocal"]):
        out.append("vocalizing")
    if any(k in t for k in ["travel", "headed", "northbound", "southbound", "moving"]):
        out.append("traveling")

    seen = set()
    deduped = []
    for b in out:
        if b not in seen:
            deduped.append(b)
            seen.add(b)
    return deduped

# -------------------------
# Geo helpers
# -------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


# -------------------------
# Source reliability scoring (used for deduplication)
# Higher = keep this one when merging duplicates
# -------------------------

def _source_score(c: "Candidate") -> int:
    sk = (c.source_key or "").lower()
    src = (c.source or "").lower()
    if sk.startswith("acartia_"):
        return 6
    if c.individual_id:
        return 5
    if c.photo_url and ("inaturalist" in src or sk.startswith("inat_")):
        return 5
    if "inaturalist" in src or sk.startswith("inat_"):
        return 4
    if sk.startswith("obis_") or sk.startswith("gbif_"):
        return 3
    return 2


def cluster_candidates(candidates: List["Candidate"],
                       km: float = 15.0,
                       hours: float = 24.0) -> List["Candidate"]:
    """
    Merge candidates that are same species, within `km` km, and within `hours`
    of each other. Keeps the highest-scored (most authoritative) from each cluster.
    Logs how many duplicates were removed.
    """
    if not candidates:
        return candidates

    scored = sorted(range(len(candidates)),
                    key=lambda i: _source_score(candidates[i]), reverse=True)
    used = [False] * len(candidates)
    result: List["Candidate"] = []
    removed = 0

    for i in scored:
        if used[i]:
            continue
        c = candidates[i]
        used[i] = True
        for j in scored:
            if used[j] or j == i:
                continue
            d = candidates[j]
            if d.species != c.species:
                continue
            if haversine_km(c.latitude, c.longitude, d.latitude, d.longitude) > km:
                continue
            if abs((c.date - d.date).total_seconds()) / 3600 > hours:
                continue
            used[j] = True
            removed += 1
        result.append(c)

    if removed:
        print(f"[dedup] Merged {removed} duplicate candidate(s) "
              f"({len(candidates)} → {len(result)})")
    return result


# -------------------------
# Seasonal unusualness tagging
# Each rule: (species, lat_min, lat_max, lon_min, lon_max, months, label)
# "expected" = well-documented feeding/breeding range for that season
# "notable"  = outside typical range — worth flagging in the app
# -------------------------

_SEASONAL_RULES: List[Tuple] = [
    # Humpback feeding grounds
    ("Humpback",  62,  82,  -30,  35,  [4,5,6,7,8,9,10],    "Norwegian/Arctic feeding grounds"),
    ("Humpback",  44,  62,  -30,  15,  [4,5,6,7,8,9,10],    "Northeast Atlantic feeding season"),
    ("Humpback",  40,  52,  -75,  -60, [4,5,6,7,8,9,10],    "Gulf of Maine / Bay of Fundy season"),
    ("Humpback",  56,  62,  -50,  -40, [5,6,7,8,9,10],      "Newfoundland feeding grounds"),
    ("Humpback",  18,  24, -162, -154, [11,12,1,2,3,4],     "Hawaii breeding season"),
    ("Humpback", -25,   0,   28,  45,  [6,7,8,9,10,11],     "East Africa / Mozambique corridor"),
    ("Humpback", -10,  10,  -82,  -75, [6,7,8,9,10,11],     "Colombia Pacific breeding season"),
    ("Humpback",  18,  26, -110, -104, [11,12,1,2,3],       "Mexican Pacific breeding season"),
    ("Humpback", -50, -30,  -75,  -55, [5,6,7,8,9,10],      "Patagonian feeding grounds"),
    ("Humpback",  55,  62,  -30,  -10, [4,5,6,7,8,9,10],    "Azores / Iberian waters"),
    # Orca year-round hotspots
    ("Orca",      47,  51, -126, -122, list(range(1,13)),    "Salish Sea (SRKW range)"),
    ("Orca",      67,  72,  12,   18,  [10,11,12,1,2,3],    "Norwegian herring season orcas"),
    ("Orca",     -36, -30,  113,  120, list(range(1,13)),    "Bremer Canyon, Australia"),
    ("Orca",     -46, -38,  -68,  -56, list(range(1,13)),    "Patagonian orca"),
    # Gray Whale migrations
    ("Gray Whale", 22,  30, -116, -109, [1,2,3,4],          "Baja breeding lagoons"),
    ("Gray Whale", 54,  65, -172, -155, [5,6,7,8,9],        "Alaskan feeding grounds"),
    ("Gray Whale", 30,  54, -125, -117, [3,4,5,10,11,12],   "California migration corridor"),
    # Blue Whale
    ("Blue Whale", 36,  42,  -32,  -24, [4,5,6,7,8,9],     "Azores feeding season"),
    ("Blue Whale", 64,  68,  -26,  -12, [6,7,8,9],          "Iceland feeding grounds"),
    ("Blue Whale",  4,  12,   78,   82, [12,1,2,3,4],       "Sri Lanka feeding season"),
    ("Blue Whale", -46, -38,  -76,  -70, [12,1,2,3,4],      "Chile / Chiloé feeding season"),
    # Fin Whale
    ("Fin Whale",  41,  45,   4,   10,  [4,5,6,7,8,9,10],  "Pelagos Sanctuary, Mediterranean"),
    ("Fin Whale",  36,  42,  -32,  -24, [3,4,5,6,7,8,9],   "Azores / NE Atlantic"),
    # North Atlantic Right Whale
    (NORTH_ATLANTIC_RIGHT, 27, 37, -82, -74, [11,12,1,2,3,4], "Southeast US calving season"),
    (NORTH_ATLANTIC_RIGHT, 37, 52, -76, -55, list(range(1,13)), "Northeast feeding and migration waters"),
    # Sperm Whale
    ("Sperm whale", 27, 30,  -18,  -13, list(range(1,13)),  "Canary Islands (year-round)"),
    ("Sperm whale", 14, 18,  -26,  -22, list(range(1,13)),  "Cape Verde (year-round)"),
    ("Sperm whale", 15,  20,   57,   62, list(range(1,13)), "Indian Ocean"),
]

def get_seasonal_status(species: str, lat: float, lon: float, month: int
                        ) -> Optional[str]:
    """Return a human-readable seasonal label if this sighting is in a known
    documented range for this species/season, else None."""
    for rule_species, lat_min, lat_max, lon_min, lon_max, months, label in _SEASONAL_RULES:
        if rule_species != species:
            continue
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max and month in months:
            return label
    return None


def is_notable_sighting(species: str, lat: float, lon: float, month: int) -> bool:
    """True if outside ALL known seasonal ranges — worth flagging as unusual."""
    for rule_species, lat_min, lat_max, lon_min, lon_max, months, _ in _SEASONAL_RULES:
        if rule_species != species:
            continue
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return False  # in a known range (maybe wrong season, but known area)
    return True


def is_dead_observation(text: str, quality_metrics: Optional[list] = None) -> bool:
    t = (text or "").lower()
    if any(kw in t for kw in DEAD_KEYWORDS):
        return True
    if quality_metrics:
        for m in quality_metrics:
            if (m.get("metric") == "alive" and
                    m.get("agree") is False and m.get("disagree") is True):
                return True
    return False


def normalize_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def fetch_text(session: requests.Session, url: str) -> str:
    r = session.get(url, timeout=45)
    r.raise_for_status()
    return normalize_text(r.text)

def within_window(dt: datetime, now_dt: datetime, max_days: int) -> bool:
    if dt.date() > now_dt.date():
        return False
    return (now_dt.date() - dt.date()).days <= max_days

def parse_date_from_url(url: str, tz_name: str) -> Optional[datetime]:
    m = re.search(r"/(\d{4})/(\d{1,2})/(\d{1,2})(?:/|$)", url)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return datetime(y, mo, d, tzinfo=tz.gettz(tz_name))
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", url)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return datetime(y, mo, d, tzinfo=tz.gettz(tz_name))
    return None

_MONTH_NUM = {m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)}
_MON = r"(?:" + "|".join(MONTHS) + r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\b\.?"
_ORD = r"(?:st|nd|rd|th)?"
# "December 28", "Dec 28, 2026", "October 31st, 2026", and ranges such as
# "December 24-26, 2026", which count as their last day.
_MONTH_DAY_RE = re.compile(
    rf"\b(?P<mon>{_MON})[ \t\xa0]+(?P<day>\d{{1,2}}){_ORD}\b(?:\s?[-\u2013]\s?(?P<last>\d{{1,2}}){_ORD}\b)?(?:,?\s+(?P<year>20\d{{2}})\b)?")
# "28 December 2026", "4th December 2026". The year is required, so "5 May ..." is not a date.
_DAY_MONTH_RE = re.compile(rf"\b(?P<day>\d{{1,2}}){_ORD}[ \t\xa0]+(?P<mon>{_MON}),?\s+(?P<year>20\d{{2}})\b")


def _safe_date(y: int, mo: int, d: int, tz_name: str) -> Optional[datetime]:
    """A date, or None when the numbers are not one (13/45/2026, February 30)."""
    try:
        return datetime(y, mo, d, tzinfo=tz.gettz(tz_name))
    except ValueError:
        return None


def best_effort_parse_date(s: str, tz_name: str, today: datetime) -> Optional[datetime]:
    s = (s or "").strip()

    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return _safe_date(y, mo, d, tz_name)

    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$", s)
    if m:
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        return _safe_date(y, mo, d, tz_name)

    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{2,4})$", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        return _safe_date(y, mo, d, tz_name)

    m = _MONTH_DAY_RE.match(s)
    if m:
        month, day, year_s = m.group("mon"), int(m.group("last") or m.group("day")), m.group("year")
    else:
        m = _DAY_MONTH_RE.match(s)
        if not m:
            return None
        month, day, year_s = m.group("mon"), int(m.group("day")), m.group("year")

    mo = _MONTH_NUM[month[:3].lower()]
    dt = _safe_date(int(year_s) if year_s else today.year, mo, day, tz_name)
    if dt and not year_s and dt.date() > today.date():
        dt = _safe_date(today.year - 1, mo, day, tz_name)
    return dt

def detect_species(text: str, force: Optional[List[str]] = None) -> List[str]:
    if force:
        return [s for s in force if s in ALLOWED_SPECIES]

    t = (text or "").lower()
    # Names that contain "orca" or "killer whale" but are not killer whales.
    t = re.sub(r"(?:false|pygmy)\s+killer\s+whales?|orcas\s+island|orca\s+spirit", " ", t)
    hits: List[str] = []

    if any(k in t for k in ["orca", "killer whale", "killer whales", "bigg", "southern resident"]):
        hits.append("Orca")
    if "humpback" in t:
        hits.append("Humpback")
    if "sperm whale" in t or "spermwhale" in t:
        hits.append("Sperm whale")
    if "blue whale" in t or "bluewhale" in t:
        hits.append("Blue Whale")
    if any(k in t for k in ["gray whale", "grey whale", "eschrichtius"]):
        hits.append("Gray Whale")
    if any(k in t for k in ["fin whale", "finback", "balaenoptera physalus"]):
        hits.append("Fin Whale")
    # Southern right: match the qualified forms only. A bare "right whale" is
    # ambiguous (North Atlantic / North Pacific right whales are different species),
    # so it is deliberately not matched here.
    if any(k in t for k in ["southern right", "eubalaena australis", "tohora", "tohorā"]):
        hits.append("Southern Right Whale")
    if any(k in t for k in ["bryde", "balaenoptera edeni", "bryde's whale", "brydes whale"]):
        hits.append("Bryde's Whale")

    seen = set()
    out: List[str] = []
    for s in hits:
        if s in ALLOWED_SPECIES and s not in seen:
            out.append(s)
            seen.add(s)
    return out

def safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None

def try_extract_entry_latlon(entry: Any) -> Optional[Tuple[float, float]]:
    lat = safe_float(entry.get("geo_lat"))
    lon = safe_float(entry.get("geo_long"))
    if lat is not None and lon is not None:
        return lat, lon

    gp = entry.get("georss_point") or entry.get("georss:point")
    if isinstance(gp, str):
        m = re.search(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", gp.strip())
        if m:
            lat = safe_float(m.group(1))
            lon = safe_float(m.group(2))
            if lat is not None and lon is not None:
                return lat, lon

    return None


def normalize_license_code(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().lower()
    return s or None

def normalize_allowed_license_set(raw: Any) -> Optional[set[str]]:
    if raw is None:
        return None
    if not isinstance(raw, list):
        return None

    out = set()
    for item in raw:
        norm = normalize_license_code(item)
        if norm:
            out.add(norm)
    return out if out else None

def upgrade_inat_photo_url(url: str, size: str = "medium") -> str:
    if not url:
        return url

    replacements = [
        ("/square.", f"/{size}."),
        ("/thumb.", f"/{size}."),
        ("/small.", f"/{size}."),
        ("/medium.", f"/{size}."),
        ("/large.", f"/{size}."),
    ]

    upgraded = url
    for old, new in replacements:
        if old in upgraded:
            upgraded = upgraded.replace(old, new)
            break

    return upgraded

def extract_inat_photo_data(
    obs: Dict[str, Any],
    allowed_licenses: Optional[set[str]],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    photos = obs.get("photos") or []
    if not isinstance(photos, list):
        return None, None, None

    fallback: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None

    for photo in photos:
        if not isinstance(photo, dict):
            continue

        license_code = normalize_license_code(photo.get("license_code"))
        attribution = (photo.get("attribution") or "").strip() or None

        url = (
            photo.get("url")
            or photo.get("medium_url")
            or photo.get("large_url")
            or photo.get("small_url")
            or photo.get("thumb_url")
            or photo.get("square_url")
            or ""
        )
        url = str(url).strip()
        if not url:
            continue

        url = upgrade_inat_photo_url(url, size="medium")

        candidate = (url, license_code, attribution)

        if fallback is None:
            fallback = candidate

        if allowed_licenses is None:
            return candidate

        if license_code and license_code in allowed_licenses:
            return candidate

    if allowed_licenses is None:
        return fallback if fallback else (None, None, None)

    return None, None, None


@dataclass
class Candidate:
    date: datetime
    species: str
    name: str
    info: str
    area: str
    source: str
    latitude: float
    longitude: float
    behaviors: List[str]
    source_key: str
    photo_url: Optional[str] = None
    photo_license: Optional[str] = None
    photo_attribution: Optional[str] = None
    individual_id: Optional[str] = None
    individual_name: Optional[str] = None
    # Exact observation time (tz-aware), only when the source provides a real
    # clock time — never synthesised from a date-only value.
    observed_at: Optional[datetime] = None


# -------------------------
# Generic "dated sections" extraction (HTML)
# -------------------------

_WHALE_WORD = r"(?:whales?|humpbacks?|orcas?|killer whales?|finbacks?)"
_NEGATED_RE = re.compile(
    r"\b(?:no|not|never|without|zero|didn.t|weren.t|wasn.t|couldn.t|hop(?:e|ed|ing))\b"
    r"(?!\s+(?:only|just|long|far|shortage|fewer|less|surprise))"
    rf"[^.!?;:,|]{{0,60}}?\b{_WHALE_WORD}\b", re.IGNORECASE)


def drop_negated(text: str) -> str:
    """Remove phrases such as "no whales today" so they are not read as sightings."""
    return _NEGATED_RE.sub(" ", text)


def extract_dated_sections(text: str, tz_name: str, today: datetime,
                           cfg: Optional[Dict[str, Any]] = None) -> List[Tuple[datetime, str]]:
    """Split a page into (date, text about that date).

    Optional config, for pages where the text after a date is not all about it:
      section_end:  regex; the section stops there ("Read More")
      title_before: true when the headline is the line above its date
      title_only:   true to read only that headline
      section_pick: regex; only its first group is read
    """
    cfg = cfg or {}
    patterns = [
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b",
        _DAY_MONTH_RE,
        _MONTH_DAY_RE,
    ]

    matches: List[Tuple[int, int, str]] = []
    for pat in patterns:
        for m in re.finditer(pat, text):
            matches.append((m.start(), m.end(), m.group(0)))
    matches.sort(key=lambda x: (x[0], -x[1]))

    cleaned: List[Tuple[int, int, str]] = []
    last_end = -1
    for s, e, val in matches:
        if s < last_end:
            continue
        cleaned.append((s, e, val))
        last_end = e

    out: List[Tuple[datetime, str]] = []
    for i, (s, e, dstr) in enumerate(cleaned):
        dt = best_effort_parse_date(dstr, tz_name, today)
        if not dt:
            continue
        section = text[e:cleaned[i + 1][0] if i + 1 < len(cleaned) else min(len(text), e + 3000)]
        if cfg.get("section_pick"):
            m = re.search(cfg["section_pick"], section)
            section = m.group(1) if m else ""
        elif cfg.get("section_end"):
            section = re.split(cfg["section_end"], section, maxsplit=1)[0]
        if cfg.get("title_before") or cfg.get("title_only"):
            above = [ln.strip() for ln in text[max(0, s - 400):s].splitlines() if ln.strip()]
            title = above[-1] if above else ""
            section = title if cfg.get("title_only") else f"{title}. {section}"
        section = section.strip()
        if section:
            out.append((dt, section))

    return out


class PageUnreadable(Exception):
    """The site answered, but not with its sightings page."""


def build_candidates_from_generic_html(
    cfg: Dict[str, Any],
    session: requests.Session,
    tz_name: str,
    source_key: str,
) -> List[Candidate]:
    """One pin per species: the most recent dated sighting the page reports.

    Every sighting from a page shares one approximate position, so older ones
    would only stack underneath. A page with no dates yields nothing: text
    without a date is an advert or a species guide, not a sighting.
    """
    url = cfg["url"]
    area = (cfg.get("area", "") or "").strip()
    max_items = int(cfg.get("max_items", 10))

    text = fetch_text(session, url)
    today = now_local(tz_name)

    nud = cfg.get("uncertain_offshore_nudge") or {}
    lat, lon = clamp_nudge(float(cfg.get("latitude", 0.0)), float(cfg.get("longitude", 0.0)),
                           float(nud.get("dlat", 0.0)), float(nud.get("dlon", 0.0)))
    fixed = ensure_ocean(lat, lon)
    if not fixed:
        return []

    sections = extract_dated_sections(text, tz_name, today, cfg)
    if not sections:
        raise PageUnreadable("no dated sightings on the page (blocked, or redesigned)")

    latest: Dict[str, Tuple[datetime, str]] = {}
    for dt, section in sections:
        if dt.date() > today.date() or is_dead_observation(section):
            continue
        for species in detect_species(drop_negated(section)):
            if species not in latest or dt > latest[species][0]:
                latest[species] = (dt, section)

    candidates = [
        Candidate(
            date=dt,
            species=species,
            name=f"{species} sighting ({area})" if area else f"{species} sighting",
            info=f"Reported by {cfg.get('credit') or source_key} on {to_date_str(dt)}. Approximate location.",
            area=area,
            source=url,
            latitude=float(fixed[0]),
            longitude=float(fixed[1]),
            behaviors=infer_behaviors(section),
            source_key=source_key,
        )
        for species, (dt, section) in latest.items()
    ]
    candidates.sort(key=lambda c: c.date, reverse=True)
    return candidates[:max_items]


# -------------------------
# RSS/Atom parser
# -------------------------

def parse_rss_feed(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    url = cfg["url"]
    area = (cfg.get("area", "") or "").strip()
    lat0 = float(cfg.get("latitude", 0.0))
    lon0 = float(cfg.get("longitude", 0.0))
    max_items = int(cfg.get("max_items", 10))

    force_species: Optional[List[str]] = None
    fs = cfg.get("force_species")
    if fs:
        force_species = [str(x) for x in (fs if isinstance(fs, list) else [fs])]

    r = session.get(url, timeout=45)
    r.raise_for_status()
    feed = feedparser.parse(r.content)
    if not feed.entries:
        raise PageUnreadable("no entries in the feed (blocked, or moved)")

    today = now_local(tz_name)
    candidates: List[Candidate] = []

    for entry in feed.entries[: max_items * 4]:
        title = (entry.get("title") or "").strip()
        summary = (entry.get("summary") or entry.get("description") or "").strip()
        link = (entry.get("link") or url).strip()

        if cfg.get("title_match") and not re.search(cfg["title_match"], title, re.IGNORECASE):
            continue

        blob = (title + "\n" + summary).strip()
        if cfg.get("use_content"):
            blob += "\n" + normalize_text(" ".join(c.get("value", "") for c in entry.get("content") or []))

        species_list = detect_species(drop_negated(blob), force=force_species)
        if not species_list:
            continue

        st = entry.get("published_parsed") or entry.get("updated_parsed")
        if st:
            dt = datetime.fromtimestamp(time.mktime(st), tz=tz.UTC).astimezone(tz.gettz(tz_name))
        else:
            dt = parse_date_from_url(link, tz_name) or parse_date_from_url(url, tz_name) or today

        latlon = try_extract_entry_latlon(entry)
        if latlon:
            lat, lon = latlon
        else:
            nud = cfg.get("uncertain_offshore_nudge") or {}
            lat, lon = clamp_nudge(lat0, lon0, float(nud.get("dlat", 0.0)), float(nud.get("dlon", 0.0)))

        fixed = ensure_ocean(lat, lon)
        if not fixed:
            continue
        lat2, lon2 = fixed

        species = species_list[0]
        name = f"{species} sighting ({area})" if area else f"{species} sighting"
        info = f"Reported by {cfg.get('credit') or source_key} on {to_date_str(dt)}. Approximate location."

        candidates.append(
            Candidate(
                date=dt,
                species=species,
                name=name,
                info=info,
                area=area,
                source=link or url,
                latitude=float(lat2),
                longitude=float(lon2),
                behaviors=infer_behaviors(blob),
                source_key=source_key,
            )
        )

        if len(candidates) >= max_items:
            break

    candidates.sort(key=lambda c: c.date, reverse=True)
    # Same rule as web pages: newest per species at any one spot.
    newest: Dict[Tuple[str, float, float], Candidate] = {}
    for c in candidates:
        newest.setdefault((c.species, c.latitude, c.longitude), c)
    return list(newest.values())[:max_items]


# -------------------------
# Specific parser: Orca Network
# -------------------------

def parse_orcanetwork_recent_sightings(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    url = cfg["url"]
    area_default = (cfg.get("area", "") or "").strip()
    lat_fallback = float(cfg.get("latitude", 0.0))
    lon_fallback = float(cfg.get("longitude", 0.0))
    max_items = int(cfg.get("max_items", 18))

    html = session.get(url, timeout=45).text
    text = normalize_text(html)

    month_re = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    heading_pat = re.compile(rf"^(?P<month>{month_re})\s+(?P<day>\d{{1,2}})\s*$", re.MULTILINE)

    matches = list(heading_pat.finditer(text))
    if not matches:
        return []

    today = now_local(tz_name)
    year = today.year

    loc_coords = {
        "admiralty inlet": (48.15, -122.80),
        "haro strait": (48.50, -123.20),
        "puget sound": (47.90, -122.55),
        "san juans": (48.55, -123.05),
        "possession sound": (47.95, -122.35),
        "hood canal": (47.70, -122.95),
        "saratoga passage": (48.10, -122.45),
    }

    def best_coords(block: str) -> Tuple[float, float, bool]:
        b = block.lower()
        for k, (la, lo) in loc_coords.items():
            if k in b:
                return la, lo, False
        return lat_fallback, lon_fallback, True

    out: List[Candidate] = []

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = text[start:end].strip()

        month_name = m.group("month")
        day = int(m.group("day"))

        dt = datetime.strptime(f"{year} {month_name} {day}", "%Y %B %d").replace(tzinfo=tz.gettz(tz_name))
        if dt.date() > today.date():
            dt = dt.replace(year=year - 1)

        species_hits: List[str] = []
        if re.search(r"KILLER\s+WHALES|SOUTHERN\s+RESIDENTS|ORCA\b", block, re.IGNORECASE):
            species_hits.append("Orca")
        if re.search(r"HUMPBACK", block, re.IGNORECASE):
            species_hits.append("Humpback")
        if re.search(r"SPERM\s+WHALE", block, re.IGNORECASE):
            species_hits.append("Sperm whale")
        if re.search(r"BLUE\s+WHALE", block, re.IGNORECASE):
            species_hits.append("Blue Whale")
        if re.search(r"GRAY\s+WHALE|GREY\s+WHALE", block, re.IGNORECASE):
            species_hits.append("Gray Whale")
        if re.search(r"FIN\s+WHALE|FINBACK", block, re.IGNORECASE):
            species_hits.append("Fin Whale")

        for species in species_hits[:2]:
            if species not in ALLOWED_SPECIES:
                continue

            lat, lon, uncertain = best_coords(block)
            if uncertain and "uncertain_offshore_nudge" in cfg:
                nud = cfg["uncertain_offshore_nudge"]
                lat, lon = clamp_nudge(lat, lon, float(nud.get("dlat", 0.0)), float(nud.get("dlon", 0.0)))

            fixed = ensure_ocean(lat, lon)
            if not fixed:
                continue
            lat2, lon2 = fixed

            area = area_default or "Salish Sea (offshore)"
            name = f"{species} sighting ({area})"
            info = f"Orca Network recent sightings indicates {species} on {to_date_str(dt)}."

            out.append(
                Candidate(
                    date=dt,
                    species=species,
                    name=name,
                    info=info,
                    area=area,
                    source=url,
                    latitude=float(lat2),
                    longitude=float(lon2),
                    behaviors=infer_behaviors(block),
                    source_key=source_key,
                )
            )

    out.sort(key=lambda c: c.date, reverse=True)
    return out[:max_items]


# -------------------------
# iNaturalist API parser
# -------------------------

INAT_BASE = "https://api.inaturalist.org/v1"
_inat_place_cache: Dict[str, Optional[int]] = {}

# iNaturalist asks for about 60 requests a minute (and under 10,000 a day) and answers
# 429 beyond that. See _inat_pool for how ~150 sources stay well inside it.
INAT_MIN_INTERVAL = 1.0
_inat_last_request = 0.0

def _inat_get(session: requests.Session, url: str, params: Dict[str, Any]) -> requests.Response:
    global _inat_last_request
    for attempt in range(3):
        wait = INAT_MIN_INTERVAL - (time.monotonic() - _inat_last_request)
        if wait > 0:
            time.sleep(wait)
        r = session.get(url, params=params, timeout=30)
        _inat_last_request = time.monotonic()
        if r.status_code != 429 or attempt == 2:
            break
        time.sleep(15 * (attempt + 1))
    r.raise_for_status()
    return r

# iNat taxon IDs, verified against api.inaturalist.org Dec 2026.
INAT_TAXON_IDS: Dict[str, int] = {
    "orcinus orca":           41521,
    "megaptera novaeangliae": 41566,
    "physeter macrocephalus": 74890,
    "balaenoptera musculus":  41553,
    "eschrichtius robustus":  41478,
    "balaenoptera physalus":  41562,
    "eubalaena australis":    41571,
    "eubalaena glacialis":    41570,
    "balaenoptera edeni":     1674593,  # the edeni/brydei complex
    "carcharodon carcharias": 50873,
}
_inat_pool_cache: Dict[Tuple[str, str], Optional[List[Dict[str, Any]]]] = {}

def _inat_pool(session: requests.Session, base_params: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Every recent observation of our species worldwide, downloaded once per run.

    The iNat sources differ only by species and area, so they are answered by
    filtering this list. One request per source was ~150 per run, which at a run every
    15 minutes is over 14,000 a day. This is about ten. Returns None if the download
    failed, and the caller then asks for its own source directly.
    """
    key = (base_params["d1"], base_params["d2"])
    if key in _inat_pool_cache:
        return _inat_pool_cache[key]
    pool: Optional[List[Dict[str, Any]]] = []
    try:
        for page in range(1, 51):          # iNat serves at most 10,000 results
            data = _inat_get(session, f"{INAT_BASE}/observations", {
                **base_params,
                "taxon_id": ",".join(str(i) for i in INAT_TAXON_IDS.values()),
                "per_page": 200,
                "page": page,
            }).json() or {}
            rows = data.get("results") or []
            pool.extend(rows)
            if len(rows) < 200 or len(pool) >= int(data.get("total_results") or 0):
                break
        print(f"[inat] shared pool: {len(pool)} observations in {page} request(s)")
    except Exception as e:
        print(f"[inat] shared pool failed, asking per source instead: {e}")
        pool = None
    _inat_pool_cache[key] = pool
    return pool

def _inat_pool_filter(pool: List[Dict[str, Any]], taxon_id: int, params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The observations a direct request with these params would have returned."""
    out: List[Dict[str, Any]] = []
    place = params.get("place_id")
    for obs in pool:
        taxon = obs.get("taxon") or {}
        if taxon.get("id") != taxon_id and taxon_id not in (taxon.get("ancestor_ids") or []):
            continue
        if "swlat" in params:
            ll = _inat_obs_latlon(obs)
            if not ll or not (params["swlat"] <= ll[0] <= params["nelat"]):
                continue
            w, e = params["swlng"], params["nelng"]
            if not ((w <= ll[1] <= e) if w <= e else (ll[1] >= w or ll[1] <= e)):
                continue
        elif place and place not in (obs.get("place_ids") or []):
            continue
        out.append(obs)
    return out[:int(params["per_page"])]

def _load_inat_places() -> Dict[str, int]:
    """Place name -> iNat place ID, saved so the lookups are not repeated every run."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "config", "inat_places.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

_inat_place_cache.update(_load_inat_places())

def _inat_place_id(session: requests.Session, place_query: str) -> Optional[int]:
    place_query = (place_query or "").strip()
    if not place_query:
        return None
    if place_query in _inat_place_cache:
        return _inat_place_cache[place_query]

    try:
        r = _inat_get(session, f"{INAT_BASE}/places/autocomplete", {"q": place_query})
        r.raise_for_status()
        data = r.json() or {}
        results = data.get("results") or []
        pid = results[0].get("id") if results else None
        pid = int(pid) if pid is not None else None
        _inat_place_cache[place_query] = pid
        time.sleep(0.15)
        return pid
    except Exception:
        _inat_place_cache[place_query] = None
        return None

def _inat_obs_datetime(obs: Dict[str, Any], tz_name: str, fallback: datetime) -> Tuple[datetime, bool]:
    """
    Returns (datetime, has_real_time).

    time_observed_at is checked FIRST — it carries the actual observation time,
    which the app uses for honest "Xm ago" labels. observed_on is date-only, so
    those datetimes are pinned to noon and flagged has_real_time=False.
    created_at is the upload time, not the sighting time — also False.
    """
    tzinfo = tz.gettz(tz_name)

    time_observed_at = (obs.get("time_observed_at") or "").strip()
    if time_observed_at:
        try:
            dt = datetime.fromisoformat(time_observed_at.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=tzinfo)
            return dt.astimezone(tzinfo), True
        except Exception:
            pass

    observed_on = (obs.get("observed_on") or "").strip()
    if observed_on:
        try:
            y, m, d = observed_on.split("-")
            return datetime(int(y), int(m), int(d), 12, 0, 0, tzinfo=tzinfo), False
        except Exception:
            pass

    created_at = (obs.get("created_at") or "").strip()
    if created_at:
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=tzinfo)
            return dt.astimezone(tzinfo), False
        except Exception:
            pass

    return fallback, False

def _inat_obs_latlon(obs: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    gj = obs.get("geojson") or {}
    coords = gj.get("coordinates")
    if isinstance(coords, (list, tuple)) and len(coords) == 2:
        lon = safe_float(coords[0])
        lat = safe_float(coords[1])
        if lat is not None and lon is not None:
            return lat, lon

    loc = (obs.get("location") or "").strip()
    if loc and "," in loc:
        try:
            a, b = [x.strip() for x in loc.split(",", 1)]
            lat = safe_float(a)
            lon = safe_float(b)
            if lat is not None and lon is not None:
                return lat, lon
        except Exception:
            pass

    return None

def parse_inaturalist_api(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    taxon_name = (cfg.get("taxon_name") or "").strip()
    taxon_id   = cfg.get("taxon_id")

    if not taxon_name and taxon_id is None:
        return []

    place_query = (cfg.get("place_query") or "").strip()
    cfg_place_id = cfg.get("place_id")
    place_id = (
        int(cfg_place_id) if cfg_place_id is not None
        else (_inat_place_id(session, place_query) if place_query else None)
    )

    max_items = int(cfg.get("max_items", 3))
    area_default = (cfg.get("area", "") or "").strip()
    lat0 = float(cfg.get("latitude", 0.0))
    lon0 = float(cfg.get("longitude", 0.0))

    force_species: Optional[List[str]] = None
    fs = cfg.get("force_species")
    if fs:
        force_species = [str(x) for x in (fs if isinstance(fs, list) else [fs])]

    if force_species and not any(sp in ALLOWED_SPECIES for sp in force_species):
        return []                          # a species we don't publish

    allowed_licenses = normalize_allowed_license_set(cfg.get("allowed_photo_licenses"))
    if allowed_licenses is None:
        allowed_licenses = GLOBAL_ALLOWED_INAT_PHOTO_LICENSES

    today = now_local(tz_name)
    d2 = today.date().isoformat()
    d1 = (today - timedelta(days=int(GLOBAL_MAX_DAYS))).date().isoformat()

    params: Dict[str, Any] = {
        "d1": d1,
        "d2": d2,
        "order": "desc",
        "order_by": "observed_on",
        "geo": "true",
        "quality_grade": "research,needs_id,casual",
        "captive": "false",
        "per_page": 100,
    }

    base_params = dict(params)

    if taxon_id is not None:
        params["taxon_id"] = int(taxon_id)
    elif taxon_name:
        params["taxon_name"] = taxon_name

    # Bounding box takes priority over place_id — catches unassigned-place ocean observations
    if cfg.get("swlat") is not None:
        params["swlat"] = float(cfg["swlat"])
        params["swlng"] = float(cfg["swlng"])
        params["nelat"] = float(cfg["nelat"])
        params["nelng"] = float(cfg["nelng"])
    elif place_id:
        params["place_id"] = place_id

    known_id = INAT_TAXON_IDS.get(taxon_name.lower()) if taxon_id is None else None
    pool = _inat_pool(session, base_params) if known_id else None
    if pool is not None:
        results = _inat_pool_filter(pool, known_id, params)
    else:
        r = _inat_get(session, f"{INAT_BASE}/observations", params)
        results = (r.json() or {}).get("results") or []

    out: List[Candidate] = []
    for obs in results:
        if len(out) >= max_items:
            break

        dt, has_real_time = _inat_obs_datetime(obs, tz_name, today)

        latlon = _inat_obs_latlon(obs)
        if latlon:
            lat, lon = latlon
        else:
            nud = cfg.get("uncertain_offshore_nudge") or {}
            lat, lon = clamp_nudge(lat0, lon0, float(nud.get("dlat", 0.0)), float(nud.get("dlon", 0.0)))

        fixed = ensure_ocean(lat, lon)
        if not fixed:
            continue
        lat2, lon2 = fixed

        uri = (obs.get("uri") or "").strip()
        obs_id = obs.get("id")
        source_url = uri or (f"https://www.inaturalist.org/observations/{obs_id}" if obs_id else "https://www.inaturalist.org")

        place_guess = (obs.get("place_guess") or "").strip()
        area = place_guess or area_default or (place_query if place_query else "iNaturalist")

        user = (obs.get("user") or {}).get("login") or "iNaturalist user"
        description = (obs.get("description") or "").strip()

        common_name = ((obs.get("taxon") or {}).get("preferred_common_name") or "").strip()
        sci = ((obs.get("taxon") or {}).get("name") or "").strip()
        blob = f"{common_name}\n{sci}\n{description}".strip()

        if is_dead_observation(blob, obs.get("quality_metrics")):
            continue

        species_list = detect_species(blob, force=force_species)
        if not species_list:
            continue

        photo_url, photo_license, photo_attribution = extract_inat_photo_data(
            obs=obs,
            allowed_licenses=allowed_licenses,
        )

        # --- Individual whale ID extraction ---
        ind_id: Optional[str] = None
        ind_name: Optional[str] = None
        # 1. Check OFVs for catalog number fields
        for ofv in obs.get("ofvs", []):
            field_name = (ofv.get("field", {}).get("name") or "").lower().strip()
            value = (ofv.get("value") or "").strip()
            if field_name in OFV_ID_FIELDS and value:
                ind_id = re.sub(r"[\s\-]+", "_", value.lower())
                break
        # 2. Scan description + tags for known patterns
        if not ind_id:
            search_text = " ".join([
                description,
                " ".join(
                    (t.get("name", "") if isinstance(t, dict) else str(t))
                    for t in (obs.get("tags") or [])
                ),
            ])
            for pattern, normaliser in CATALOG_PATTERNS:
                m = pattern.search(search_text)
                if m:
                    ind_id = normaliser(m)
                    break
        if ind_id:
            ind_name = KNOWN_INDIVIDUALS.get(ind_id) or ind_id.upper().replace("_", " ")
        # --- end individual extraction ---

        species = species_list[0]
        name = f"{species} sighting ({area})"
        info = f"iNaturalist observation by {user}."
        if species == NORTH_ATLANTIC_RIGHT:
            info += (" Approximate location. Critically endangered: US law requires"
                     " staying at least 500 yards away.")

        out.append(
            Candidate(
                date=dt,
                species=species,
                name=name,
                info=info,
                area=area,
                source=source_url,
                latitude=float(lat2),
                longitude=float(lon2),
                behaviors=infer_behaviors(blob),
                source_key=source_key,
                photo_url=photo_url,
                photo_license=photo_license,
                photo_attribution=photo_attribution,
                individual_id=ind_id,
                individual_name=ind_name,
                observed_at=dt if has_real_time else None,
            )
        )

    out.sort(key=lambda c: c.date, reverse=True)
    return out[:max_items]



# -------------------------
# OBIS API parser
# -------------------------

def parse_obis_api(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    """Pull recent cetacean/shark sightings from the OBIS REST API (api.obis.org/v3).
    No API key required. Uses WoRMS AphiaIDs for precise species matching.
    sources.yml keys: aphia_id (int), force_species, area, latitude, longitude, max_items.
    """
    max_items = int(cfg.get("max_items", 5))
    area_default = (cfg.get("area", "") or "").strip()
    lat0 = float(cfg.get("latitude", 0.0))
    lon0 = float(cfg.get("longitude", 0.0))

    force_species: Optional[List[str]] = None
    fs = cfg.get("force_species")
    if fs:
        force_species = [str(x) for x in (fs if isinstance(fs, list) else [fs])]

    today = now_local(tz_name)
    d1 = (today - timedelta(days=int(GLOBAL_MAX_DAYS))).date().isoformat()
    d2 = today.date().isoformat()

    aphia_id = cfg.get("aphia_id")
    taxon_name = (cfg.get("taxon_name") or "").strip()

    params: Dict[str, Any] = {
        "startdate": d1,
        "enddate": d2,
        "size": min(max_items * 6, 100),
        "offset": 0,
    }
    if force_species and force_species[0] in OBIS_APHIA_IDS:
        params["taxonid"] = OBIS_APHIA_IDS[force_species[0]]
    elif aphia_id:
        params["taxonid"] = int(aphia_id)
    elif taxon_name:
        params["scientificname"] = taxon_name
    else:
        params["taxonid"] = 2688  # Cetacea infraorder fallback

    try:
        r = session.get(f"{OBIS_BASE}/occurrence", params=params, timeout=30)
        r.raise_for_status()
        data = r.json() or {}
    except Exception as e:
        print(f"[obis_api:{source_key}] fetch error: {e}")
        return []

    results = data.get("results") or []
    time.sleep(0.2)

    out: List[Candidate] = []
    for obs in results:
        if len(out) >= max_items:
            break

        event_date = (obs.get("eventDate") or "").strip()
        if not event_date:
            continue
        try:
            date_part = event_date[:10]
            y, mo, d = date_part.split("-")
            dt = datetime(int(y), int(mo), int(d), 12, 0, 0, tzinfo=tz.gettz(tz_name))
        except Exception:
            continue

        if not within_window(dt, today, GLOBAL_MAX_DAYS):
            continue

        lat = safe_float(obs.get("decimalLatitude"))
        lon = safe_float(obs.get("decimalLongitude"))
        if lat is None or lon is None:
            nud = cfg.get("uncertain_offshore_nudge") or {}
            lat, lon = clamp_nudge(lat0, lon0, float(nud.get("dlat", 0.0)), float(nud.get("dlon", 0.0)))

        fixed = ensure_ocean(lat, lon)
        if not fixed:
            continue
        lat2, lon2 = fixed

        sci_name = (obs.get("scientificName") or "").strip()
        common_name = (obs.get("vernacularName") or "").strip()
        occurrence_remarks = (obs.get("occurrenceRemarks") or "").strip()
        blob = f"{sci_name} {common_name} {occurrence_remarks}"

        if is_dead_observation(blob):
            continue

        species = species_from_scientific(sci_name, obs.get("species"))
        if not species:
            continue

        locality = (obs.get("locality") or obs.get("waterBody") or area_default or "").strip()
        area = locality or area_default

        dataset_name = (obs.get("datasetName") or "OBIS").strip()
        occurrence_id = (obs.get("occurrenceID") or obs.get("id") or "").strip()
        # OBIS re-publishes other datasets (iNaturalist especially), and for those
        # records `occurrenceID` is ALREADY a full URL. Prefixing it produced links
        # like "https://obis.org/occurrence/https://www.inaturalist.org/..." which
        # 404 — it was 52% of the live feed. Use the URL as-is when we get one.
        if not occurrence_id:
            source_url = "https://obis.org"
        elif occurrence_id.startswith(("http://", "https://")):
            source_url = occurrence_id
        else:
            source_url = f"https://obis.org/occurrence/{occurrence_id}"

        institution = (obs.get("institutionCode") or obs.get("ownerInstitutionCode") or "").strip()
        count_str = obs.get("individualCount")
        count_note = f" ({count_str} individuals)" if count_str else ""

        name = f"{species} sighting ({area})" if area else f"{species} sighting"
        info = f"OBIS record from {dataset_name}{count_note}. Observed {date_part}."
        if institution:
            info += f" Source: {institution}."

        out.append(
            Candidate(
                date=dt,
                species=species,
                name=name,
                info=info,
                area=area,
                source=source_url,
                latitude=float(lat2),
                longitude=float(lon2),
                behaviors=infer_behaviors(blob),
                source_key=source_key,
            )
        )

    out.sort(key=lambda c: c.date, reverse=True)
    return out[:max_items]


# -------------------------
# Parsers mapping
# -------------------------

def parse_generic_html(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    return build_candidates_from_generic_html(cfg, session, tz_name, source_key)



# -------------------------
# Acartia Data Cooperative parser
# -------------------------

ACARTIA_BASE = "https://acartia.io/api/v1"

# Only exact matches. Anything not listed (minke, porpoise, dolphin, beluga...) is
# skipped; it must never be relabelled as a species it is not.
ACARTIA_SPECIES_MAP = {
    "killer whale":                     "Orca",
    "orca":                             "Orca",
    "southern resident killer whale":   "Orca",
    "southern resident orca":           "Orca",
    "bigg's killer whale":              "Orca",
    "transient killer whale":           "Orca",
    "humpback whale":                   "Humpback",
    "humpback":                         "Humpback",
    "gray whale":                       "Gray Whale",
    "grey whale":                       "Gray Whale",
    "fin whale":                        "Fin Whale",
    "blue whale":                       "Blue Whale",
    "sperm whale":                      "Sperm whale",
}


def _infer_acartia_region(lat: float, lon: float) -> str:
    if 47.0 <= lat <= 50.5 and -125.5 <= lon <= -121.5:
        return "Salish Sea (offshore), BC/WA"
    if lat >= 54.0 and -170.0 <= lon <= -130.0:
        return "Alaska (offshore)"
    if 32.0 <= lat <= 42.0 and -125.0 <= lon <= -116.0:
        return "California (offshore)"
    if 42.0 <= lat <= 49.0 and -127.0 <= lon <= -123.5:
        return "Pacific NW (offshore)"
    if 18.0 <= lat <= 23.0 and -162.0 <= lon <= -154.0:
        return "Hawaii (offshore)"
    return f"Ocean ({lat:.1f}, {lon:.1f})"


# A travelling pod is reported every few minutes by people along the shore. On
# Dec 30 2026 J and K pods alone produced 15 pins down Admiralty Inlet.
GROUP_MAX_GAP_HOURS = 4.0   # longer without a report: treat as a new sighting
GROUP_SPEED_KMH = 12.0      # sustained orca travel
GROUP_SPREAD_KM = 3.0       # pods spread out, and positions are estimates
RESIDENT_SPREAD_KM = 8.0    # resident pods: "leaders here, trailers passing Bush Point"


def _orca_kind(raw_type: str, comment: str) -> str:
    """'resident', 'biggs' or '' (not stated). The first two never travel together."""
    if "southern resident" in raw_type or re.search(r"\bSRKWs?\b|\b[JKL]s?[ -]?pods?\b", comment, re.IGNORECASE):
        return "resident"
    if "bigg" in raw_type or "transient" in raw_type or re.search(r"\bbigg.?s\b|\btransients?\b|\bT\d{2,3}", comment, re.IGNORECASE):
        return "biggs"
    return ""


def latest_per_group(reports: List[Tuple["Candidate", str]]) -> List["Candidate"]:
    """Follow each group from report to report and keep only where it was last seen."""
    groups: List[Dict[str, Any]] = []
    for c, kind in sorted(reports, key=lambda r: r[0].date):
        best = None
        for g in groups:
            last = g["last"]
            if last.species != c.species or (kind and g["kind"] and kind != g["kind"]):
                continue
            hours = (c.date - last.date).total_seconds() / 3600.0
            if hours > GROUP_MAX_GAP_HOURS:
                continue
            km = haversine_km(last.latitude, last.longitude, c.latitude, c.longitude)
            spread = RESIDENT_SPREAD_KM if kind == g["kind"] == "resident" else GROUP_SPREAD_KM
            if km <= spread + GROUP_SPEED_KMH * hours and (best is None or km < best[0]):
                best = (km, g)
        if best:
            g = best[1]
            g["last"], g["count"], g["kind"] = c, g["count"] + 1, g["kind"] or kind
        else:
            groups.append({"last": c, "count": 1, "kind": kind})
    for g in groups:
        if g["count"] > 1:
            g["last"].info += f" Latest of {g['count']} reports of this group."
    return [g["last"] for g in groups]


def parse_acartia_api(cfg: Dict[str, Any], session: requests.Session, tz_name: str, source_key: str) -> List[Candidate]:
    """Pull trusted whale sightings from the Acartia data cooperative."""
    import os as _os
    token = _os.environ.get("ACARTIA_TOKEN", "").strip()
    max_items = int(cfg.get("max_items", 10))
    trusted_only = bool(cfg.get("trusted_only", True))
    filter_source = (cfg.get("data_source_name") or "").strip().lower()
    today = now_local(tz_name)
    candidates: List[Candidate] = []
    kinds: List[str] = []
    # Always read the public feed, and add /trusted on top when a token works.
    # Falling back only on an HTTP error was not enough: with a token set, production
    # published zero Acartia sightings while /current was serving 165 live ones.
    records: List[Dict[str, Any]] = []
    seen_ids: set = set()
    feeds = [("current", {})]
    if token:
        feeds.append(("trusted", {"Authorization": f"Bearer {token}"}))
    for feed, headers in feeds:
        try:
            resp = session.get(f"{ACARTIA_BASE}/sightings/{feed}", headers=headers, timeout=30)
            resp.raise_for_status()
            rows = resp.json()
            rows = [x for x in rows if isinstance(x, dict)] if isinstance(rows, list) else []
        except Exception as e:
            print(f"[acartia_api:{source_key}] /sightings/{feed} error: {e}")
            continue
        print(f"[acartia_api:{source_key}] /sightings/{feed}: {len(rows)} records")
        for x in rows:
            rid = x.get("entry_id") or (x.get("created"), x.get("latitude"), x.get("longitude"))
            if rid not in seen_ids:
                seen_ids.add(rid)
                records.append(x)
        time.sleep(0.2)
    for rec in records:
        # Absence of the flag must NEVER mean "untrusted". Neither Acartia endpoint
        # reliably sets a "trusted" field, so defaulting a missing value to "0" and
        # filtering on it discarded 100% of records — first on the public feed, then
        # again on /trusted once a token was present. Only skip a record when the
        # field EXISTS and is explicitly negative.
        if trusted_only and "trusted" in rec:
            if str(rec.get("trusted")).lower() in ("0", "false", "no"):
                continue
        if filter_source:
            if (rec.get("data_source_name") or "").lower() != filter_source:
                continue
        # Acartia returns the species in "type" (e.g. "Orca"); "species" is not a
        # field on the public feed, so reading only "species" yielded "" every time.
        raw_species = (rec.get("species") or rec.get("type") or "").lower().strip()
        species = ACARTIA_SPECIES_MAP.get(raw_species)
        if not species:
            continue
        created_raw = (rec.get("created") or "").strip()
        try:
            dt = datetime.strptime(created_raw, "%Y-%m-%d %H:%M:%S")
            dt = dt.replace(tzinfo=tz.UTC).astimezone(tz.gettz(tz_name))
        except ValueError:
            try:
                dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00")).astimezone(tz.gettz(tz_name))
            except Exception:
                continue
        if not within_window(dt, today, GLOBAL_MAX_DAYS):
            continue
        lat = safe_float(rec.get("latitude") or rec.get("lat"))
        lon = safe_float(rec.get("longitude") or rec.get("lng") or rec.get("lon"))
        if lat is None or lon is None:
            continue
        if cfg.get("swlat") is not None and not (
                cfg["swlat"] <= lat < cfg["nelat"] and cfg["swlng"] <= lon <= cfg["nelng"]):
            continue
        # The land mask is too coarse for south Puget Sound and calls the whole inlet
        # land, which dropped a third of Acartia's reports. These are observed animal
        # positions, so keep them as reported there.
        fixed = ensure_ocean(lat, lon)
        if not fixed and 47.0 <= lat <= 48.0 and -123.2 <= lon <= -122.2:
            fixed = (lat, lon)
        if not fixed:
            continue
        lat2, lon2 = fixed
        no_sighted = rec.get("no_sighted")
        area_raw = (rec.get("area") or rec.get("location_name") or "").strip()
        if not area_raw:
            area_raw = _infer_acartia_region(lat2, lon2)
        count_note = f" ({no_sighted} sighted)" if no_sighted else ""
        info = f"Acartia cooperative sighting{count_note}. Source: {rec.get('data_source_name', 'acartia.io')}."
        name = f"{species} sighting ({area_raw})"
        kinds.append(_orca_kind(raw_species, str(rec.get("data_source_comments") or "")) if species == "Orca" else "")
        candidates.append(Candidate(
            date=dt,
            observed_at=dt,
            species=species,
            name=name,
            info=info,
            area=area_raw,
            # Unique per report: select_candidates dedupes on (date, species, area,
            # source), so a shared URL collapsed each day to a single pin.
            source=(f"https://acartia.io/#{rec['entry_id']}" if rec.get("entry_id")
                    else "https://acartia.io"),
            latitude=float(lat2),
            longitude=float(lon2),
            behaviors=["reported"],
            source_key=source_key,
        ))
    candidates = latest_per_group(list(zip(candidates, kinds)))
    candidates.sort(key=lambda c: c.date, reverse=True)
    return candidates[:max_items]

# -------------------------
# GBIF API parser
# Free, no auth required. Different submitter base from OBIS — adds independent coverage.
# https://api.gbif.org/v1/occurrence/search
# -------------------------

GBIF_BASE = "https://api.gbif.org/v1"

# GBIF taxon keys for whales (stable numeric IDs from Catalogue of Life)
# Each verified against api.gbif.org/v1/species/match Dec 2026. All six old keys were
# wrong: "Orca" was the fin whale's key and "Humpback" the minke's.
GBIF_TAXON_KEYS: Dict[str, int] = {
    "Humpback":             5220086,  # Megaptera novaeangliae
    "Orca":                 2440483,  # Orcinus orca
    "Blue Whale":           2440735,  # Balaenoptera musculus
    "Fin Whale":            2440718,  # Balaenoptera physalus
    "Gray Whale":           2440704,  # Eschrichtius robustus
    "Sperm whale":          8123917,  # Physeter macrocephalus
    "Southern Right Whale": 2440332,  # Eubalaena australis
    "Bryde's Whale":        2440714,  # Balaenoptera edeni
    NORTH_ATLANTIC_RIGHT:   2440339,  # Eubalaena glacialis
}


def parse_gbif_api(cfg: Dict[str, Any], session: requests.Session,
                   tz_name: str, source_key: str) -> List[Candidate]:
    """Pull recent cetacean occurrences from the GBIF REST API."""
    force_species: Optional[List[str]] = None
    fs = cfg.get("force_species")
    if fs:
        force_species = [str(x) for x in (fs if isinstance(fs, list) else [fs])]

    max_items = int(cfg.get("max_items", 5))
    area_default = (cfg.get("area", "") or "").strip()
    lat0 = float(cfg.get("latitude", 0.0))
    lon0 = float(cfg.get("longitude", 0.0))

    today = now_local(tz_name)
    d2 = today.date().isoformat()
    d1 = (today - timedelta(days=int(GLOBAL_MAX_DAYS))).date().isoformat()

    params: Dict[str, Any] = {
        "basisOfRecord": "HUMAN_OBSERVATION",
        "occurrenceStatus": "PRESENT",
        "hasCoordinate": "true",
        "hasGeospatialIssue": "false",
        "eventDate": f"{d1},{d2}",
        "limit": 100,
        "offset": 0,
    }

    if cfg.get("swlat") is not None:
        params["decimalLatitude"]  = f"{cfg['swlat']},{cfg['nelat']}"
        params["decimalLongitude"] = f"{cfg['swlng']},{cfg['nelng']}"
    elif cfg.get("country"):
        params["country"] = cfg["country"]

    if force_species:
        sp = force_species[0]
        if sp in GBIF_TAXON_KEYS:
            params["taxonKey"] = GBIF_TAXON_KEYS[sp]
    else:
        params["taxonKey"] = list(GBIF_TAXON_KEYS.values())

    try:
        r = session.get(f"{GBIF_BASE}/occurrence/search", params=params, timeout=30)
        r.raise_for_status()
        data = r.json() or {}
    except Exception as e:
        print(f"[gbif_api:{source_key}] fetch error: {e}")
        return []

    results = data.get("results") or []
    time.sleep(0.2)

    out: List[Candidate] = []
    for obs in results:
        if len(out) >= max_items:
            break

        event_date = (obs.get("eventDate") or "").strip()[:10]
        if not event_date:
            continue
        try:
            y, mo, d = event_date.split("-")
            dt = datetime(int(y), int(mo), int(d), 12, 0, 0, tzinfo=tz.gettz(tz_name))
        except Exception:
            continue

        if not within_window(dt, today, GLOBAL_MAX_DAYS):
            continue

        lat = safe_float(obs.get("decimalLatitude"))
        lon = safe_float(obs.get("decimalLongitude"))
        if lat is None or lon is None:
            nud = cfg.get("uncertain_offshore_nudge") or {}
            lat, lon = clamp_nudge(lat0, lon0,
                                   float(nud.get("dlat", 0.0)),
                                   float(nud.get("dlon", 0.0)))

        fixed = ensure_ocean(lat, lon)
        if not fixed:
            continue
        lat2, lon2 = fixed

        sci_name  = (obs.get("scientificName") or "").strip()
        vernacular = (obs.get("vernacularName") or
                      obs.get("species") or "").strip()
        remarks   = (obs.get("occurrenceRemarks") or "").strip()
        blob = f"{sci_name} {vernacular} {remarks}"

        if is_dead_observation(blob):
            continue

        species = species_from_scientific(sci_name, obs.get("species"))
        if not species:
            continue

        locality = (obs.get("locality") or obs.get("stateProvince") or
                    area_default or "").strip()
        area = locality or area_default

        dataset  = (obs.get("datasetName") or "GBIF").strip()
        occ_key  = obs.get("key") or obs.get("gbifID") or ""
        src_url  = (f"https://www.gbif.org/occurrence/{occ_key}"
                    if occ_key else "https://www.gbif.org")

        out.append(Candidate(
            date=dt,
            species=species,
            name=f"{species} sighting ({area})" if area else f"{species} sighting",
            info=f"GBIF record from {dataset}. Observed {event_date}.",
            area=area,
            source=src_url,
            latitude=float(lat2),
            longitude=float(lon2),
            behaviors=infer_behaviors(blob),
            source_key=source_key,
        ))

    out.sort(key=lambda c: c.date, reverse=True)
    return out[:max_items]


# -------------------------
# ALA (Atlas of Living Australia) API parser
# Australia's national biodiversity aggregator — pulls from state wildlife agencies,
# citizen reporters, CSIRO, universities. Much fresher AU data than GBIF.
# https://api.ala.org.au / https://biocache-ws.ala.org.au
# -------------------------

ALA_BASE = "https://biocache-ws.ala.org.au/ws"

ALA_SPECIES_GUIDS: Dict[str, str] = {
    "Humpback":    "urn:lsid:biodiversity.org.au:afd.taxon:7fc6bd8e-5c9c-4f43-b3c7-a2a8e36c8f8f",
    "Orca":        "urn:lsid:biodiversity.org.au:afd.taxon:d0a0651d-39b5-4985-8e02-a60c7b568804",
    "Sperm whale": "urn:lsid:biodiversity.org.au:afd.taxon:6a13bed7-7e4c-4e28-9aba-ab1e5c86aa74",
    "Blue Whale":  "urn:lsid:biodiversity.org.au:afd.taxon:77cf20de-c5d5-4e28-8174-a8e0ac74c30e",
    "Fin Whale":   "urn:lsid:biodiversity.org.au:afd.taxon:44a6cd1e-c3da-4540-a791-fe0b98d1f5e6",
}

# Scientific names used as fallback text search when GUID doesn't match
ALA_SCI_NAMES: Dict[str, str] = {
    "Humpback":    "Megaptera novaeangliae",
    "Orca":        "Orcinus orca",
    "Sperm whale": "Physeter macrocephalus",
    "Blue Whale":  "Balaenoptera musculus",
    "Fin Whale":   "Balaenoptera physalus",
    # Added Aug 2026. Verified against the ALA biocache: Eubalaena australis had
    # 11 human observations in the previous 30 days (newest in South Australia).
    # Balaenoptera edeni is included for completeness but currently returns ZERO
    # records from ALA, iNaturalist and GBIF alike — Bryde's whale sightings are
    # simply not reaching open databases, so the Hauraki Gulf gap needs an
    # operator or research feed, not another aggregator query.
    "Southern Right Whale": "Eubalaena australis",
    "Bryde's Whale":        "Balaenoptera edeni",
}


def parse_ala_api(cfg: Dict[str, Any], session: requests.Session,
                  tz_name: str, source_key: str) -> List[Candidate]:
    """Pull recent cetacean sightings from the Atlas of Living Australia API."""
    force_species: Optional[List[str]] = None
    fs = cfg.get("force_species")
    if fs:
        force_species = [str(x) for x in (fs if isinstance(fs, list) else [fs])]

    max_items  = int(cfg.get("max_items", 5))
    area_default = (cfg.get("area", "") or "").strip()
    lat0 = float(cfg.get("latitude", 0.0))
    lon0 = float(cfg.get("longitude", 0.0))

    today = now_local(tz_name)
    d1 = (today - timedelta(days=int(GLOBAL_MAX_DAYS))).strftime("%Y-%m-%d")

    # Build species filter
    sp_name = None
    if force_species:
        sp_name = ALA_SCI_NAMES.get(force_species[0])

    fq_parts = [
        "basis_of_record:HumanObservation",
        "geospatial_kosher:true",
        f"occurrence_date:[{d1}T00:00:00Z TO *]",
    ]

    # Bounding box filter
    swlat = cfg.get("swlat")
    if swlat is not None:
        fq_parts.append(
            f"latitude:[{cfg['swlat']} TO {cfg['nelat']}]"
        )
        fq_parts.append(
            f"longitude:[{cfg['swlng']} TO {cfg['nelng']}]"
        )

    q = sp_name if sp_name else "Cetacea"
    params: Dict[str, Any] = {
        "q":     q,
        "fq":    fq_parts,
        "fl":    "id,scientificName,vernacularName,decimalLatitude,decimalLongitude,"
                 "eventDate,dataResourceName,locality,stateProvince,occurrenceRemarks",
        "rows":  100,
        "sort":  "eventDate",
        "dir":   "desc",
    }

    try:
        r = session.get(f"{ALA_BASE}/occurrences/search", params=params, timeout=30)
        r.raise_for_status()
        data = r.json() or {}
    except Exception as e:
        print(f"[ala_api:{source_key}] fetch error: {e}")
        return []

    occurrences = (data.get("occurrences") or [])
    time.sleep(0.2)

    out: List[Candidate] = []
    for obs in occurrences:
        if len(out) >= max_items:
            break

        event_date = (obs.get("eventDate") or "")[:10]
        if not event_date or len(event_date) < 10:
            continue
        try:
            y, mo, d = event_date.split("-")
            dt = datetime(int(y), int(mo), int(d), 12, 0, 0, tzinfo=tz.gettz(tz_name))
        except Exception:
            continue

        if not within_window(dt, today, GLOBAL_MAX_DAYS):
            continue

        lat = safe_float(obs.get("decimalLatitude"))
        lon = safe_float(obs.get("decimalLongitude"))
        if lat is None or lon is None:
            nud = cfg.get("uncertain_offshore_nudge") or {}
            lat, lon = clamp_nudge(lat0, lon0,
                                   float(nud.get("dlat", 0.0)),
                                   float(nud.get("dlon", 0.0)))

        fixed = ensure_ocean(lat, lon)
        if fixed is None:
            continue
        lat2, lon2 = fixed

        sci    = (obs.get("scientificName") or "").strip()
        vern   = (obs.get("vernacularName") or "").strip()
        rem    = (obs.get("occurrenceRemarks") or "").strip()
        blob   = f"{sci} {vern} {rem}"

        if is_dead_observation(blob):
            continue

        species = species_from_scientific(sci)
        if not species:
            continue

        locality = (obs.get("locality") or obs.get("stateProvince") or area_default).strip()
        area = locality or area_default

        resource = (obs.get("dataResourceName") or "ALA").strip()
        obs_id   = obs.get("id") or obs.get("uuid") or ""
        src_url  = (f"https://ala.org.au/occurrences/{obs_id}"
                    if obs_id else "https://ala.org.au")

        out.append(Candidate(
            date=dt,
            species=species,
            name=f"{species} sighting ({area})" if area else f"{species} sighting",
            info=f"ALA record from {resource}. Observed {event_date}.",
            area=area,
            source=src_url,
            latitude=float(lat2),
            longitude=float(lon2),
            behaviors=infer_behaviors(blob),
            source_key=source_key,
        ))

    out.sort(key=lambda c: c.date, reverse=True)
    return out[:max_items]


PARSERS = {
    "orcanetwork_recent_sightings": parse_orcanetwork_recent_sightings,

    "generic_dated_page": parse_generic_html,
    "generic_article": parse_generic_html,
    "article_basic": parse_generic_html,

    "eaglewing_daily_sighting_report": parse_generic_html,
    "victoriawhalewatching_captains_log": parse_generic_html,
    "montereybay_sightings": parse_generic_html,
    "dolphinsafari_sightings_log": parse_generic_html,
    "hawaiianadventures_weekly_whale_report": parse_generic_html,
    "whalewatchingakureyri_blog": parse_generic_html,
    "elding_whale_diary": parse_generic_html,
    "seatrips_whale_diary": parse_generic_html,
    "whalewatchwesternaustralia_daily": parse_generic_html,
    "pirsa_shark_sightings": parse_generic_html,

    "rss_feed": parse_rss_feed,
    "inaturalist_api": parse_inaturalist_api,
    "obis_api": parse_obis_api,
    "gbif_api": parse_gbif_api,
    "ala_api": parse_ala_api,
    "acartia_api": parse_acartia_api,
}


# -------------------------
# Selection to hit target_total / ratios / recency
# -------------------------

def compute_species_targets(cfg: Dict[str, Any], total: int) -> Dict[str, int]:
    ratios = cfg.get("species_targets") or {}
    wanted: Dict[str, int] = {}
    for sp, frac in ratios.items():
        try:
            sp = str(sp)
            frac = float(frac)
        except Exception:
            continue
        if sp not in ALLOWED_SPECIES:
            continue
        wanted[sp] = int(round(total * frac))

    for sp in ALLOWED_SPECIES:
        wanted.setdefault(sp, 0)

    s = sum(wanted.values())
    if s == 0:
        return wanted

    if s != total:
        order = ["Orca", "Humpback", "Gray Whale", "Sperm whale", "Blue Whale", "Fin Whale"]
        diff = total - s
        i = 0
        while diff != 0 and i < 1000:
            sp = order[i % len(order)]
            wanted[sp] = max(0, wanted.get(sp, 0) + (1 if diff > 0 else -1))
            diff = total - sum(wanted.values())
            i += 1

    return wanted

# World regions for geographic balancing.
# Each tuple: (name, swlat, swlng, nelat, nelng, target_pins)
# Regions are checked in order — put underrepresented regions first so they
# get priority when the candidate pool is thin.
_GEO_REGIONS = [
    # Underrepresented regions get first pick
    ("Indian Ocean",          -55.0,  40.0,  30.0, 100.0,  40),
    ("East/West Africa",      -40.0, -20.0,  30.0,  55.0,  25),
    ("East Asia & W Pacific", -15.0, 100.0,  65.0, 180.0,  35),
    ("Caribbean & C America",   5.0, -100.0, 28.0, -55.0,  20),
    ("South America",         -60.0,  -90.0, 10.0, -30.0,  40),
    # Well-represented but still need global balance
    ("NE Atlantic & Europe",   20.0,  -55.0, 80.0,  30.0,  55),
    ("Australia & NZ",        -55.0, 105.0, -8.0,  180.0,  50),
    # North America gets whatever is left after other regions are served
    ("N Atlantic (NA/Canada)", 20.0, -100.0, 72.0, -50.0,  60),
    ("N Pacific (NA)",         20.0, -180.0, 72.0, -100.0, 80),
]

def _geo_region(lat: float, lon: float) -> str:
    for name, swlat, swlng, nelat, nelng, _ in _GEO_REGIONS:
        if swlat <= lat <= nelat and swlng <= lon <= nelng:
            return name
    return "Other"


def select_candidates(cfg: Dict[str, Any], candidates: List[Candidate], tz_name: str) -> List[Candidate]:
    total = int(cfg.get("target_total", 80))
    min_recent_days = int(cfg.get("min_recent_days", 7))
    min_recent_fraction = float(cfg.get("min_recent_fraction", 0.5))

    now_dt = now_local(tz_name)

    by_species: Dict[str, List[Candidate]] = {sp: [] for sp in ALLOWED_SPECIES}
    for c in candidates:
        if c.species in by_species:
            by_species[c.species].append(c)
    for sp in by_species:
        by_species[sp].sort(key=lambda x: x.date, reverse=True)

    chosen: List[Candidate] = []
    chosen_keys: set = set()

    def can_pick(c: Candidate) -> bool:
        k = (to_date_str(c.date), c.species, c.area, c.source)
        return k not in chosen_keys

    def pick_one(c: Candidate) -> None:
        k = (to_date_str(c.date), c.species, c.area, c.source)
        if k in chosen_keys:
            return
        chosen.append(c)
        chosen_keys.add(k)

    species_order = sorted(ALLOWED_SPECIES, key=lambda s: -compute_species_targets(cfg, total).get(s, 0))

    # ── Phase 1: geographic balancing ────────────────────────────────────────
    # For each world region (underrepresented first), pick up to target_pins
    # candidates using species priority within that region.
    for _region_name, swlat, swlng, nelat, nelng, region_target in _GEO_REGIONS:
        region_picked = 0
        for sp in species_order:
            if region_picked >= region_target:
                break
            for c in by_species[sp]:
                if region_picked >= region_target:
                    break
                if not can_pick(c):
                    continue
                if swlat <= c.latitude <= nelat and swlng <= c.longitude <= nelng:
                    pick_one(c)
                    region_picked += 1

    # ── Phase 2: species balancing on remaining slots ─────────────────────────
    # Fill up to total using species targets, preferring recent observations.
    wanted = compute_species_targets(cfg, total)
    # Reduce wanted counts by what we already chose per species
    for c in chosen:
        if c.species in wanted:
            wanted[c.species] = max(0, wanted[c.species] - 1)

    species_order2 = sorted(wanted.keys(), key=lambda s: -wanted[s])

    def is_recent(c: Candidate) -> bool:
        return (now_dt.date() - c.date.date()).days <= min_recent_days

    need_recent = max(0, int((total * min_recent_fraction) + 0.9999) - sum(1 for c in chosen if is_recent(c)))
    recent_added = 0

    progressed = True
    while recent_added < need_recent and progressed and len(chosen) < total:
        progressed = False
        for sp in species_order2:
            if wanted.get(sp, 0) <= 0:
                continue
            for c in by_species[sp]:
                if not is_recent(c):
                    break
                if not can_pick(c):
                    continue
                pick_one(c)
                wanted[sp] -= 1
                recent_added += 1
                progressed = True
                break

    for sp in species_order2:
        while wanted.get(sp, 0) > 0 and len(chosen) < total:
            found = False
            for c in by_species[sp]:
                if not can_pick(c):
                    continue
                pick_one(c)
                wanted[sp] -= 1
                found = True
                break
            if not found:
                break

    # ── Phase 3: fill any remaining slots with most-recent unselected ─────────
    if len(chosen) < total:
        remaining: List[Candidate] = []
        for sp in by_species:
            for c in by_species[sp]:
                if can_pick(c):
                    remaining.append(c)
        remaining.sort(key=lambda c: c.date, reverse=True)
        for c in remaining:
            if len(chosen) >= total:
                break
            pick_one(c)

    chosen.sort(key=lambda c: c.date, reverse=True)
    return chosen[:total]


# -------------------------
# JSON output
# -------------------------

# -------------------------
# Movement / direction-of-travel inference
# -------------------------
# A competitor in the Salish Sea shows which way whales are heading, and users
# have asked for the same. We do NOT have per-animal IDs on most sightings (only
# ~1% carry an individualId), so instead of tracking named individuals we infer a
# short track from consecutive sightings of the SAME SPECIES that are close in
# both time and space, and we only keep it when the implied swim speed is
# physically plausible for a whale.
#
# That last check is what makes this defensible rather than decorative. In one
# week of Salish Sea data, naive pairing produced implied speeds of 576 km/h and
# 215 km/h — clearly two different pods, not one animal moving fast. Anything
# above MOVE_MAX_KMH is two separate groups and gets no arrow.
#
# Density gates itself: these constraints can only be satisfied where sightings
# are frequent enough to pair up, so arrows appear in hotspots like the Salish
# Sea and stay absent in thin regions. No region allow-list needed.
MOVE_MAX_HOURS = 6.0     # pairs further apart in time are unrelated
MOVE_MAX_KM    = 40.0    # ...or too far apart in space
MOVE_MIN_KM    = 0.3     # below this the bearing is GPS noise, not travel
MOVE_MAX_KMH   = 20.0    # sustained whale travel; above this it's a different pod

_COMPASS = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
            "S","SSW","SW","WSW","W","WNW","NW","NNW"]

def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

def annotate_movement(entries: List[Dict[str, Any]]) -> int:
    """Attach heading fields to entries where a defensible track can be inferred.

    Adds, on the LATER sighting of a qualifying pair:
      headingDegrees (0=N), headingCardinal, movedKm, speedKmh, headingFromId
    Entries without a defensible track are left untouched, so the app can simply
    draw an arrow when headingDegrees is present and nothing when it is not.
    """
    from collections import defaultdict
    by_species: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        ts = e.get("observedAt")
        if not ts:
            continue                      # need a real timestamp, not just a date
        if "acartia.io" in str(e.get("source", "")):
            continue                      # already one pin per group: two pins are two groups
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except Exception:
            continue
        e["_dt"] = dt
        by_species[e.get("species", "")].append(e)

    annotated = 0
    for species, rows in by_species.items():
        rows.sort(key=lambda r: r["_dt"])
        for prev, cur in zip(rows, rows[1:]):
            hours = (cur["_dt"] - prev["_dt"]).total_seconds() / 3600.0
            if hours <= 0 or hours > MOVE_MAX_HOURS:
                continue
            dist = haversine_km(prev["latitude"], prev["longitude"],
                                cur["latitude"], cur["longitude"])
            if dist < MOVE_MIN_KM or dist > MOVE_MAX_KM:
                continue
            kmh = dist / hours
            if kmh > MOVE_MAX_KMH:
                continue                  # two different pods, not one travelling
            brg = _bearing_deg(prev["latitude"], prev["longitude"],
                               cur["latitude"], cur["longitude"])
            cur["headingDegrees"] = round(brg, 1)
            cur["headingCardinal"] = _COMPASS[int((brg + 11.25) % 360 // 22.5)]
            cur["movedKm"] = round(dist, 1)
            cur["speedKmh"] = round(kmh, 1)
            cur["headingFromId"] = prev.get("id")
            annotated += 1

    for e in entries:
        e.pop("_dt", None)
    return annotated

def build_entries(candidates: List[Candidate]) -> List[Dict[str, Any]]:
    candidates = sorted(candidates, key=lambda c: c.date, reverse=True)

    entries: List[Dict[str, Any]] = []
    counters: Dict[Tuple[str, str], int] = {}

    for c in candidates:
        date_str = to_date_str(c.date)
        region_base = slugify((c.area or "").split("(")[0])[:20]
        region = region_base if region_base else "region"
        skey = species_key(c.species)

        k = (date_str, skey)
        counters[k] = counters.get(k, 0) + 1
        idx = counters[k]
        entry_id = f"{date_str}-{region}-{skey}-{idx:02d}"

        entry: Dict[str, Any] = {
            "id": entry_id,
            "name": c.name,
            "species": c.species,
            "info": c.info,
            "date": date_str,
            "latitude": float(c.latitude),
            "longitude": float(c.longitude),
            "area": c.area,
            "source": c.source,
            "behaviors": c.behaviors,
        }

        # UTC ISO8601 with Z suffix — decoded by the app's ISO8601DateFormatter.
        # Only present when the source reported a real clock time; shipped app
        # versions ignore the unknown key, so this is backward compatible.
        if c.observed_at is not None:
            entry["observedAt"] = c.observed_at.astimezone(tz.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        if c.photo_url:
            entry["photoURL"] = c.photo_url
        if c.photo_license:
            entry["photoLicense"] = c.photo_license
        if c.photo_attribution:
            entry["photoAttribution"] = c.photo_attribution
        if c.individual_id:
            entry["individualId"] = c.individual_id
            entry["individualName"] = c.individual_name or c.individual_id

        month = c.date.month
        seasonal = get_seasonal_status(c.species, c.latitude, c.longitude, month)
        if seasonal:
            entry["seasonalStatus"] = seasonal
        if is_notable_sighting(c.species, c.latitude, c.longitude, month):
            entry["notable"] = True

        entries.append(entry)

    entries.sort(key=lambda e: e["date"], reverse=True)
    return entries


# -------------------------
# Whale trail generation
# -------------------------

def build_whale_trails(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Builds whale_trails.json from the current whale_sightings.json entries.
    Groups sightings by individualId. Sightings sorted oldest-first so
    MapPolyline draws in chronological order.
    Schema: { "individual_id": { "name", "species", "sightings": [{"date","lat","lon"}] } }
    """
    trails: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        ind_id = entry.get("individualId")
        if not ind_id:
            continue
        date = entry.get("date", "")
        lat = entry.get("latitude")
        lon = entry.get("longitude")
        if not date or lat is None or lon is None:
            continue
        if ind_id not in trails:
            trails[ind_id] = {
                "name": entry.get("individualName") or ind_id.replace("_", " ").title(),
                "species": entry.get("species", ""),
                "sightings": [],
            }
        existing_dates = {s["date"] for s in trails[ind_id]["sightings"]}
        if date not in existing_dates:
            trails[ind_id]["sightings"].append({
                "date": date,
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
            })
    for trail in trails.values():
        trail["sightings"].sort(key=lambda s: s["date"])
    # Only keep individuals with 2+ sightings
    return {k: v for k, v in trails.items() if len(v["sightings"]) >= 2}


def merge_existing_trails(
    new_trails: Dict[str, Any],
    existing_path: str,
) -> Dict[str, Any]:
    """
    Merges new trails with previously saved ones so historical sightings
    outside the current max_days window are preserved. Trails grow over time.
    """
    try:
        with open(existing_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}

    merged = {}
    all_ids = set(existing.keys()) | set(new_trails.keys())
    for ind_id in all_ids:
        old = existing.get(ind_id, {})
        new = new_trails.get(ind_id, {})
        name = new.get("name") or old.get("name") or ind_id
        species = new.get("species") or old.get("species") or ""
        old_sightings = {s["date"]: s for s in (old.get("sightings") or [])}
        new_sightings = {s["date"]: s for s in (new.get("sightings") or [])}
        all_sightings = {**old_sightings, **new_sightings}
        sorted_sightings = sorted(all_sightings.values(), key=lambda s: s["date"])
        if len(sorted_sightings) >= 2:
            merged[ind_id] = {
                "name": name,
                "species": species,
                "sightings": sorted_sightings,
            }
    return merged


# -------------------------
# Config + main
# -------------------------

def max_days_at(cfg: Dict[str, Any], lat: float, lon: float, default: int) -> int:
    """How long a pin stays on the map at this position."""
    for r in cfg.get("regional_max_days") or []:
        if r["swlat"] <= lat <= r["nelat"] and r["swlng"] <= lon <= r["nelng"]:
            return min(default, int(r["max_days"]))
    return default


def is_website_source(cfg: Dict[str, Any]) -> bool:
    return PARSERS.get(cfg.get("parser")) in (parse_generic_html, parse_rss_feed)


def previous_website_candidates(cfg: Dict[str, Any], previous: List[Dict[str, Any]],
                                tz_name: str, source_key: str) -> List[Candidate]:
    """This website's pins from the last published map.

    Some sites answer GitHub's servers with a page that has no sightings on some
    runs and the real page on others. Keeping the last real sighting stops those
    pins flickering; the max_days window still retires them.
    """
    prefix = f"Reported by {cfg.get('credit') or source_key} on "
    out: List[Candidate] = []
    for e in previous:
        if not str(e.get("info", "")).startswith(prefix) or e.get("species") not in ALLOWED_SPECIES:
            continue
        dt = best_effort_parse_date(e.get("date", ""), tz_name, now_local(tz_name))
        if dt:
            out.append(Candidate(
                date=dt, species=e["species"], name=e["name"], info=e["info"], area=e["area"],
                source=e["source"], latitude=float(e["latitude"]), longitude=float(e["longitude"]),
                behaviors=list(e.get("behaviors") or []), source_key=source_key))
    return out


def load_config(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise RuntimeError(f"YAML parse error in {path}: {e}") from e

def main() -> None:
    global GLOBAL_MAX_DAYS
    global GLOBAL_ALLOWED_INAT_PHOTO_LICENSES

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(root, "config", "sources.yml")
    cfg = load_config(cfg_path)

    tz_name = cfg.get("timezone", "America/Vancouver")
    now_dt = now_local(tz_name)
    max_days = int(cfg.get("max_days", 14))
    GLOBAL_MAX_DAYS = max_days
    GLOBAL_ALLOWED_INAT_PHOTO_LICENSES = normalize_allowed_license_set(
        cfg.get("allowed_inat_photo_licenses")
    )

    require_landmask()

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "WhaleSightingsBot/1.0 (GitHub Actions; contact: actions@users.noreply.github.com)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
    )

    all_candidates: List[Candidate] = []

    try:
        with open(os.path.join(root, "whale_sightings.json"), encoding="utf-8") as f:
            previous = json.load(f)
    except (OSError, ValueError):
        previous = []
    # The map refreshes every 15 minutes; small tour company sites are only
    # visited by the first run of each hour.
    visit_websites = now_dt.minute < 15

    for s in cfg.get("sources", []):
        source_key = str(s.get("key", "unknown")).strip() or "unknown"
        parser_name = s.get("parser")
        url = s.get("url", "")

        if not parser_name or parser_name not in PARSERS:
            print(f"SKIP: {source_key} (unknown parser: {parser_name}) url={url}")
            continue

        website = is_website_source(s)
        if website and not visit_websites:
            kept = previous_website_candidates(s, previous, tz_name, source_key)
            all_candidates.extend(kept)
            print(f"KEEP: {source_key} not visited this run -> {len(kept)} kept")
            continue

        try:
            items = PARSERS[parser_name](s, session, tz_name, source_key)
            items = [c for c in items if within_window(c.date, now_dt, max_days)]
            all_candidates.extend(items)
            print(f"OK: {source_key} parser={parser_name} -> {len(items)} candidates")
        except Exception as e:
            print(f"WARN: {source_key} failed: {e}")
            if website:
                kept = previous_website_candidates(s, previous, tz_name, source_key)
                all_candidates.extend(kept)
                print(f"KEEP: {source_key} -> {len(kept)} from the last map")

    filtered = [c for c in all_candidates
                if within_window(c.date, now_dt, max_days_at(cfg, c.latitude, c.longitude, max_days))]
    # select_candidates deduplicates via (date, species, area, source) key —
    # iNat observations have unique source URLs so no extra geographic clustering needed.
    selected = select_candidates(cfg, filtered, tz_name)
    entries = build_entries(selected)

    moved = annotate_movement(entries)
    print(f"Direction-of-travel: annotated {moved} sightings with a defensible heading")

    out_path = os.path.join(root, "whale_sightings.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"Wrote {len(entries)} entries to whale_sightings.json")

    # Build + write whale_trails.json
    trails_path = os.path.join(root, "whale_trails.json")
    all_entries_for_trails = build_entries(all_candidates)
    new_trails = build_whale_trails(all_entries_for_trails)
    merged_trails = merge_existing_trails(new_trails, trails_path)
    with open(trails_path, "w", encoding="utf-8") as f:
        json.dump(merged_trails, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Wrote {len(merged_trails)} whale trails to whale_trails.json")
    for ind_id, trail in merged_trails.items():
        pts = len(trail['sightings'])
        print(f"  {ind_id}: {trail['name']} ({trail['species']}) — {pts} sightings")

if __name__ == "__main__":
    main()
