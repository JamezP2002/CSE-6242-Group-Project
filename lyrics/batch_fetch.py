"""Fetch lyrics from LRCLIB for the songs in combined_spotify_data.csv and fill them into the lyrics column.

Run from the repo root:   python -m lyrics.batch_fetch

Each unique artist/track is looked up once and the result is saved to a small cache, so the script
can be stopped at any time and rerun. Lyrics already in the file are never changed.
Output: data/lyrics_output/spotify_with_lyrics.parquet
"""
import ast
import difflib
import json
import random
import re
import sqlite3
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from .config import MAX_RETRIES, REQUEST_TIMEOUT_SEC
from .lyrics_fetcher import API_URL, _session, clean_lyrics, fetch_lyrics

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "data" / "SpotifyData" / "combined_spotify_data.csv"
ENCODING = "utf-8-sig"
ARTIST_COL = "Artist"
TRACK_COL = "Track"

OUTPUT_DIR = ROOT_DIR / "data" / "lyrics_output"
CACHE_PATH = OUTPUT_DIR / "lyrics_cache_v2.sqlite"
OUTPUT_PATH = OUTPUT_DIR / "spotify_with_lyrics.parquet" # Final output
NOT_FOUND_PATH = OUTPUT_DIR / "lyrics_not_found.csv" # Store songs that we couldn't find lyrics for

# New lyrics are written into the file's own "lyrics" column, but only where it is empty
# These extra columns record where each row's lyrics came from
STATUS_COL = "lrclib_status"
LYRICS_COL = "lrclib_lyrics"           # Lyrics pulled from LRCLIB that will be merged with the existing Lyrics column
SOURCE_COL = "lyrics_source"           # original, lrclib or none
MATCH_COL = "lrclib_match"             # exact, simplified, other_artist or search

ONLY_MISSING_LYRICS = True    # skip rows whose own "lyrics" column already has text
TRY_OTHER_ARTISTS = True      # if the first artist misses, try the other credited artists (up to 2)
USE_SEARCH_FALLBACK = True    # fallback option: LRCLIB search, accepted only on a close name + duration match
SEARCH_MAX_DURATION_DIFF_S = 5   # a search hit must be within this many seconds of our song
SEARCH_URL = API_URL.rsplit("/", 1)[0] + "/search"
MAX_WORKERS = 2               # parallel requests; keep low to avoid 429/503 errors from LRCLIB
CHUNK_SIZE = 1000             # results are saved to the cache every CHUNK_SIZE amount of songs
LIMIT = None                  # None = everything; set a number (e.g. 500) to test on a random sample


# Clean up some extra characters
_MOJIBAKE_HINTS = ("Ã", "Â", "â€")


def fix_mojibake(text):
    """i.e. 'Lux Ã†terna' """
    if not any(h in text for h in _MOJIBAKE_HINTS):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

# Look for extra parts of a song like (remixed)
_NOISE_IN_BRACKETS = re.compile(
    r"\s*[\(\[][^\)\]]*\b(?:feat|ft|featuring|with|from|soundtrack|remaster(?:ed)?|remix|version|mono|stereo|edit)\b[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_NOISE_AFTER_DASH = re.compile(
    r"\s+-\s+[^-]*\b(?:remaster(?:ed)?|remix|version|mono|stereo|edit)\b.*$", re.IGNORECASE 
)


def simplify_track(track):
    """'Song (feat. X) - 2011 Remaster' -> 'Song'. Used for a second try when the exact title misses."""
    simpler = _NOISE_IN_BRACKETS.sub("", track)
    simpler = _NOISE_AFTER_DASH.sub("", simpler)
    return simpler.strip() or track


def parse_artists(raw):
    """Return the list of artist names in one cell.

    Handles plain names ("Queen"), ';'-separated names ("Queen;David Bowie") and list-style
    cells like ["Krizz Kaliko", "Rittz"]. Spotify lists the main artist first.
    """
    raw = raw.strip()
    if raw.startswith("[") and raw.endswith("]"):
        names = None
        for parser in (json.loads, ast.literal_eval):
            try:
                names = parser(raw)
                break
            except (ValueError, SyntaxError):
                continue
        if isinstance(names, list):
            names = [str(n).strip() for n in names if str(n).strip()]
            return names or [""]
    names = [a.strip() for a in raw.split(";") if a.strip()]
    return names or [""]


def load_data():
    print(f"Reading {DATASET_PATH} ...")
    df = pd.read_csv(DATASET_PATH, encoding=ENCODING, low_memory=False)
    print(f"{len(df):,} rows, {len(df.columns)} columns")

    missing = [c for c in (ARTIST_COL, TRACK_COL) if c not in df.columns]
    if missing:
        raise SystemExit(f"Column(s) {missing} not found. Columns are: {list(df.columns)}")
    for col in ("row_id", STATUS_COL, SOURCE_COL, MATCH_COL):
        if col in df.columns:
            raise SystemExit(f"The file already has a '{col}' column; pick a different name in the settings.")
    if "lyrics" in df.columns:
        print(f"Note: the file already has a 'lyrics' column with {df['lyrics'].notna().sum():,} "
              f"non-empty rows. Those are kept as they are; empty ones get filled from LRCLIB.")

    artist = df[ARTIST_COL].fillna("").astype(str)
    track = df[TRACK_COL].fillna("").astype(str)
    fixed_artist = artist.map(fix_mojibake)
    fixed_track = track.map(fix_mojibake)

    df.insert(0, "row_id", range(len(df)))
    parsed = fixed_artist.map(parse_artists)
    df["_artists"] = parsed
    df["_search_artist"] = parsed.map(lambda names: names[0])   # search with the main artist
    df["_search_track"] = fixed_track.str.strip()
    df["_name_repaired"] = (artist != fixed_artist) | (track != fixed_track)
    df["_multi_artist"] = parsed.map(len) > 1

    duration = pd.Series(float("nan"), index=df.index)          # seconds, used to confirm search matches
    if "duration_ms" in df.columns:
        duration = pd.to_numeric(df["duration_ms"], errors="coerce") / 1000
    if "Duration_min" in df.columns:
        duration = duration.fillna(pd.to_numeric(df["Duration_min"], errors="coerce") * 60)
    df["_duration_s"] = duration
    return df


def _has_existing_lyrics(frame):
    return frame["lyrics"].fillna("").astype(str).str.strip() != ""


def open_cache():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS lyrics ("
        "artist TEXT, track TEXT, status TEXT, lyrics TEXT, via TEXT, matched TEXT, "
        "PRIMARY KEY (artist, track))"
    )
    return conn


def _norm(text):
    """Lowercase, drop accents and punctuation, so 'Beyoncé' and 'beyonce' compare equal."""
    text = unicodedata.normalize("NFKD", str(text).lower().replace("&", " and "))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[\W_]+", " ", text).strip()


def _similar(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


def _artist_score(candidate_artist, names):
    """How well LRCLIB's artist matches any of the artists credited on our song (0 to 1)."""
    cand = _norm(candidate_artist)
    best = 0.0
    for name in names:
        n = _norm(name)
        if not n or not cand:
            continue
        if len(n) >= 3 and (f" {n} " in f" {cand} " or f" {cand} " in f" {n} "):
            best = max(best, 0.95)      # e.g. "Beyonce" inside "Beyonce Jay Z"
        best = max(best, _similar(name, candidate_artist))
    return best


def _score_candidate(cand, names, track, duration_s):
    """Score one LRCLIB search result, or return None if it is not a safe match."""
    c_track = cand.get("trackName") or cand.get("name") or ""
    track_sim = max(_similar(track, c_track), _similar(simplify_track(track), simplify_track(c_track)))
    artist_sim = _artist_score(cand.get("artistName") or "", names)
    if track_sim < 0.9 or artist_sim < 0.85:
        return None
    penalty = 0.0
    c_dur = cand.get("duration")
    if duration_s and c_dur:
        diff = abs(float(c_dur) - duration_s)
        if diff > SEARCH_MAX_DURATION_DIFF_S:
            return None                 # probably a different version (live, extended, ...)
        penalty = diff / (SEARCH_MAX_DURATION_DIFF_S + 1)
    elif track_sim < 0.95 or artist_sim < 0.9:
        return None                     # no duration to confirm it, so demand a closer name match
    has_text = cand.get("instrumental") or (cand.get("plainLyrics") or cand.get("syncedLyrics") or "").strip()
    if not has_text:
        return None
    return track_sim + artist_sim - penalty


def _search(track_name, artist_name=None):
    """Call LRCLIB's search endpoint. Returns (list of results, "") or (None, reason) on an error."""
    params = {"track_name": track_name}
    if artist_name:
        params["artist_name"] = artist_name
    detail = ""
    for attempt in range(MAX_RETRIES):
        try:
            resp = _session.get(SEARCH_URL, params=params, timeout=REQUEST_TIMEOUT_SEC)
        except requests.RequestException as exc:
            detail = type(exc).__name__
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            data = resp.json()
            return (data if isinstance(data, list) else []), ""
        if resp.status_code == 404:
            return [], ""
        if resp.status_code == 429 or resp.status_code >= 500:
            detail = f"HTTP {resp.status_code}"
            time.sleep(2 ** attempt)
            continue
        return None, f"HTTP {resp.status_code}"
    return None, detail


def search_best_match(artist, track, others, duration_s):
    """Last resort. Returns (status, lyrics, what_we_matched, error_reason)."""
    names = [artist] + list(others)
    query_track = simplify_track(track)
    for query_artist in (artist, None):   # second pass: title only, in case the artist is spelled differently
        candidates, detail = _search(query_track, query_artist)
        if candidates is None:
            return "error", "", "", detail
        scored = []
        for cand in candidates:
            score = _score_candidate(cand, names, track, duration_s)
            if score is not None:
                scored.append((score, cand))
        if scored:
            best = max(scored, key=lambda pair: pair[0])[1]
            dur = best.get("duration")
            matched = (f"{best.get('artistName')} - {best.get('trackName')} "
                       f"({'no duration' if dur is None else str(round(float(dur))) + 's'})")
            if best.get("instrumental"):
                return "instrumental", "", matched, ""
            text = clean_lyrics(best.get("plainLyrics") or best.get("syncedLyrics") or "")
            if text:
                return "found", text, matched, ""
    return "not_found", "", "", ""


def fetch_with_fallback(artist, track, others=(), duration_s=None):
    """Try the exact title, a simplified title, other credited artists, then LRCLIB search.

    Returns (status, lyrics, method, error_reason, what_we_matched).
    """
    simpler = simplify_track(track)
    attempts = [(artist, track, "exact")]
    if simpler != track:
        attempts.append((artist, simpler, "simplified"))
    if TRY_OTHER_ARTISTS:
        for other in list(others)[:2]:
            attempts.append((other, track, "other_artist"))
            if simpler != track:
                attempts.append((other, simpler, "other_artist"))
    for name, title, method in attempts:
        result = fetch_lyrics(name, title)
        if result.status in ("found", "instrumental"):
            return result.status, result.lyrics, method, "", ""
        if result.status == "error":
            return "error", "", method, getattr(result, "detail", ""), ""
    if USE_SEARCH_FALLBACK:
        status, text, matched, detail = search_best_match(artist, track, others, duration_s)
        if status != "not_found":
            return status, text, "search", detail, matched
    return "not_found", "", "exact", "", ""


def fetch_all(pairs, conn, meta):
    done = set(conn.execute("SELECT artist, track FROM lyrics"))
    todo = [p for p in pairs if p not in done]
    print(f"{len(pairs):,} songs in this run, {len(pairs) - len(todo):,} already in the cache, "
          f"{len(todo):,} to fetch")
    if not todo:
        return

    live, error_reasons = Counter(), Counter()
    bar = tqdm(total=len(pairs), initial=len(pairs) - len(todo), unit="song", dynamic_ncols=True)
    pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    futures = {}
    try:
        for start in range(0, len(todo), CHUNK_SIZE):
            chunk = todo[start:start + CHUNK_SIZE]
            futures = {pool.submit(fetch_with_fallback, a, t, meta[(a, t)][0], meta[(a, t)][1]): (a, t)
                       for a, t in chunk}
            rows = []
            try:
                for fut in as_completed(futures):
                    artist, track = futures[fut]
                    try:
                        status, text, via, detail, matched = fut.result()
                    except Exception as exc:
                        status, text, via, detail, matched = "error", "", "exact", type(exc).__name__, ""
                    live[status] += 1
                    if status == "error":
                        error_reasons[detail or "unknown"] += 1
                    if status != "error":      # errors are not saved, so a rerun retries them
                        rows.append((artist, track, status, text, via, matched))
                    bar.update(1)
                    bar.set_postfix(found=live["found"], not_found=live["not_found"],
                                    instrumental=live["instrumental"], errors=live["error"])
            finally:
                conn.executemany("INSERT OR REPLACE INTO lyrics VALUES (?, ?, ?, ?, ?, ?)", rows)
                conn.commit()
    except KeyboardInterrupt:
        print("\nStopped by you. Progress is saved; run the script again to continue.")
        for fut in futures:          # drop queued work; calls already running will finish
            fut.cancel()
        pool.shutdown(wait=False)
    else:
        pool.shutdown()
    finally:
        bar.close()
        if error_reasons:
            print(f"Errors by reason (these songs were not saved; rerun to retry them): {dict(error_reasons)}")

def print_summary(out, saved, total_pairs):
    print("\nSongs looked up:")
    print(saved["status"].value_counts().to_string())
    print("\nHow the songs were matched:")
    print(saved.loc[saved["status"].isin(["found", "instrumental"]), "via"].value_counts().to_string())
    print(f"\n{total_pairs - len(saved):,} songs not fetched yet (rerun to retry errors)")

    sources = out[SOURCE_COL].value_counts()
    original, added = sources.get("original", 0), sources.get("lrclib", 0)
    print(f"Lyrics column: {original:,} original + {added:,} from LRCLIB = {original + added:,} "
          f"of {len(out):,} rows ({(original + added) / len(out):.1%})")


def export(df, conn, targeted):
    saved = pd.read_sql_query("SELECT artist, track, status, lyrics, via FROM lyrics", conn)
    saved = saved[[(a, t) in targeted for a, t in zip(saved["artist"], saved["track"])]]   # ignore older test songs in the cache
    total_pairs = len(targeted)
    lookup = saved.rename(columns={"artist": "_search_artist", "track": "_search_track", "status": STATUS_COL,
                                   "lyrics": LYRICS_COL, "via": MATCH_COL})
    merged = df.merge(lookup, on=["_search_artist", "_search_track"], how="left")
    merged[STATUS_COL] = merged[STATUS_COL].fillna("pending")   # not fetched yet, or failed (rerun to retry)
    blank = (merged["_search_artist"] == "") | (merged["_search_track"] == "")
    merged.loc[blank, STATUS_COL] = "missing_name"
    if ONLY_MISSING_LYRICS and "lyrics" in merged.columns:
        skipped = _has_existing_lyrics(merged) & (merged[STATUS_COL] == "pending")
        merged.loc[skipped, STATUS_COL] = "skipped_has_lyrics"
    merged[LYRICS_COL] = merged[LYRICS_COL].fillna("")
    merged[MATCH_COL] = merged[MATCH_COL].fillna("")

    # Put the new lyrics into the file's own "lyrics" column, only where it is empty.
    if "lyrics" not in merged.columns:
        merged["lyrics"] = ""
    merged["lyrics"] = merged["lyrics"].astype("object")
    has_text = _has_existing_lyrics(merged)                       # checked before filling
    fill = ~has_text & (merged[STATUS_COL] == "found")
    merged.loc[fill, "lyrics"] = merged.loc[fill, LYRICS_COL]
    merged[SOURCE_COL] = "none"
    merged.loc[fill, SOURCE_COL] = "lrclib"
    merged.loc[has_text, SOURCE_COL] = "original"

    out = merged.drop(columns=["_search_artist", "_search_track", "_name_repaired", "_multi_artist",
                               "_artists", "_duration_s", LYRICS_COL])

    for col in out.select_dtypes(include="object").columns:      # parquet needs one type per column
        if out[col].map(type).nunique() > 1:
            out[col] = out[col].astype("string")
    out.to_parquet(OUTPUT_PATH, index=False, compression="zstd")
    print(f"\nSaved {len(out):,} rows x {len(out.columns)} columns to {OUTPUT_PATH}")

    saved.loc[saved["status"] == "not_found", ["artist", "track"]].to_csv(NOT_FOUND_PATH, index=False, encoding="utf-8-sig")
    print_summary(out, saved, total_pairs)


def main():
    df = load_data()
    valid = df[(df["_search_artist"] != "") & (df["_search_track"] != "")]
    if ONLY_MISSING_LYRICS and "lyrics" in df.columns:
        have_text = _has_existing_lyrics(valid)
        print(f"{int(have_text.sum()):,} rows already have lyrics in the file; "
              f"looking up the other {int((~have_text).sum()):,}")
        valid = valid[~have_text]
    unique = valid.drop_duplicates(subset=["_search_artist", "_search_track"])
    meta = {}   # (artist, track) -> (other credited artists, duration in seconds or None)
    for artist, track, artists, dur in zip(unique["_search_artist"], unique["_search_track"],
                                           unique["_artists"], unique["_duration_s"]):
        meta[(artist, track)] = (artists[1:], None if pd.isna(dur) else float(dur))
    all_pairs = list(meta)
    pairs = all_pairs
    if LIMIT and LIMIT < len(all_pairs):
        pairs = random.Random(42).sample(all_pairs, LIMIT)
        print(f"TEST MODE: using a random sample of {LIMIT} songs (set LIMIT = None for the full run)")

    conn = open_cache()
    try:
        fetch_all(pairs, conn, meta)
    finally:
        export(df, conn, set(all_pairs))   # also runs after Ctrl+C
        conn.close()


if __name__ == "__main__":
    main()