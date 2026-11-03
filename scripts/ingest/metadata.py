"""Spotify metadata -> qdrant payloads"""

from __future__ import annotations

import ast
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd


def parse_list(text: str) -> list[str]:
    # list columns are saved as text like '["A", "B"]'
    try:
        return json.loads(text)
    except ValueError: # some artists use python quotes ['A'] instead of json ones
        return ast.literal_eval(text)


def normalize(text: Any) -> str:
    # some cleaning
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower() # no accents + lowercase
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text) # drops (Remastered 2011), [Live] ...
    text = re.sub(r"\s-\s.*$", " ", text) # drops " - Remastered" ...
    text = re.sub(r"\b(feat|ft)\b\.?.*$", " ", text) # drops feat. someone
    text = re.sub(r"[^a-z0-9]+", " ", text) # only letters and numbers
    return text.strip()


def song_key(first_artist: str | None, name: str | None) -> str:
    return f"{normalize(first_artist or '')}|{normalize(name or '')}" # same key for re-releases, remasters and remixes of a song. we use it to dedupe results


def search_text(name: str |None, artists: list[str]) -> str:
    return " ".join([name or "", *artists]).strip() # song name + artists, this is what the search box looks at


def load_metadata(path: Path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    raw = raw[raw["id"].notna()] # only rows with a spotify track id (~20k rows have none)

    # We can reduce this, this looks like a lot of fields for filtering...
    meta = pd.DataFrame({
        "track_id": raw["id"].astype(str),
        "name": raw["Track"],
        "artists": raw["Artist"].map(parse_list),
        "album": raw["album_name"],
        "year": raw["year"].astype("Int64"),
        "genre": raw["genre"],
        "niche_genres": raw["niche_genres"].map(parse_list),
        "popularity": raw["popularity"],
        "artist_followers": raw["total_artist_followers"],
        "artist_popularity": raw["avg_artist_popularity"],
        "artist_ids": raw["artist_ids"].map(parse_list),
        "danceability": raw["Danceability"],
        "energy": raw["Energy"],
        "loudness": raw["Loudness"],
        "speechiness": raw["Speechiness"],
        "acousticness": raw["acousticness"],
        "instrumentalness": raw["instrumentalness"],
        "liveness": raw["liveness"],
        "valence": raw["valence"],
        "tempo": raw["tempo"],
        "duration_ms": raw["duration_ms"],
        "lyrics": raw["lyrics"],
        "lyrics_source": raw["lyrics_source"],
    })

    # extra fields the app uses
    meta["first_artist"] = meta["artists"].map(lambda artists: artists[0] if artists else None)
    meta["song_key"] = [song_key(a, n) for a, n in zip(meta["first_artist"], meta["name"])]
    meta["search_text"] = [search_text(n, a) for n, a in zip(meta["name"], meta["artists"])]
    return meta.set_index("track_id")


def clean(value:Any)-> Any:
    return None if isinstance(value, float) and math.isnan(value) else value # NaN is not valid json


def build_payloads(meta: pd.DataFrame, ids: list[str]) -> list[dict[str, Any]]:
    records = meta.loc[ids].to_dict("records") # every song has metadata so a missing id fails here
    return [{"track_id": track_id, **{key: clean(value) for key, value in record.items()}} for track_id, record in zip(ids, records)]
