"""qdrant queries behind the app: song search and weighted recommendations"""

from __future__ import annotations

from dataclasses import dataclass
import uuid

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Direction,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchText,
    OrderBy,
    Range,
    Record,
    SearchParams,
)

COLLECTION = "songs"
VECTORS = {
    "vggish": "Sound (VGGish)",
    "mert": "Music (MERT)",
    "qwen3": "Lyrics (qwen3)",
}
AUDIO_FEATURES = ("energy", "valence", "danceability", "acousticness")  # sidebar sliders. They have payload indexes
SONG_FIELDS = ["track_id", "name", "artists", "album", "year", "genre", "popularity", "song_key"]  # what the tables show + song_key to dedupe
CANDIDATES_PER_VECTOR = 200 # closest songs we take from each vector before scoring them


@dataclass(frozen=True)
class Filters: # sidebar filters. frozen so streamlit can cache it
    genres: tuple[str, ...] = ()
    years: tuple[int, int] | None = None
    min_popularity: int = 0
    features: tuple[tuple[str, float, float], ...] = () # (feature, low, high) for the sliders we moved
    exclude_seed_artists: bool = True


def songs_frame(points: list[Record]) -> pd.DataFrame:
    if not points: # no matches
        return pd.DataFrame()
    df = pd.DataFrame([{"point_id": str(point.id), **point.payload} for point in points])
    df["artists"] = df["artists"].str.join(", ") # ["A", "B"] -> "A, B"
    return df


def search_songs(client: QdrantClient, text: str, limit: int = 50) -> pd.DataFrame:
    words = text.strip()
    query_filter = Filter(must=[FieldCondition(key="search_text", match=MatchText(text=words))]) if words else None # empty box = just the most popular songs
    points, _ = client.scroll(
        COLLECTION,
        scroll_filter=query_filter,
        limit=limit,
        order_by=OrderBy(key="popularity", direction=Direction.DESC),
        with_payload=SONG_FIELDS,
    )
    return songs_frame(points)


def songs_by_id(client: QdrantClient, point_ids: list[str]) -> pd.DataFrame:
    return songs_frame(client.retrieve(COLLECTION, ids=point_ids, with_payload=SONG_FIELDS))


def random_songs(client: QdrantClient, count: int = 3, features: tuple[tuple[str, float, float], ...] = ()) -> pd.DataFrame:
    scroll_filter = (
        Filter(must=[FieldCondition(key=feat, range=Range(gte=low, lte=high)) for feat, low, high in features])
        if features
        else None
    )
    points, _ = client.scroll(
        COLLECTION,
        scroll_filter=scroll_filter,
        limit=count,
        offset=str(uuid.uuid4()),
        with_payload=SONG_FIELDS,
    )
    if len(points) < count:
        points, _ = client.scroll(COLLECTION, scroll_filter=scroll_filter, limit=count, with_payload=SONG_FIELDS)
    return songs_frame(points)


def genres(client: QdrantClient) -> list[str]:
    return sorted(hit.value for hit in client.facet(COLLECTION, key="genre", limit=100, exact=True).hits) # every genre in the collection


def year_bounds(client: QdrantClient) -> tuple[int, int]:
    oldest, _ = client.scroll(COLLECTION, limit=1,order_by=OrderBy(key="year", direction=Direction.ASC), with_payload=["year"])
    newest, _ = client.scroll(COLLECTION, limit=1, order_by=OrderBy(key="year", direction=Direction.DESC), with_payload=["year"])
    return int(oldest[0].payload["year"]), int(newest[0].payload["year"])


def build_filter(filters: Filters, seeds: list[Record]) -> Filter:
    # sidebar filters
    must = []
    if filters.genres:
        must.append(FieldCondition(key="genre", match=MatchAny(any=list(filters.genres))))
    if filters.years:
        low, high = filters.years
        must.append(FieldCondition(key="year", range=Range(gte=low, lte=high)))
    if filters.min_popularity > 0:
        must.append(FieldCondition(key="popularity", range=Range(gte=filters.min_popularity)))
    for feature, low, high in filters.features:
        must.append(FieldCondition(key=feature,range=Range(gte=low, lte=high)))
    if not seeds: # only typed text, nothing to leave out
        return Filter(must=must)

    # never recommend the seeds or other versions of them
    must_not = [
        HasIdCondition(has_id=[seed.id for seed in seeds]),
        FieldCondition(key="song_key",match=MatchAny(any=[seed.payload["song_key"] for seed in seeds]))]
    artists = sorted({seed.payload["first_artist"] for seed in seeds if seed.payload.get("first_artist")})
    if filters.exclude_seed_artists and artists:
        must_not.append(FieldCondition(key="first_artist", match=MatchAny(any=artists)))
    return Filter(must=must, must_not=must_not)


def unit(vector: np.ndarray) -> np.ndarray:
    return vector/np.linalg.norm(vector)


def finders(active: dict[str, float], seeds: list[Record], text_query: list[float] | None) -> list[str]:
    
    if not seeds: # only text
        return ["qwen3"]
    
    found= ["vggish"] if "vggish" in active else list(active) # sound picks the songs. lists led by it were rated highest in our tests
    
    if text_query is not None and "qwen3" in active and "qwen3" not in found:
        found.append("qwen3") # typed lyrics bring their own songs too
    
    return found


def recommend(client: QdrantClient, seed_ids: list[str], weights: dict[str, float], filters:Filters, top_n: int, text_query: list[float] | None = None) -> pd.DataFrame:
    # Build a shared candidate pool, then rank it using every active embedding.
    active = {name: weight for name, weight in weights.items() if weight > 0} # the app makes sure there is at least one

    if not seed_ids: # only text
        active = {name: weight for name, weight in active.items() if name == "qwen3"}

    seeds = client.retrieve(COLLECTION,ids=seed_ids, with_payload=["song_key", "first_artist"], with_vectors=list(active)) if seed_ids else []
    queries = {name: np.mean([seed.vector[name] for seed in seeds], axis=0) for name in active if seeds} # several seeds -> one average vector
    
    
    if text_query is not None and "qwen3" in active: # seeds and text count the same
        queries["qwen3"] = unit(queries["qwen3"]) + unit(np.array(text_query)) if seeds else np.array(text_query)
    queries = {name: query.tolist() for name, query in queries.items()}
    query_filter = build_filter(filters, seeds)

    candidates = set()
    for name in finders(active, seeds, text_query): # 200 closest songs that pass the filters
        hits = client.query_points(COLLECTION, query=queries[name], using=name, query_filter=query_filter, limit=CANDIDATES_PER_VECTOR).points
        candidates.update(hit.id for hit in hits)
        
    if not candidates: # nothing passes the filters
        return pd.DataFrame()

    only_candidates = Filter(must=[HasIdCondition(has_id=list(candidates))])
    similarity = {}
    for name in active: # exact score of every candidate on every vector, also the ones that did not pick it
        hits = client.query_points(
            COLLECTION,
            query=queries[name],
            using=name,
            query_filter=only_candidates,
            limit=len(candidates),
            search_params=SearchParams(exact=True)).points
        similarity[name] = {str(hit.id): hit.score for hit in hits}

    scores = pd.DataFrame(similarity)
    z = (scores-scores.mean())/scores.std(ddof=0).replace(0, 1)    # z-score so every vector is on the same scale
    scores.insert(0, "score", sum(weight * z[name] for name, weight in active.items()) / sum(active.values())) # weighted average
    scores = scores.sort_values("score", ascending=False)

    songs = songs_by_id(client, scores.index[: top_n * 3].tolist()).set_index("point_id") # a few extra since the dedupe drops some
    result = songs.join(scores, how="inner").sort_values("score", ascending=False)
    return result.drop_duplicates("song_key").head(top_n).reset_index() # one version per song
