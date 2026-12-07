"""Load catalog data and compute analytics used by the dashboard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from sklearn.decomposition import PCA

import recommender as rec

FEATURES = ["danceability", "energy", "valence", "acousticness", "instrumentalness", "speechiness", "liveness"]
CATALOG_FIELDS = ["track_id", "name", "first_artist", "song_key", "year", "genre", "popularity", *FEATURES, "tempo"]
PAGE = 5000
WORKERS = 8
CLOSEST_PER_SEED = 10


def scroll_range(client: QdrantClient, start: str, stop: str | None) -> list[dict]:
    # Scan one UUID range so catalog loading can run in parallel.
    rows, offset = [], start
    while offset is not None and (stop is None or str(offset) < stop):
        points, offset = client.scroll(rec.COLLECTION, limit=PAGE, offset=offset, with_payload=CATALOG_FIELDS)
        rows += [{"point_id": str(point.id), **point.payload} for point in points]
    return [row for row in rows if stop is None or row["point_id"] < stop]


def load_catalog(client: QdrantClient) -> pd.DataFrame:
    starts = [f"{digit:x}0000000-0000-0000-0000-000000000000" for digit in range(16)]
    with ThreadPoolExecutor(WORKERS) as pool:
        slices = pool.map(lambda bounds: scroll_range(client, *bounds), zip(starts, [*starts[1:], None]))
        catalog = pd.DataFrame([row for rows in slices for row in rows], columns=["point_id", *CATALOG_FIELDS])
    numeric = ["year", "popularity", "tempo", *FEATURES]
    catalog[numeric] = catalog[numeric].apply(pd.to_numeric, errors="coerce")
    return catalog.set_index("point_id")


def vector_sizes(client: QdrantClient) -> dict[str, int]:
    vectors = client.get_collection(rec.COLLECTION).config.params.vectors
    return {name: vectors[name].size for name in rec.VECTORS}


def closest_moods(catalog: pd.DataFrame, closest: pd.DataFrame, moods: list[str]) -> pd.DataFrame:
    # Count each seed's nearest neighbors by mood, keeping empty moods visible.
    found = catalog["mood"].reindex(closest["neighbor"]).to_numpy()
    counts = pd.crosstab(closest["seed"].to_numpy(), found)
    return counts.reindex(index=closest["seed"].unique(), columns=moods, fill_value=0)


def mood_pairs(seed_moods: pd.Series, counts: pd.DataFrame, moods: list[str]) -> pd.DataFrame:
    pairs = counts.groupby(seed_moods.reindex(counts.index).to_numpy()).sum()
    return pairs.reindex(index=moods, columns=moods, fill_value=0)


def song_map(client: QdrantClient, point_ids: list[str], vector: str) -> tuple[np.ndarray, np.ndarray]:
    # Normalize embeddings before projecting them into a two-dimensional map.
    vectors = {}
    for start in range(0, len(point_ids), 500):
        points = client.retrieve(rec.COLLECTION, ids=point_ids[start : start + 500], with_payload=False, with_vectors=[vector])
        vectors.update({str(point.id): point.vector[vector] for point in points})
    matrix = np.array([vectors[point_id] for point_id in point_ids], dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    pca = PCA(n_components=2, random_state=0)
    return pca.fit_transform(matrix), pca.explained_variance_ratio_
