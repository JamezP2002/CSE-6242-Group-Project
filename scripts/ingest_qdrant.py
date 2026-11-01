"""Load the project's audio and lyric parquet embeddings into Qdrant."""

from __future__ import annotations

import argparse
import os
import re
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

AUDIO_FILES = {
    "mert": "filtered_mert_embeddings.parquet",
    "mel_stats": "filtered_mel_stats_embeddings.parquet",
    "panns": "filtered_panns_embeddings.parquet",
    "vggish": "filtered_vggish_embeddings.parquet",
}
LYRIC_FILE = "filtered_qwen3_embeddings.parquet"
EMBEDDING_COLUMN = re.compile(r"^embedding_?(\d+)$")
AUDIO_COLLECTION = "audio_embeddings"
LYRIC_COLLECTION = "lyric_embeddings"


def embedding_columns(path: Path) -> list[str]:
    columns = pq.read_schema(path).names
    embeddings = [column for column in columns if EMBEDDING_COLUMN.match(column)]
    embeddings.sort(key=lambda column: int(EMBEDDING_COLUMN.match(column).group(1)))
    indexes = [int(EMBEDDING_COLUMN.match(column).group(1)) for column in embeddings]
    if not embeddings or indexes != list(range(len(embeddings))):
        raise ValueError(f"{path} must contain contiguous embedding_0..embedding_N columns")
    return embeddings


def point_id(track_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"track:{track_id}"))


def collection_exists_with_config(
    client: QdrantClient,
    collection: str,
    vectors: dict[str, int],
) -> None:
    if client.collection_exists(collection):
        info = client.get_collection(collection)
        configured = info.config.params.vectors
        if not isinstance(configured, dict):
            raise ValueError(f"Collection {collection!r} must use named vectors")
        for name, dimension in vectors.items():
            vector = configured.get(name)
            if vector is None or vector.size != dimension or vector.distance != Distance.COSINE:
                raise ValueError(
                    f"Collection {collection!r} has an incompatible {name!r} vector"
                )
        return

    client.create_collection(
        collection_name=collection,
        vectors_config={
            name: VectorParams(size=dimension, distance=Distance.COSINE)
            for name, dimension in vectors.items()
        },
    )


def batch_rows(
    path: Path, columns: list[str], batch_size: int
) -> Iterator[dict[str, list[Any]]]:
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, columns=columns
    ):
        yield batch.to_pydict()


def metadata(data: dict[str, list[Any]], index: int, source: str) -> dict[str, Any]:
    track_id = data["id"][index]
    if track_id is None:
        raise ValueError(f"{source} contains a row without an id")
    return {
        "track_id": str(track_id),
        "track_name": data["name"][index],
        "artist": data["artist"][index],
        "source_file": source,
    }


def vector(data: dict[str, list[Any]], columns: list[str], index: int, source: str) -> list[float]:
    values = np.asarray([data[column][index] for column in columns], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{source} contains a non-finite vector")
    return values.tolist()


def ingest_audio(
    client: QdrantClient, data_dir: Path, batch_size: int
) -> int:
    paths = {name: data_dir / filename for name, filename in AUDIO_FILES.items()}
    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing audio parquet file: {missing[0]}")

    schemas = {name: embedding_columns(path) for name, path in paths.items()}
    dimensions = {name: len(columns) for name, columns in schemas.items()}
    collection_exists_with_config(client, AUDIO_COLLECTION, dimensions)
    readers = {
        name: batch_rows(path, ["id", "name", "artist"] + columns, batch_size)
        for name, (path, columns) in zip(paths, zip(paths.values(), schemas.values()))
    }
    total = 0

    while True:
        batches = {name: next(reader, None) for name, reader in readers.items()}
        if all(batch is None for batch in batches.values()):
            break
        if any(batch is None for batch in batches.values()):
            raise ValueError("Audio parquet files have different row counts")
        first = batches["mert"]
        row_count = len(first["id"])
        if any(len(batch["id"]) != row_count for batch in batches.values()):
            raise ValueError("Audio parquet batches have different sizes")

        points = []
        for index in range(row_count):
            first_metadata = metadata(first, index, paths["mert"].name)
            track_id = first_metadata["track_id"]
            vectors = {}
            for name, batch in batches.items():
                current = metadata(batch, index, paths[name].name)
                if current["track_id"] != track_id:
                    raise ValueError(f"Audio files are not aligned at track {track_id}")
                vectors[name] = vector(batch, schemas[name], index, paths[name].name)
            points.append(
                PointStruct(id=point_id(track_id), vector=vectors, payload=first_metadata)
            )
        client.upsert(collection_name=AUDIO_COLLECTION, points=points, wait=True)
        total += row_count
        print(f"audio_embeddings: uploaded {total:,} rows", flush=True)
    return total


def ingest_lyrics(client: QdrantClient, data_dir: Path, batch_size: int) -> int:
    path = data_dir / LYRIC_FILE
    if not path.exists():
        raise FileNotFoundError(f"Missing lyric parquet file: {path}")
    columns = embedding_columns(path)
    collection_exists_with_config(client, LYRIC_COLLECTION, {"qwen3": len(columns)})
    total = 0
    for data in batch_rows(path, ["id", "name", "artist"] + columns, batch_size):
        points = []
        for index in range(len(data["id"])):
            payload = metadata(data, index, path.name)
            points.append(
                PointStruct(
                    id=point_id(payload["track_id"]),
                    vector={"qwen3": vector(data, columns, index, path.name)},
                    payload=payload,
                )
            )
        client.upsert(collection_name=LYRIC_COLLECTION, points=points, wait=True)
        total += len(points)
        print(f"lyric_embeddings: uploaded {total:,} rows", flush=True)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--keep-songs",
        action="store_true",
        help="Keep the legacy songs collection instead of deleting it",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")
    client = QdrantClient(url=args.qdrant_url, timeout=300)
    if not args.keep_songs and client.collection_exists("songs"):
        client.delete_collection("songs")
        print("Deleted legacy 'songs' collection", flush=True)
    audio_total = ingest_audio(client, args.data_dir, args.batch_size)
    lyric_total = ingest_lyrics(client, args.data_dir, args.batch_size)
    print(
        f"Finished: {audio_total:,} audio rows and {lyric_total:,} lyric rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
