"""Loads the song embeddings and the Spotify metadata into one Qdrant collection

Each song is one point in the ``songs`` collection. It has three named vectors (VGGish
and MERT for audio, qwen3 for lyrics) and its Spotify metadata as payload

The steps are in scripts/ingest/:
    metadata.py     Spotify metadata -> one payload per track
    vectors.py      embedding files -> aligned and standardized batches
    collection.py   Qdrant collection settings, indexes and uploads
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from qdrant_client import QdrantClient

from ingest import collection, metadata, vectors



# Input files. They are relative to --data-dir (data/ locally and /app/data in Docker)
METADATA_PATH = Path("spotify_with_lyrics.parquet")
# VGGish and MERT for audio and qwen3 for lyrics
EMBEDDING_PATHS = {
    "vggish": Path("embeddings/filtered_vggish_embeddings.parquet"),
    "mert": Path("embeddings/filtered_mert_embeddings.parquet"),
    "qwen3": Path("embeddings/filtered_qwen3_embeddings.parquet"),
}



def input_path(data_dir: Path, relative: Path) -> Path:
    path = data_dir/relative
    if path.is_file():
        return path

    root_path = data_dir / relative.name
    if root_path.is_file():
        return root_path

    raise FileNotFoundError(f"{path} not found. Take a look at README.md. The data layout")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--collection", default="songs")
    parser.add_argument("--limit", type=int, default=None, help="Only ingest the first N songs. Good for a quick test")
    parser.add_argument("--recreate", action="store_true", help="Delete the collection first and build it again from scratch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    #files
    paths = {name: input_path(args.data_dir, relative) for name, relative in EMBEDDING_PATHS.items()}  # embedding files
    metadata_path = input_path(args.data_dir, METADATA_PATH)  # spotify file
    
    for name, path in {**paths, "metadata": metadata_path}.items():  # shows what we are reading
        print(f"{name}: {path}", flush=True)

    meta = metadata.load_metadata(metadata_path)  # one row per track id
    print(f"Loaded metadata for {len(meta):,} tracks", flush=True)
    scalers = vectors.fit_scalers(paths, args.limit)  # mean/std for the audio vectors

    client = QdrantClient(url=args.qdrant_url, prefer_grpc=True, timeout=300)  # grpc is faster for uploads. Let us use this when using quadrant
    dimensions = {name:len(vectors.embedding_columns(path)) for name, path in paths.items()}  # vector size per embedding
    collection.create_collection(client, args.collection, dimensions, args.recreate)  # collection + payload indexes


    for batch in vectors.read_songs(paths, scalers, args.limit):  # one batch at a time
        payloads = metadata.build_payloads(meta, batch.ids)  # prepare metadata
        collection.upload(client, args.collection, batch.ids, batch.vectors, payloads)  # vectors + payloads/metadata into qdrant


    collection.build_search_index(client, args.collection) 

    print("Done :D, check http://localhost:6333/dashboard", flush=True)


if __name__ == "__main__":
    main()
