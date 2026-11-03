"""collection settings, payload indexes and uploads"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PayloadSchemaType,
    PointStruct,
    ScalarQuantization,
    ScalarQuantizationConfig,
    ScalarType,
    TextIndexParams,
    TokenizerType,
    VectorParams,
)

HNSW_M = 16

# metaadata fields
PAYLOAD_INDEXES = {
    "track_id": PayloadSchemaType.KEYWORD,
    "song_key": PayloadSchemaType.KEYWORD,
    "first_artist": PayloadSchemaType.KEYWORD,
    "genre": PayloadSchemaType.KEYWORD,
    "year": PayloadSchemaType.INTEGER,
    "popularity": PayloadSchemaType.FLOAT,
    "energy": PayloadSchemaType.FLOAT,
    "valence": PayloadSchemaType.FLOAT,
    "danceability": PayloadSchemaType.FLOAT,
    "acousticness": PayloadSchemaType.FLOAT,


    # a way to search by song or artist
    "search_text": TextIndexParams(
        type="text",
        tokenizer=TokenizerType.PREFIX,
        min_token_len=2,
        max_token_len=20,
        lowercase=True,
        ascii_folding=True)
        }


def point_id(track_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"track:{track_id}")) # we need to transfrom the trackid into this format for quadrant to use 


def create_collection(client: QdrantClient, collection: str, dimensions:dict[str, int], recreate: bool) -> None:

    if recreate and client.collection_exists(collection): # adding recreate functionality in case we want to play with inputs...
        client.delete_collection(collection)
        print(f"Deleted the old {collection!r} collection", flush=True)

    if client.collection_exists(collection):
        client.update_collection(collection, hnsw_config=HnswConfigDiff(m=0))
    else:
        client.create_collection(
            collection_name=collection,

            vectors_config={name: VectorParams(size=dimension, distance=Distance.COSINE, on_disk=True) for name, dimension in dimensions.items()},
            
            # full vectors stay on disk but we use an int8 copy  which stays in the RAM for searching
            quantization_config=ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99,always_ram=True)),
            on_disk_payload=True,
 
            hnsw_config=HnswConfigDiff(m=0),
            )

    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(collection, field_name=field, field_schema=schema, wait=True)


def upload(client: QdrantClient, collection: str, ids: list[str], vectors: dict[str, np.ndarray], payloads: list[dict[str, Any]]) -> None:
    points = [
        PointStruct(
            id=point_id(track_id),
            vector={name:matrix[index].tolist() for name, matrix in vectors.items()},
            payload=payload
            )
        for index, (track_id, payload) in enumerate(zip(ids, payloads))
        ]
    client.upsert(collection_name=collection, points=points, wait=True)


def build_search_index(client: QdrantClient,collection: str) -> None:
    """Turns the graph building back on. Qdrant builds the HNSW index in the background"""
    client.update_collection(collection, hnsw_config=HnswConfigDiff(m=HNSW_M))
