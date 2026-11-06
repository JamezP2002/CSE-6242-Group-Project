"""reads the embedding files together and standardizes the audio vectors"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import pyarrow.parquet as pq

# raw audio vectors are crowded so we standardize them per dimension...
# qwen3 is already unit length so we leave it as is (also, if we want to add text search this should make things easier)
STANDARDIZED = ("vggish", "mert")
BATCH_SIZE = 256 


class Batch(NamedTuple): # one batch of songs with all their vectors
    ids: list[str]
    vectors: dict[str, np.ndarray]


def embedding_columns(path:Path) -> list[str]:
    return [column for column in pq.read_schema(path).names if column.startswith("embedding_")] # embedding_0, embedding_1 ... already in order


def read_file(path: Path, batch_size: int = BATCH_SIZE, limit: int |None = None)-> Iterator[tuple[list[str], np.ndarray]]:
    columns = embedding_columns(path)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["id", *columns]):
        if limit is not None: # --limit
            if limit <= 0:
                return
            batch = batch.slice(0, limit)
            limit -= batch.num_rows

        matrix = np.column_stack([batch.column(i).to_numpy(zero_copy_only=False) for i in range(1, batch.num_columns)]) # embedding columns -> one matrix
        yield batch.column(0).to_pylist(), matrix.astype(np.float32, copy=False)


def fit_scalers(paths: dict[str, Path], limit: int | None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # mean and std per dimension for each audio embedding, over all the rows
    scalers = {}
    for name in STANDARDIZED:
        dims = len(embedding_columns(paths[name]))
        total, squares, count = np.zeros(dims), np.zeros(dims), 0
        for _,matrix in read_file(paths[name], batch_size=8192, limit=limit):
            values= matrix.astype(np.float64) # float64 so we can keep precision
            total += values.sum(axis=0)
            squares += (values**2).sum(axis=0)
            count += len(values)

        mean = total/count
        std = np.sqrt(np.maximum(squares/count-mean**2, 0.0))
        std[std < 1e-6] = 1.0 # dimensions that never change do not tell us anything so we just leave them centered at 0
        scalers[name] = (mean.astype(np.float32), std.astype(np.float32))
        print(f"{name}: computed mean and std over {count:,} rows", flush=True)
    return scalers


def read_songs(paths: dict[str, Path], scalers: dict[str, tuple[np.ndarray, np.ndarray]], limit: int | None) -> Iterator[Batch]:
    # all the embeddings for the same songs, one batch at a time. Standardized where needed
    names = list(paths)
    readers = [read_file(paths[name], limit=limit) for name in names]

    for chunks in zip(*readers, strict=True): # strict= True stops with an error if one file has fewer rows
        ids = chunks[0][0]
        vectors = {}
        for name, (chunk_ids, matrix) in zip(names, chunks):
            if chunk_ids != ids: # every file needs the same songs in the same order
                raise ValueError(f"{paths[name].name} is not in the same order as {paths[names[0]].name}. Around track {ids[0]}")
            if name in scalers:
                mean, std = scalers[name]
                matrix = (matrix-mean)/std
            vectors[name] = matrix
        yield Batch(ids, vectors)
