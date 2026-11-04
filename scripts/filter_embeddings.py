import argparse
import csv
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"


def convert(source, rows, output_folder, batch_size):
    ids = [row['id'] for row in rows]
    with np.load(source, allow_pickle=False) as archive:
        source_ids = archive['id']
    if source_ids.ndim != 1:
        raise ValueError(f'{source.name}: expected a one-dimensional id array')
    positions = {str(value): i for i, value in enumerate(source_ids)}
    if len(positions) != len(source_ids):
        raise ValueError(f'{source.name}: duplicate IDs in NPZ')
    missing = [song_id for song_id in ids if song_id not in positions]
    if missing:
        raise ValueError(f'{source.name}: missing {len(missing):,} cleaned song IDs')
    selected = np.array([positions[song_id] for song_id in ids], dtype=np.int64)
    destination = output_folder / f'filtered_{source.stem}.parquet'

    with tempfile.TemporaryDirectory(dir=output_folder) as temporary:
        temporary = Path(temporary)
        features_path = temporary / 'features.npy'
        with zipfile.ZipFile(source) as archive:
            with archive.open('features.npy') as src, features_path.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        features = np.load(features_path, mmap_mode='r', allow_pickle=False)
        try:
            if features.ndim != 2 or len(features) != len(source_ids):
                raise ValueError(f'{source.name}: features and IDs do not align')
            dimensions = features.shape[1]
            value_type = pa.from_numpy_dtype(features.dtype)
            schema = pa.schema(
                [('id', pa.string()), ('name', pa.string()), ('artist', pa.string())]
                + [(f'embedding_{i}', value_type) for i in range(dimensions)]
            )
            staged = temporary / 'result.parquet'
            with pq.ParquetWriter(staged, schema, compression='zstd', use_dictionary=False) as writer:
                for start in range(0, len(rows), batch_size):
                    end = min(start + batch_size, len(rows))
                    values = features[selected[start:end]]
                    arrays = [
                        pa.array([row[column] for row in rows[start:end]], type=pa.string())
                        for column in ['id', 'name', 'artist']
                    ]
                    arrays += [pa.array(values[:, i], type=value_type) for i in range(dimensions)]
                    writer.write_table(pa.Table.from_arrays(arrays, schema=schema), row_group_size=batch_size)
            if pq.read_metadata(staged).num_rows != len(rows):
                raise ValueError(f'{source.name}: unexpected output row count')
            staged.replace(destination)
        finally:
            features._mmap.close()
    print(f'{destination.name}: {len(rows):,} songs, {dimensions} embedding columns', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('npz_folder', type=Path, help='Folder containing the original embedding NPZ files')
    parser.add_argument('cleaned_csv', type=Path, nargs='?', default=DATA_DIR / 'songs_cleaned.csv')
    parser.add_argument('output_folder', type=Path, nargs='?', default=EMBEDDINGS_DIR)
    parser.add_argument('--batch-size', type=int, default=8192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10
    with args.cleaned_csv.open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        if not {'id', 'name', 'artist'}.issubset(reader.fieldnames or []):
            parser.error('Cleaned CSV must contain id, name, and artist columns')
        rows = [{column: row[column] for column in ['id', 'name', 'artist']} for row in reader]
    if any(value is None for row in rows for value in row.values()):
        parser.error('Cleaned CSV contains incomplete rows')
    ids = [row['id'] for row in rows]
    if any(not song_id for song_id in ids) or len(ids) != len(set(ids)):
        parser.error('Cleaned CSV must contain nonempty, unique IDs')
    sources = sorted(args.npz_folder.glob('*.npz'))
    if not sources:
        parser.error('No NPZ files found in the input folder')
    args.output_folder.mkdir(parents=True, exist_ok=True)
    for source in sources:
        convert(source, rows, args.output_folder, args.batch_size)


if __name__ == '__main__':
    main()
