import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


PLACEHOLDER = re.compile(
    r"instrumental(?:\s+(?:track|song|version|only))?|no lyrics(?: available| found)?|"
    r"lyrics (?:not found|unavailable)|n/?a|nan|none|null|unknown|not available",
    re.IGNORECASE,
)

SECTION = re.compile(
    r"(?:instrumental(?:\s+(?:break|intro|outro|solo|interlude|version|only))?|"
    r"intro|outro|interlude|solo|verse|chorus|bridge|pre[- ]chorus|post[- ]chorus)"
    r"(?:\s*\d+)?",
    re.IGNORECASE,
)

CREDIT = re.compile(
    r"(?:music|lyrics|words)(?:\s+(?:and\s+(?:music|lyrics|words)\s+)?(?:by\b|traditional\b)|\s*:)|"
    r"(?:written|composed|arranged|produced|published)\s+by\b|copyright\b|"
    r"(?:originally (?:written|recorded|appears)|taken from|from the album|"
    r"all rights reserved|bonus track|field recording|song from)\b|"
    r".*\bcover\s*version$",
    re.IGNORECASE,
)

MISSING_LYRICS = re.compile(
    r"(?:there (?:are no|aren't any|are not any) lyrics\b|"
    r"this (?:song|track) (?:has|contains) no (?:lyrics|words)\b|"
    r"(?:sorry[, ]+)?no lyrics(?:[, .!]|$)|"
    r"(?:this (?:song|track) is|it['’]s|this is) (?:an? )?instrumental\b)",
    re.IGNORECASE,
)


def normalize(text):
    return ''.join(
        char for char in text.casefold().strip()
        if not unicodedata.category(char).startswith(('P', 'S'))
    ).strip()


def has_lyrics(row):
    text = row['lyrics'].replace('\\r\\n', '\n').replace('\\n', '\n').strip()
    if not text or not any(char.isalpha() for char in text):
        return False
    if PLACEHOLDER.fullmatch(text.strip('[]() .!*-_\n\r\t')):
        return False

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if MISSING_LYRICS.match(lines[0].strip('[]() .!*-_')):
        return False

    content = []
    has_instrumental = False
    has_metadata = False
    for line in lines:
        label = line.strip('[]() .!*-_~<>♪♫\t')
        if SECTION.fullmatch(label):
            has_instrumental |= label.casefold().startswith('instrumental')
            continue
        if CREDIT.match(label) or label.casefold() == 'miscellaneous':
            has_metadata = True
            continue
        if not any(char.isalpha() for char in label):
            continue
        content.append(line)

    if not content:
        return False
    if has_instrumental or has_metadata:
        metadata = {normalize(row.get('name', '')), normalize(row.get('album_name', ''))}
        try:
            artists = json.loads(row.get('artists', row.get('artist', '[]')))
        except (ValueError, TypeError):
            artists = []
        if isinstance(artists, list):
            metadata.update(normalize(artist) for artist in artists if isinstance(artist, str))
        metadata_lines = {normalize(line) for line in content if normalize(line) in metadata}
        if len(metadata_lines) > 1:
            content = [line for line in content if normalize(line) not in metadata]
    return bool(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path, help="Original songs.csv from the downloaded dataset")
    parser.add_argument("output_folder", type=Path, nargs="?", default=DATA_DIR)
    args = parser.parse_args()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    paths = [args.output_folder / name for name in
             ("songs_cleaned.csv", "cleaned_lyrics.csv")]
    if args.input_csv.resolve() in [path.resolve() for path in paths]:
        parser.error("Choose an output folder that will not overwrite the input CSV.")

    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10

    seen = set()
    total = duplicates = missing = kept = 0
    with args.input_csv.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"id", "name", "artists", "lyrics"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("Input CSV must contain id, name, artists, and lyrics.")
        with paths[0].open("w", newline="", encoding="utf-8") as metadata, \
             paths[1].open("w", newline="", encoding="utf-8") as lyrics:
            a, b = csv.writer(metadata), csv.writer(lyrics)
            a.writerow(["id", "name", "artist"])
            b.writerow(["id", "name", "artist", "lyrics"])
            for row in reader:
                total += 1
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed input record {total}")
                key = (row["name"], row["artists"])
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                if not has_lyrics(row):
                    missing += 1
                    continue
                values = [row["id"], row["name"], row["artists"]]
                a.writerow(values)
                b.writerow(values + [row["lyrics"]])
                kept += 1
    print(f"Original songs: {total:,}")
    print(f"Duplicates removed: {duplicates:,}")
    print(f"Songs without usable lyrics removed: {missing:,}")
    print(f"Songs remaining in each CSV: {kept:,}")
    for path in paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
