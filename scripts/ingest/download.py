from __future__ import annotations

import os
from pathlib import Path

import requests

# sample = 50k songs, full = all 422k songs
DATA_URL = os.getenv("DATA_URL", "https://storage.googleapis.com/beyond-the-beat-sample/v1")
MOODIFY = "moodify_lyrics.parquet"


def fetch(url: str, target: Path) -> None:
    print(f"downloading {url}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")



    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()



        with open(part, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)


    part.replace(target)


def download(size: str, files: list[Path], folder: Path) -> None:
    for relative in files:
        fetch(f"{DATA_URL}/{size}/{relative.as_posix()}", folder/relative)



def download_moodify(folder: Path) -> None:
    if not (folder/MOODIFY).is_file(): # only the first time
        fetch(f"{DATA_URL}/{MOODIFY}", folder/MOODIFY)
