from __future__ import annotations

import os
from pathlib import Path

import requests

# sample = 50k songs, full = all 422k songs
DATA_URL = os.getenv("DATA_URL", "https://storage.googleapis.com/beyond-the-beat-sample/v1")


def download(size: str, files: list[Path], folder: Path) -> None:
    for relative in files:
        url = f"{DATA_URL}/{size}/{relative.as_posix()}"
        print(f"downloading {url}", flush=True)
        target = folder/relative
        target.parent.mkdir(parents=True, exist_ok=True)

        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            
            with open(target, "wb") as file:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    file.write(chunk)
