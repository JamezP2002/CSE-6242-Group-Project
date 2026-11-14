import os

LRCLIB_BASE_URL = os.getenv("LRCLIB_BASE_URL", "https://lrclib.net/api")
USER_AGENT = os.getenv("LRCLIB_USER_AGENT", "CSE6242-GroupProject-LyricsFetcher/0.1 (https://github.com/JamezP2002/CSE-6242-Group-Project)",)
REQUEST_TIMEOUT_SEC = 10
MAX_RETRIES = 3