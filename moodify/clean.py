import re
import unicodedata

import pandas as pd

LABEL_NAMES = {0: "sad", 1: "happy", 2: "energetic", 3: "calm"}

UNIT_FEATURES = ["danceability", "energy", "speechiness", "acousticness",
                 "instrumentalness", "liveness", "valence"]
AUDIO_FEATURES = ["duration_ms"] + UNIT_FEATURES + ["loudness", "tempo", "spec_rate"]

TRACK_ID = re.compile(r"(?:spotify:track:|open\.spotify\.com/track/)([A-Za-z0-9]{22})")

VERSION_WORDS = (
    r"remaster(?:ed)?|live|acoustic|remix(?:ed)?|mix|edit|version|demo|mono|stereo|"
    r"instrumental|deluxe|radio|extended|re-?recorded|unplugged|karaoke|bonus|"
    r"anniversary|session|feat\.?|ft\.?|featuring|with|from|"
    r"explicit|reprise|rework|cover|vip|sped up|slowed|reverb|bootleg|dub"
)
_VERSION_BRACKET = re.compile(r"\s*[\(\[][^\)\]]*\b(?:" + VERSION_WORDS + r")\b[^\)\]]*[\)\]]", re.I)
_DASH_SUFFIX = re.compile(r"\s+[-–—]\s+.*\b(?:" + VERSION_WORDS + r"|\d{4})\b.*$", re.I)
_FEAT_TAIL = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.I)
_NON_ALNUM = re.compile(r"[^\w ]+|_")
_SPACES = re.compile(r"\s+")


def normalize_columns(df):
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")].copy()
    cols = (df.columns.str.strip().str.lower()
            .str.replace(r"\s*\(ms\)", "_ms", regex=True)
            .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_"))
    df.columns = cols
    if "duration" in df.columns and "duration_ms" not in df.columns:
        df = df.rename(columns={"duration": "duration_ms"})
    if "labels" in df.columns:
        df = df.rename(columns={"labels": "label"})
    return df


def extract_track_id(uri):
    if not isinstance(uri, str):
        return None
    m = TRACK_ID.search(uri.strip())
    return m.group(1) if m else None


def clean_base(df, report):
    report["raw_rows"] = len(df)
    df = normalize_columns(df)

    df["track_id"] = df["uri"].map(extract_track_id)
    df["uri"] = "spotify:track:" + df["track_id"]
    report["bad_uri"] = int(df["track_id"].isna().sum())
    df = df.dropna(subset=["track_id"])

    feats = [c for c in AUDIO_FEATURES if c in df.columns]
    df[feats + ["label"]] = df[feats + ["label"]].apply(pd.to_numeric, errors="coerce")
    report["missing_values"] = int(df[feats + ["label"]].isna().any(axis=1).sum())
    df = df.dropna(subset=feats + ["label"])

    ok = df["label"].isin(LABEL_NAMES.keys())
    for c in UNIT_FEATURES:
        if c in df.columns:
            ok &= df[c].between(0, 1)
    ok &= (df["duration_ms"] > 0) & (df["tempo"] > 0) & (df["loudness"] <= 5)
    report["out_of_range"] = int((~ok).sum())
    df = df[ok]

    before = len(df)
    df = df.drop_duplicates(subset=["track_id"] + feats + ["label"])
    report["exact_duplicates"] = before - len(df)

    label_counts = df.groupby("track_id")["label"].nunique()
    conflicts = label_counts.index[label_counts > 1]
    report["uri_label_conflicts"] = len(conflicts)
    if len(conflicts):
        modes = df[df["track_id"].isin(conflicts)].groupby("track_id")["label"].agg(lambda s: s.mode().iloc[0])
        df.loc[df["track_id"].isin(conflicts), "label"] = df["track_id"].map(modes)
    before = len(df)
    df = df.sort_values("track_id", kind="stable").drop_duplicates("track_id")
    report["duplicate_uris"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=feats)
    report["same_audio_different_uri"] = before - len(df)

    df["label"] = df["label"].astype(int)
    df["mood"] = df["label"].map(LABEL_NAMES)
    df["likely_spoken_word"] = df["speechiness"] > 0.66
    report["after_base_clean"] = len(df)
    return df.reset_index(drop=True)


def _ascii_fold(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def base_title(title):
    if not isinstance(title, str):
        return ""
    t = _DASH_SUFFIX.sub("", title)
    t = _VERSION_BRACKET.sub("", t)
    t = _FEAT_TAIL.sub("", t)
    return _SPACES.sub(" ", t).strip() or title.strip()


def match_key(text):
    t = _ascii_fold(str(text)).lower().replace("&", " and ")
    t = _NON_ALNUM.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def collapse_versions(df, report):
    df = df.copy()
    df["base_title"] = df["track_name"].map(base_title)
    df["is_variant"] = df["base_title"].str.strip() != df["track_name"].str.strip()
    df["_key"] = df["primary_artist"].map(match_key) + "||" + df["base_title"].map(match_key)

    year = pd.to_numeric(df["release_date"].astype(str).str[:4], errors="coerce")
    df["release_year"] = year.astype("Int64")
    df["_year"] = year.fillna(9999)
    df["_has_feat"] = df["track_name"].str.contains(r"\b(?:feat|ft)\.?\s", case=False, regex=True)

    df = df.sort_values(["_key", "is_variant", "_year", "_has_feat", "track_id"], kind="stable")
    df["n_versions"] = df.groupby("_key")["track_id"].transform("size")
    df["version_ids"] = df.groupby("_key")["track_id"].transform(lambda s: ",".join(s))

    before = len(df)
    df = df.drop_duplicates("_key", keep="first")
    report["alternate_versions_removed"] = before - len(df)
    report["after_version_collapse"] = len(df)
    return df.drop(columns=["_key", "_year", "_has_feat"]).reset_index(drop=True)
