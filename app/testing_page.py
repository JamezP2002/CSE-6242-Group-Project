"""Run recommendation tests, collect ratings, and save their results."""

import streamlit as st
import json
from pathlib import Path

import pandas as pd

from streamlit_app import check_qdrant, random_songs, random_weights, similar_songs_page

RESULTS_PATH = Path("/app/testing_results/testing_results.csv")


def start_test_case() -> None:
    songs = random_songs()
    if songs.empty:
        st.error("Could not select random seeds.")
        return
    st.session_state.seeds = songs["point_id"].tolist()
    st.session_state.seed_labels = {
        row["point_id"]: f"{row['name']} — {row['artists']} ({row['year']})"
        for row in songs.to_dict("records")
    }
    st.session_state.testing_new_case = False


def save_testing() -> None:
    if not st.session_state.test_log:
        st.warning("Complete at least one test before saving.")
        return
    # Store structured test details as JSON columns in a portable CSV.
    rows = []
    for test in st.session_state.test_log:
        rows.append(
            {
                "test_number": test["test_number"],
                "timestamp_utc": test["timestamp_utc"],
                "weights": json.dumps(test["weights"]),
                "seed_ids": json.dumps(test["seed_ids"]),
                "seeds": json.dumps(test["seeds"]),
                "recommendations": json.dumps(test["recommendations"]),
                "accuracy": test["accuracy"],
            }
        )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    st.sidebar.success(f"Saved {len(rows)} tests.")


def load_testing() -> list[dict]:
    if not RESULTS_PATH.exists():
        return []
    try:
        # Restore the JSON columns so prior tests can be shown in the page.
        saved = pd.read_csv(RESULTS_PATH)
        return [
            {
                "test_number": int(row["test_number"]),
                "timestamp_utc": row["timestamp_utc"],
                "weights": json.loads(row["weights"]),
                "seed_ids": json.loads(row["seed_ids"]),
                "seeds": json.loads(row["seeds"]),
                "recommendations": json.loads(row["recommendations"]),
                "accuracy": int(row["accuracy"]),
            }
            for row in saved.to_dict("records")
        ]
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as ex:
        st.error(f"Could not load testing results from {RESULTS_PATH}: {ex}")
        return []


st.set_page_config(page_title="Testing | Beyond the Beat", layout="wide")
check_qdrant()

# Initialize the session state once so reruns keep the current test intact.
if "test_count" not in st.session_state:
    st.session_state.test_count = 0
if "test_feedback" not in st.session_state:
    st.session_state.test_feedback = []
if "test_log" not in st.session_state:
    st.session_state.test_log = load_testing()
    st.session_state.test_count = len(st.session_state.test_log)
if "test_weights" not in st.session_state:
    st.session_state.test_weights = random_weights()
if "testing_new_case" not in st.session_state:
    st.session_state.testing_new_case = True
if st.session_state.testing_new_case:
    start_test_case()

header, counter = st.columns([5, 1])
with header:
    st.title("Testing")
    st.caption("Try randomized recommendation weights and rate the results.")
with counter:
    st.metric("Tests completed", st.session_state.test_count)

with st.sidebar:
    st.button("Save testing", on_click=save_testing, use_container_width=True)
    if RESULTS_PATH.exists():
        st.caption(f"CSV: {RESULTS_PATH}")
        st.download_button(
            "Download testing CSV",
            data=RESULTS_PATH.read_bytes(),
            file_name="testing_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

similar_songs_page(
    weight_defaults=st.session_state.test_weights,
    widget_prefix="testing_",
    show_feedback=True,
    show_title=False,
)

if st.session_state.test_log:
    st.subheader("Testing log")
    st.dataframe(
        [
            {
                "Test": test["test_number"],
                "Accuracy": test["accuracy"],
                "Seeds": ", ".join(test["seeds"]),
                "Recommendations": len(test["recommendations"]),
            }
            for test in st.session_state.test_log
        ],
        hide_index=True,
        use_container_width=True,
    )
