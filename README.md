# Beyond the Beat

**A data science project exploring music recommendation through lyrics, mood, and audio features.**

The main work is data preparation, exploratory analysis, feature engineering, controlled recommendation experiments, and rigorous evaluation. A simple **Streamlit frontend** is the default way to demonstrate and inspect the resulting model.

[Data science project board](https://github.com/users/JamezP2002/projects/5) · [Milestones](https://github.com/JamezP2002/CSE-6242-Group-Project/milestones) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md) · [Architecture](docs/ARCHITECTURE.md)

> **Status:** planning and documentation. The runtime pipeline and Streamlit demo have not been implemented.

## Research question

Does combining lyrical meaning with available audio attributes improve the relevance and mood alignment of song recommendations compared with lyric-only, audio-only, and random baselines?

We will measure the answer through reproducible experiments, ablations, error analysis, and a small independent rating study. Embedding similarity alone does not establish recommendation quality.

## Data science workflow

```mermaid
flowchart LR
    Data["Song metadata and matched lyrics"] --> EDA["EDA and data quality audit"]
    EDA --> Split["Frozen evaluation protocol and splits"]
    Split --> Features["Feature preparation and lyric embeddings"]
    Features --> Experiments["Baseline and hybrid experiments"]
    Experiments --> Evaluation["Held-out evaluation and error analysis"]
    Evaluation --> Artifacts["Selected config and saved artifacts"]
    Artifacts --> Demo["Thin Streamlit demo"]
```

Learned preprocessing and tuning use the appropriate training/validation partitions. The demo loads the selected artifacts and calls the same local recommendation function used by evaluation scripts.

## Practical implementation

- **Analysis:** Python, pandas/NumPy, notebooks, and reusable preprocessing/evaluation modules.
- **Modeling:** pretrained Sentence Transformers embeddings, scaled audio features, exact cosine retrieval, and validation-tuned hybrid scores.
- **Evidence:** versioned configs and seeds, baseline comparisons, ablation tables, quality/coverage metrics, and failure-case analysis.
- **Demo:** one lightweight Streamlit entrypoint with song/mood controls, a results table, and a few Plotly explanation views.

Data ingestion, feature fitting, model experiments, and evaluation run offline. UI callbacks use saved artifacts. The initial design fits in one Python environment with direct function calls.

Qdrant, local LLM summaries, and reranking are conditional experiments or scaling options. A separate API server, custom web frontend, streaming, and cloud deployment are outside the MVP. Verify data provenance and permitted uses before processing; see the [architecture decisions](docs/ARCHITECTURE.md#data-and-model-decisions).

## Working plan

The board contains **20 tasks across five milestones**: data/EDA, baselines, hybrid experiments, evaluation with a Streamlit demo, and a reproducible research package.

| View | Use |
|---|---|
| **Roadmap** | Research and implementation windows grouped by milestone |
| **Milestones & tasks** | Chronological phases, priorities, workstreams, and target dates |
| **Board** | Todo → In Progress → In Review → Done, with a separate Blocked state |

P0 identifies critical research/pipeline work, P1 supports the investigation and demo, and P2 is conditional experimentation. Issues contain acceptance criteria and dependencies. Owners and completion status require team evidence.

Start with [data access](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/17), [EDA](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/3), the [research environment](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/18), and the [workflow/artifact design](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/24).
