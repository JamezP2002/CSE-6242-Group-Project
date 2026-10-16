# Beyond the Beat

**Song discovery through lyrical meaning, mood, and audio features.**

A planned content-based recommender that finds related songs without relying on listening history. The repository covers the data pipeline, recommendation algorithm, application, and evaluation.

[Development project](https://github.com/users/JamezP2002/projects/5) · [Milestones](https://github.com/JamezP2002/CSE-6242-Group-Project/milestones) · [Implementation plan](docs/IMPLEMENTATION_PLAN.md) · [Architecture](docs/ARCHITECTURE.md)

> **Status:** development planning. Runtime code, installation commands, and measured results will be added as implementation lands.

## What we are building

- **Song discovery:** start from one or more songs, or choose a fixed mood.
- **Hybrid recommendations:** combine lyrical similarity with available audio attributes.
- **Useful controls:** filter by supported metadata such as genre, year, and energy.
- **Explainable results:** compare lyrical themes and audio features through linked visualizations.
- **Measurable quality:** compare lyric-only, audio-only, random, and hybrid recommendations.

## System at a glance

```mermaid
flowchart LR
    Catalog["Permitted song metadata"] --> Clean["Match, clean and validate"]
    Lyrics["LRCLIB lyrics"] --> Clean
    Clean --> Features["Lyric embeddings and audio features"]
    Features --> Index["Retrieval index"]
    Input["Seed songs or fixed mood"] --> Query["Query builder and filters"]
    Query --> Index
    Index --> Rank["Hybrid ranking"]
    Rank --> App["Results and linked explanations"]
    Rank --> Eval["Offline evaluation and user ratings"]
```

## Implementation direction

Start with **Python**, a **pretrained Sentence Transformers encoder**, local tabular data, and **exact cosine retrieval**. A **Streamlit + Plotly** interface is the proposed first application. Keep preprocessing, retrieval, ranking, evaluation, and UI modules separate so these choices can change independently.

Qdrant, locally generated song summaries, and reranking are conditional upgrades: adopt them when benchmarks show a useful gain. Streaming, playlist export, and public hosting are outside the initial implementation.

Data access and permitted uses must be confirmed before ingestion. The prototype should use verified catalog features rather than depend on live Spotify audio-feature access. See the [data and model decisions](docs/ARCHITECTURE.md#data-and-model-decisions).

## Development workflow

The [project board](https://github.com/users/JamezP2002/projects/5) contains **20 technical issues across five milestones**, with acceptance criteria, dates, research references, and native dependencies.

| View | Purpose |
|---|---|
| **Roadmap** | Development windows grouped by milestone |
| **Milestones & tasks** | Chronological phases, priorities, and target dates |
| **Board** | Todo → In Progress → In Review → Done, with a separate Blocked state |

**P0** marks critical-path work, **P1** supports the core implementation, and **P2** marks conditional experiments. Workstream colors separate data, baselines, models, engineering, application/evaluation, and architecture. Task owners should be confirmed before work starts.

A task is done when its acceptance criteria have implementation or evaluation evidence. Research suggestions are hypotheses to test; similarity scores are not accuracy measurements.

## Where to start

1. [Confirm usable data and permitted transformations](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/17).
2. [Record the technical architecture decisions](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/24) and [prepare the environment](https://github.com/JamezP2002/CSE-6242-Group-Project/issues/18).
3. Follow the [implementation sequence](docs/IMPLEMENTATION_PLAN.md), starting with a small end-to-end baseline before scaling the catalog.
