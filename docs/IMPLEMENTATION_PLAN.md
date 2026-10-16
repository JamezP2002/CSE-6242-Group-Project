# Data science implementation plan

The primary deliverable is a reproducible investigation and evaluated song recommender. A simple Streamlit demo makes the model inspectable. Dates are internal targets adapted from the supplied development timeline.

[Project](https://github.com/users/JamezP2002/projects/5) · [Milestones](https://github.com/JamezP2002/CSE-6242-Group-Project/milestones) · [Architecture](ARCHITECTURE.md)

## Build sequence

| Phase | Target | Main work | Exit evidence |
|---|---|---|---|
| **01 · Data foundation & EDA** | Oct 28, 2026 | Data access, matching audit, quality/coverage profiling, exploratory plots, reproducible environment and artifact boundaries. | EDA notebook, figures, sample catalog, data manifest and documented research workflow. |
| **02 · Baseline experiments** | Nov 6, 2026 | Clean joins, frozen evaluation protocol, lyric/audio/random baselines and a shared local recommendation function. | Reproducible baseline metrics and verified filters/exclusions under one protocol. |
| **03 · Hybrid modeling & ablations** | Nov 25, 2026 | Hybrid weight/feature experiments, chunking and missing-data comparisons, diversity checks and runtime measurements. | Versioned experiment results, ablation tables and a selected configuration. |
| **04 · Evaluation & Streamlit demo** | Dec 2, 2026 | Held-out comparisons, a small independent rating study, error analysis, and a thin artifact-backed demo. | Evaluation tables/figures plus verified song/mood flows and explanation plots. |
| **05 · Reproducible research package** | Dec 4, 2026 | Package pipeline/experiment commands, configs, seeds, manifests, selected artifacts, results and the demo entrypoint. | A clean-environment run reproduces the investigation and launches the demo. |

```mermaid
gantt
    title Data science roadmap with a lightweight demo
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Data science
    Data audit and EDA          :data, 2026-10-14, 2026-10-28
    Cleaning and features       :clean, 2026-10-21, 2026-11-06
    Baseline experiments        :base, 2026-10-28, 2026-11-06
    Hybrid experiments          :hybrid, 2026-11-04, 2026-11-25
    Evaluation and error analysis :eval, 2026-11-11, 2026-12-02
    section Reproducibility
    Research package            :package, 2026-11-18, 2026-12-04
    section Lightweight frontend
    Streamlit demonstration     :demo, 2026-11-11, 2026-12-02
```

Exploration and fixture-backed demo work can proceed in parallel. Dependents require upstream evidence before completion; UI work should not delay establishing the baselines and evaluation protocol.

## First research slice

1. **Inspect a small, permitted catalog.** Audit schema, joins, missingness and coverage; save EDA figures that justify preprocessing and supported input scope.
2. **Freeze the comparison design.** Define query/candidate sets, labels, splits and metrics before tuning. Distinguish retrieval within a known catalog from generalization to unseen songs.
3. **Build reproducible features and baselines.** Generate pinned lyric embeddings, fit audio transforms on the correct partition, save aligned arrays, and compare lyric/audio/random retrieval with fixed seeds.
4. **Run controlled hybrid experiments.** Tune on validation data, ablate relevant choices, analyze failures, then freeze the selected configuration for held-out evaluation.
5. **Demonstrate the selected model.** Load saved artifacts in Streamlit and call the existing Python recommender. Add a results table and compact Plotly explanations; avoid implementing model logic in the frontend.

## Proposed repository structure

```text
notebooks/              # EDA, experiment exploration and error analysis
src/beyond_the_beat/
  data/                 # matching, validation and repeatable preprocessing
  features/             # lyric encoding and fitted audio transformations
  retrieval/            # exact local search and metadata filters
  ranking/              # hybrid scoring, exclusions and fallback policies
  evaluation/           # frozen queries, baselines, metrics and analysis
configs/                # versioned data/model/experiment settings and seeds
app.py                  # thin Streamlit entrypoint importing shared modules
artifacts/              # generated manifests/features/configs; sharing policy applies
results/                # generated metric tables and figures
tests/                  # data, ranking and a few demo checks
```

These paths are proposed, not scaffolded. Track code and lightweight experiment specifications; share generated data/model artifacts only as their source conditions and size allow.

## Definition of completion

- One documented environment reproduces data preparation, feature generation and the recorded experiments with pinned configurations/seeds.
- Metrics, ablation tables and error analysis support the modeling conclusions, with sample sizes, uncertainty and limitations.
- The Streamlit demo loads the selected artifacts, reuses the evaluation recommender and handles expected missing/empty inputs.
- Focused checks cover data alignment, filtering, seed exclusion, deduplication and essential demo behavior. CI remains lightweight.
- Additional models, databases or infrastructure require evidence of a useful gain or a measured scaling need.
