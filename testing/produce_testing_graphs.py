import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# This is assuming testing results are stored in the testing_results directory
df = pd.read_csv("../testing_results/testing_results_chris_2026NOV20.csv")

weights = df["weights"].apply(json.loads).apply(pd.Series)   # embeddings: vggish, mert, qwen3
df = pd.concat([df, weights], axis=1)
df["accuracy"] = df["accuracy"].astype(float)

# Grab the artists used in each seed (order indpendent)
def seed_label(s):
    songs = sorted(json.loads(s))
    artists = [song.rsplit(" — ", 1)[1].split(" (")[0].split(",")[0] for song in songs]
    return " / ".join(artists)

df["seed_set"] = df["seeds"].apply(seed_label)

emb = ["vggish", "mert", "qwen3"]
seed_sets = df["seed_set"].unique()
colors = dict(zip(seed_sets, ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]))

rng = np.random.default_rng(0)
df["y_jitter"] = df["accuracy"] + rng.uniform(-0.12, 0.12, len(df))

# Scatterplots for ratings vs the weight of the embeddings
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

for ax, e in zip(axes, emb):
    for s in seed_sets:
        sub = df[df["seed_set"] == s]
        ax.scatter(sub[e], sub["y_jitter"], alpha=0.7, label=s, color=colors[s])
    m, b = np.polyfit(df[e], df["accuracy"], 1)        # overall trendline
    xs = np.linspace(df[e].min(), df[e].max(), 50)
    ax.plot(xs, m * xs + b, "k--", lw=1.5, label="overall trend")
    ax.set_title(f"{e} (slope = {m:+.2f})")
    ax.set_xlabel(f"{e} weight")
    
axes[0].set_ylabel("Self-assessed accuracy")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Embedding Weight vs Accuracy Rating", fontsize=14)
plt.tight_layout()
plt.savefig("fig1_weights_vs_rating.png", dpi=200)