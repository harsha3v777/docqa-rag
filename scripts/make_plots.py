"""
make_plots.py - report figures and tables for the docqa-arena sweep results.

Reads every eval/results/<slug>/summary.json and writes figures and CSV tables
to report_figures/. Run from the project root:

    python scripts/make_plots.py

Needs: pandas, matplotlib (numpy comes with pandas).

Notes for the report
- Latencies come from the author's Kaggle T4 run, not from a laptop.
- 31 questions: one question moves MRR by about 0.016 and correctness by 0.032.
- Wilson intervals (Figure 6) use correct_count / faithful_count from summary.json.
"""
import glob
import json
import math
import os

import matplotlib

matplotlib.use("Agg")  # headless: works inside Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join("eval", "results")
OUT = "report_figures"
DPI = 200
os.makedirs(OUT, exist_ok=True)

RETRIEVER_COLORS = {"bm25": "#1f77b4", "hybrid": "#ff7f0e", "vector": "#2ca02c"}
RERANK_MARKERS = {"none": "o", "cross-encoder": "s"}


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*", "summary.json"))):
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        c = s.get("config", {}) or {}
        r = s.get("retrieval", {}) or {}
        g = s.get("generation", {}) or {}
        n = num(s.get("total_examples"))
        corr = g.get("correct_count")
        faith = g.get("faithful_count")
        if corr is None and not np.isnan(num(g.get("correctness"))):
            corr = round(num(g.get("correctness")) * n)
        if faith is None and not np.isnan(num(g.get("faithfulness"))):
            faith = round(num(g.get("faithfulness")) * n)
        rows.append(
            {
                "slug": c.get("slug", os.path.basename(os.path.dirname(path))),
                "chunker": c.get("chunker"),
                "retriever": c.get("retriever"),
                "reranker": "cross-encoder" if c.get("reranker") else "none",
                "n": n,
                "mrr": num(r.get("mrr")),
                "ndcg": num(r.get("ndcg_at_k")),
                "recall": num(r.get("recall_at_k")),
                "hit": num(r.get("hit_at_k")),
                "precision": num(r.get("precision_at_k")),
                "retr_ms": num(r.get("retrieval_latency_ms_mean")),
                "retr_p95": num(r.get("retrieval_latency_ms_p95")),
                "rerank_ms": num(r.get("rerank_latency_ms_mean")),
                "rerank_p95": num(r.get("rerank_latency_ms_p95")),
                "correctness": num(g.get("correctness")),
                "faithfulness": num(g.get("faithfulness")),
                "correct_count": num(corr),
                "faithful_count": num(faith),
                "prompt_tokens": num(g.get("prompt_tokens_mean")),
                "completion_tokens": num(g.get("completion_tokens_mean")),
                "gen_ms": num(g.get("latency_ms_mean")),
            }
        )
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    if not n or np.isnan(k) or np.isnan(n):
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


df = load_rows()
if df.empty:
    raise SystemExit(f"No summary.json files found under {ROOT}")

df = df.sort_values("mrr", ascending=False).reset_index(drop=True)
df["id"] = np.arange(1, len(df) + 1)
df["ret_total_ms"] = df["retr_ms"].fillna(0) + df["rerank_ms"].fillna(0)

lo_hi = df.apply(lambda r: wilson(r["correct_count"], r["n"]), axis=1)
df["corr_lo"] = [t[0] for t in lo_hi]
df["corr_hi"] = [t[1] for t in lo_hi]
lo_hi = df.apply(lambda r: wilson(r["faithful_count"], r["n"]), axis=1)
df["faith_lo"] = [t[0] for t in lo_hi]
df["faith_hi"] = [t[1] for t in lo_hi]

# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
cols = [
    "id", "slug", "chunker", "retriever", "reranker", "mrr", "ndcg", "recall",
    "precision", "ret_total_ms", "correctness", "faithfulness",
]
df[cols].to_csv(os.path.join(OUT, "leaderboard.csv"), index=False)
df[["id", "slug"]].to_csv(os.path.join(OUT, "config_key.csv"), index=False)

pair = df.pivot_table(index=["chunker", "retriever"], columns="reranker", values="mrr")
for col in ("none", "cross-encoder"):
    if col not in pair.columns:
        pair[col] = np.nan
pair["gain"] = pair["cross-encoder"] - pair["none"]
pair = pair.reset_index()
pair.to_csv(os.path.join(OUT, "reranker_gain.csv"), index=False)

factor_rows = []
for factor in ("chunker", "retriever", "reranker"):
    g = df.groupby(factor)[["mrr", "ndcg", "recall", "correctness", "faithfulness", "ret_total_ms"]].mean()
    g.insert(0, "factor", factor)
    g.insert(1, "level", g.index)
    factor_rows.append(g.reset_index(drop=True))
pd.concat(factor_rows).to_csv(os.path.join(OUT, "summary_by_factor.csv"), index=False)

print(df[cols].round(3).to_string(index=False))
print(f"\n{len(df)} configurations loaded")
print("\nReranker gain in MRR (cross-encoder minus none):")
print(pair.round(3).to_string(index=False))
print("\nFigures:")

# --------------------------------------------------------------------------
# Fig 1: MRR and nDCG for every configuration
# --------------------------------------------------------------------------
d = df.sort_values("mrr")
fig, ax = plt.subplots(figsize=(9, 7))
y = np.arange(len(d))
ax.barh(y + 0.2, d["mrr"], height=0.4, label="MRR")
ax.barh(y - 0.2, d["ndcg"], height=0.4, label="nDCG@5")
ax.set_yticks(y)
ax.set_yticklabels(d["slug"], fontsize=8)
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("Score (axis starts at 0.7)")
ax.set_title("Retrieval quality by configuration")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "fig01_retrieval_quality.png")

# --------------------------------------------------------------------------
# Fig 2: reranker off vs on (grouped bars)
# --------------------------------------------------------------------------
p = pair.copy()
p["label"] = p["chunker"] + "\n" + p["retriever"]
x = np.arange(len(p))
w = 0.38
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w / 2, p["none"].fillna(0), w, label="no reranker", color="#ff7f0e")
ax.bar(x + w / 2, p["cross-encoder"].fillna(0), w, label="cross-encoder", color="#1f77b4")
for i, row in p.iterrows():
    for off, key in ((-w / 2, "none"), (w / 2, "cross-encoder")):
        if np.isnan(row[key]):
            ax.text(i + off, 0.71, "no run", rotation=90, ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(p["label"], fontsize=8)
ax.set_ylabel("MRR")
ax.set_ylim(0.7, 1.0)
ax.set_title("Reranker off vs on (axis starts at 0.7)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "fig02_reranker_effect.png")

# --------------------------------------------------------------------------
# Fig 3: MRR gain from the reranker
# --------------------------------------------------------------------------
g = p.sort_values("gain", ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
yy = np.arange(len(g))
vals = g["gain"].fillna(0)
ax.barh(yy, vals, color="#4c72b0")
for i, (_, row) in enumerate(g.iterrows()):
    if np.isnan(row["gain"]):
        ax.text(0.002, i, "n/a (missing run)", va="center", fontsize=8)
    else:
        ax.text(row["gain"] + 0.002, i, f"{row['gain']:+.3f}", va="center", fontsize=8)
ax.set_yticks(yy)
ax.set_yticklabels(g["chunker"] + " / " + g["retriever"], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("MRR gain from the cross-encoder")
ax.set_title("What the reranker adds, per chunker and retriever")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "fig03_reranker_gain.png")

# --------------------------------------------------------------------------
# Fig 4: quality vs latency with Pareto frontier
# --------------------------------------------------------------------------
plot_df = df.copy()
plot_df["lat"] = plot_df["ret_total_ms"].clip(lower=0.05)
fig, ax = plt.subplots(figsize=(8.5, 6))
for (ret, rr), grp in plot_df.groupby(["retriever", "reranker"]):
    ax.scatter(
        grp["lat"], grp["mrr"], s=80, marker=RERANK_MARKERS[rr],
        color=RETRIEVER_COLORS.get(ret, "gray"), edgecolor="black", linewidth=0.5,
        label=f"{ret}, {rr}",
    )
for _, r in plot_df.iterrows():
    ax.annotate(str(r["id"]), (r["lat"], r["mrr"]), xytext=(5, 4),
                textcoords="offset points", fontsize=8)
front, best = [], -1
for _, r in plot_df.sort_values("lat").iterrows():
    if r["mrr"] > best:
        front.append((r["lat"], r["mrr"]))
        best = r["mrr"]
ax.step([f[0] for f in front], [f[1] for f in front], where="post",
        color="black", linestyle="--", linewidth=1, label="Pareto frontier")
ax.set_xscale("log")
ax.set_xlabel("Mean retrieval + rerank latency (ms, log scale, Kaggle T4)")
ax.set_ylabel("MRR")
ax.set_title("Quality vs latency (numbers: see config_key.csv)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
save(fig, "fig04_quality_vs_latency.png")

# --------------------------------------------------------------------------
# Fig 5: correctness vs faithfulness (numbered, slightly jittered)
# --------------------------------------------------------------------------
rng = np.random.default_rng(0)
jx = rng.uniform(-0.002, 0.002, len(df))
jy = rng.uniform(-0.004, 0.004, len(df))
fig, ax = plt.subplots(figsize=(7.5, 6))
for rr, grp in df.groupby("reranker"):
    idx = grp.index
    ax.scatter(grp["faithfulness"] + jx[idx], grp["correctness"] + jy[idx], s=80,
               marker=RERANK_MARKERS[rr], label=rr, edgecolor="black", linewidth=0.5)
for i, r in df.iterrows():
    ax.annotate(str(r["id"]), (r["faithfulness"] + jx[i], r["correctness"] + jy[i]),
                xytext=(5, 4), textcoords="offset points", fontsize=8)
ax.set_xlabel("Faithfulness")
ax.set_ylabel("Correctness")
ax.set_title("Generation: correctness vs faithfulness\n(points jittered slightly so overlaps are visible)")
ax.grid(alpha=0.3)
ax.legend(title="reranker")
fig.tight_layout()
save(fig, "fig05_correctness_vs_faithfulness.png")

# --------------------------------------------------------------------------
# Fig 6: correctness and faithfulness with 95% Wilson intervals
# --------------------------------------------------------------------------
d = df.sort_values("correctness")
fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
yy = np.arange(len(d))
for ax, key, lo, hi, title in (
    (axes[0], "correctness", "corr_lo", "corr_hi", "Correctness"),
    (axes[1], "faithfulness", "faith_lo", "faith_hi", "Faithfulness"),
):
    # clip: at p = 1.0 floating point can make an interval edge a hair inside p
    err = np.vstack([
        np.clip((d[key] - d[lo]).to_numpy(dtype=float), 0, None),
        np.clip((d[hi] - d[key]).to_numpy(dtype=float), 0, None),
    ])
    ax.errorbar(d[key], yy, xerr=err, fmt="o", capsize=3, color="#4c72b0")
    ax.set_title(f"{title} (95% Wilson interval, n=31)")
    ax.set_xlabel(title)
    ax.grid(axis="x", alpha=0.3)
axes[0].set_yticks(yy)
axes[0].set_yticklabels(d["slug"], fontsize=8)
fig.suptitle("Overlapping intervals mean the configurations are not clearly different", y=1.0)
fig.tight_layout()
save(fig, "fig06_generation_confidence_intervals.png")


# --------------------------------------------------------------------------
# Fig 7-8: heatmaps
# --------------------------------------------------------------------------
def heatmap(value, title, fname, vmin=None, vmax=None):
    t = df.pivot_table(index=["chunker", "reranker"], columns="retriever", values=value)
    t = t.reindex(columns=[c for c in ("bm25", "vector", "hybrid") if c in t.columns])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(t.values, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(t.shape[1]))
    ax.set_xticklabels(t.columns)
    ax.set_yticks(range(t.shape[0]))
    ax.set_yticklabels([f"{a} / {b}" for a, b in t.index], fontsize=9)
    mid = (np.nanmin(t.values) + np.nanmax(t.values)) / 2
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            txt = "n/a" if np.isnan(v) else f"{v:.3f}"
            colour = "white" if (np.isnan(v) or v < mid) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=colour, fontsize=9)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    save(fig, fname)


heatmap("mrr", "MRR by chunker/reranker and retriever", "fig07_heatmap_mrr.png")
heatmap("recall", "Recall@5 by chunker/reranker and retriever", "fig08_heatmap_recall.png", vmin=0.85, vmax=1.0)

# --------------------------------------------------------------------------
# Fig 9: average effect of each design choice
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)
for ax, factor in zip(axes, ("chunker", "retriever", "reranker")):
    levels = list(df[factor].dropna().unique())
    means = [df[df[factor] == lv]["mrr"].mean() for lv in levels]
    ax.bar(levels, means, color="#9ecae1", edgecolor="black")
    for k, lv in enumerate(levels):
        pts = df[df[factor] == lv]["mrr"].values
        ax.scatter(np.full(len(pts), k) + rng.uniform(-0.12, 0.12, len(pts)), pts,
                   color="black", s=14, zorder=3)
    ax.set_title(f"By {factor}")
    ax.set_ylim(0.75, 1.0)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("MRR (bar = mean, dots = configs)")
fig.suptitle("Average effect of each design choice (axis starts at 0.75)")
fig.tight_layout()
save(fig, "fig09_factor_effects.png")

# --------------------------------------------------------------------------
# Fig 10: retrieval quality vs answer quality
# --------------------------------------------------------------------------
ok = df[["mrr", "correctness"]].dropna()
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.scatter(df["mrr"], df["correctness"], s=70, edgecolor="black", linewidth=0.5)
for _, r in df.iterrows():
    ax.annotate(str(r["id"]), (r["mrr"], r["correctness"]), xytext=(5, 4),
                textcoords="offset points", fontsize=8)
if len(ok) > 2:
    slope, intercept = np.polyfit(ok["mrr"], ok["correctness"], 1)
    xs = np.linspace(ok["mrr"].min(), ok["mrr"].max(), 50)
    ax.plot(xs, slope * xs + intercept, "--", color="gray")
    r_val = np.corrcoef(ok["mrr"], ok["correctness"])[0, 1]
    ax.text(0.03, 0.05, f"Pearson r = {r_val:.2f} (n={len(ok)})", transform=ax.transAxes)
ax.set_xlabel("MRR (retrieval)")
ax.set_ylabel("Correctness (generation)")
ax.set_title("Does better retrieval give more correct answers?")
ax.grid(alpha=0.3)
fig.tight_layout()
save(fig, "fig10_retrieval_vs_generation.png")

# --------------------------------------------------------------------------
# Fig 11: latency breakdown (retrieval vs rerank)
# --------------------------------------------------------------------------
d = df.sort_values("ret_total_ms")
fig, ax = plt.subplots(figsize=(9, 7))
yy = np.arange(len(d))
ax.barh(yy, d["retr_ms"].fillna(0), label="retrieval (mean)", color="#4c72b0")
ax.barh(yy, d["rerank_ms"].fillna(0), left=d["retr_ms"].fillna(0),
        label="rerank (mean)", color="#dd8452")
ax.set_yticks(yy)
ax.set_yticklabels(d["slug"], fontsize=8)
ax.set_xlabel("Latency per query (ms, Kaggle T4)")
ax.set_title("Where the time goes")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
save(fig, "fig11_latency_breakdown.png")

# --------------------------------------------------------------------------
# Fig 12: prompt size by configuration
# --------------------------------------------------------------------------
if df["prompt_tokens"].notna().any():
    d = df.sort_values("prompt_tokens")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(np.arange(len(d)), d["prompt_tokens"], color="#8172b3")
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["slug"], fontsize=8)
    ax.set_xlabel("Mean prompt tokens per question")
    ax.set_title("Prompt size sent to the generator (affects cost and rate limits)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig12_prompt_tokens.png")

print(f"\nDone. Figures and tables are in {OUT}/")