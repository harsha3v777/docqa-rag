"""
make_workflow_plots.py - architecture and workflow diagrams for docqa-arena.

Generates publication-style workflow figures in report_figures/ matching the
clean vector-diagram style used in the project report:

  fig13_workflow_overview.png      End-to-end dual-evaluation RAG pipeline
  fig14_workflow_eval_sweep.png    Resumable 18-configuration benchmark sweep
  fig15_workflow_query_gate.png    Live query serving, cache, and relevance gate
  fig16_workflow_architecture.png  Dual-stream hybrid retrieval & deployment architecture

Run from the project root:

    python scripts/make_workflow_plots.py
"""

from __future__ import annotations

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = "report_figures"
DPI = 300
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

# Palette matching the report diagram style
C_BG = "#ffffff"
C_TEXT = "#0f172a"
C_MUTED = "#475569"
C_SUBTLE = "#64748b"

C_CARD_BG = "#f8fafc"
C_CARD_EDGE = "#cbd5e1"

C_BLUE_BG = "#eff6ff"
C_BLUE_EDGE = "#2563eb"
C_BLUE_DARK = "#1d4ed8"

C_GREEN_BG = "#f0fdf4"
C_GREEN_EDGE = "#16a34a"
C_GREEN_DARK = "#15803d"

C_ORANGE_BG = "#fff7ed"
C_ORANGE_EDGE = "#ea580c"
C_ORANGE_DARK = "#c2410c"

C_AMBER_BG = "#fefce8"
C_AMBER_EDGE = "#ca8a04"

C_PURPLE_BG = "#f5f3ff"
C_PURPLE_EDGE = "#7c3aed"
C_PURPLE_DARK = "#6d28d9"

C_RED_BG = "#fef2f2"
C_RED_EDGE = "#dc2626"
C_RED_DARK = "#b91c1c"

C_NAVY_BG = "#0f2942"
C_ARROW = "#64748b"


def save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=C_BG, pad_inches=0.18)
    plt.close(fig)
    print(f"  saved {path}")


def draw_box(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    title: str,
    lines: list[str] | tuple[str, ...] = (),
    facecolor: str = C_CARD_BG,
    edgecolor: str = C_CARD_EDGE,
    lw: float = 1.2,
    title_color: str = C_TEXT,
    sub_color: str = C_MUTED,
    title_size: float = 9.5,
    sub_size: float = 7.8,
    rounding: float = 0.22,
    zorder: int = 3,
) -> tuple[float, float, float, float]:
    """Draw a rounded card centered at (cx, cy) and return (left, right, bottom, top)."""
    x0 = cx - w / 2
    y0 = cy - h / 2
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)

    all_lines = [(title, True)] + [(ln, False) for ln in lines]
    n = len(all_lines)
    # Vertical spacing proportional to number of lines
    step = min(0.28, (h - 0.18) / max(n, 1))
    top_y = cy + step * (n - 1) / 2
    for idx, (txt, is_title) in enumerate(all_lines):
        yy = top_y - idx * step
        ax.text(
            cx,
            yy,
            txt,
            ha="center",
            va="center",
            fontsize=title_size if is_title else sub_size,
            fontweight="bold" if is_title else "normal",
            color=title_color if is_title else sub_color,
            zorder=zorder + 1,
        )
    return (x0, x0 + w, y0, y0 + h)


def draw_group(
    ax,
    x0: float,
    y0: float,
    w: float,
    h: float,
    label: str,
    facecolor: str,
    edgecolor: str,
    label_color: str,
    rounding: float = 0.28,
    zorder: int = 1,
) -> None:
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
        linestyle=(0, (4, 3)),
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x0 + w / 2,
        y0 + h - 0.24,
        label,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=label_color,
        zorder=zorder + 1,
    )


def draw_diamond(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    lines: list[str],
    facecolor: str = C_AMBER_BG,
    edgecolor: str = C_AMBER_EDGE,
    lw: float = 1.4,
    fontsize: float = 8.4,
    zorder: int = 3,
) -> tuple[float, float, float, float]:
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    step = 0.26
    top_y = cy + step * (len(lines) - 1) / 2
    for idx, txt in enumerate(lines):
        ax.text(
            cx,
            top_y - idx * step,
            txt,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if idx == 0 else "normal",
            color=C_TEXT,
            zorder=zorder + 1,
        )
    return (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = C_ARROW,
    lw: float = 1.4,
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def setup_canvas(figsize: tuple[float, float], xlim: tuple[float, float], ylim: tuple[float, float]):
    fig, ax = plt.subplots(figsize=figsize, facecolor=C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# Figure 13: End-to-End Dual-Evaluation Pipeline Overview (cf. Report Fig 3)
# ---------------------------------------------------------------------------
def make_fig13_overview() -> None:
    fig, ax = setup_canvas((13.5, 5.2), (0.0, 15.2), (0.0, 5.6))

    ax.text(
        0.3,
        5.15,
        "Retrieval and generation are measured separately on one shared pipeline",
        fontsize=12.5,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="center",
    )
    ax.text(
        0.3,
        4.75,
        "Both the live FastAPI service and the 18-config sweep call RAGPipeline.answer()",
        fontsize=8.8,
        color=C_SUBTLE,
        ha="left",
        va="center",
    )

    y_main = 3.25
    h_main = 1.25
    xs = [1.2, 3.3, 5.5, 7.7, 9.9, 12.1, 14.15]
    ws = [1.65, 1.75, 1.85, 1.85, 1.75, 1.85, 1.55]

    boxes = [
        ("Corpus", ["3 markdown docs", "~2,900 words"], C_CARD_BG, C_CARD_EDGE, 1.2),
        ("Chunking", ["fixed / recursive", "/ semantic offsets"], C_CARD_BG, C_CARD_EDGE, 1.2),
        ("Dual Index", ["Chroma vector", "+ Okapi BM25"], C_CARD_BG, C_CARD_EDGE, 1.2),
        ("Retrieval", ["vector / bm25", "/ hybrid RRF (k=60)"], C_BLUE_BG, C_BLUE_EDGE, 1.8),
        ("Rerank (opt.)", ["cross-encoder", "20 cands -> top 5"], C_CARD_BG, C_CARD_EDGE, 1.2),
        ("Generation", ["grounded prompt", "llama-3.1-8b-instant"], C_BLUE_BG, C_BLUE_EDGE, 1.8),
        ("Answer", ["cited response", "+ stage timings"], C_CARD_BG, C_CARD_EDGE, 1.2),
    ]

    coords = []
    for x, w, (title, lines, bg, ec, lw) in zip(xs, ws, boxes):
        coords.append(draw_box(ax, x, y_main, w, h_main, title, lines, facecolor=bg, edgecolor=ec, lw=lw))

    for i in range(len(coords) - 1):
        draw_arrow(ax, (coords[i][1] + 0.04, y_main), (coords[i + 1][0] - 0.04, y_main))

    # Bottom dual evaluation taps
    y_eval = 1.15
    h_eval = 1.25
    ret_eval = draw_box(
        ax,
        8.8,
        y_eval,
        3.6,
        h_eval,
        "Retrieval Evaluation",
        ["Precision@5, Recall@5, MRR, nDCG@5", "span-overlap match (chunker-independent)"],
        facecolor=C_GREEN_BG,
        edgecolor=C_GREEN_EDGE,
        lw=1.4,
        title_color=C_GREEN_DARK,
    )
    gen_eval = draw_box(
        ax,
        13.1,
        y_eval,
        3.3,
        h_eval,
        "Generation Evaluation",
        ["Correctness & Faithfulness", "LLM judge vs. answer & context"],
        facecolor=C_ORANGE_BG,
        edgecolor=C_ORANGE_EDGE,
        lw=1.4,
        title_color=C_ORANGE_DARK,
    )

    # Arrows tapping into retrieval and generation stages
    draw_arrow(ax, (xs[3], coords[3][2] - 0.04), (8.2, ret_eval[3] + 0.04), color=C_GREEN_EDGE, ls="--")
    draw_arrow(ax, (xs[4], coords[4][2] - 0.04), (9.4, ret_eval[3] + 0.04), color=C_GREEN_EDGE, ls="--")
    draw_arrow(ax, (xs[5], coords[5][2] - 0.04), (12.5, gen_eval[3] + 0.04), color=C_ORANGE_EDGE, ls="--")
    draw_arrow(ax, (xs[6], coords[6][2] - 0.04), (13.7, gen_eval[3] + 0.04), color=C_ORANGE_EDGE, ls="--")

    # Service gate callout on the left-bottom
    gate_box = draw_box(
        ax,
        3.45,
        y_eval,
        5.15,
        h_eval,
        "Service Relevance Gate (off in sweeps)",
        ["Checks cosine similarity >= 0.66 before generation", "Refuses out-of-scope queries in ~8 ms (0 LLM calls)"],
        facecolor=C_AMBER_BG,
        edgecolor=C_AMBER_EDGE,
        lw=1.2,
    )
    draw_arrow(
        ax,
        (gate_box[1] + 0.04, y_eval + 0.28),
        (xs[4] - 0.25, coords[4][2] - 0.04),
        color=C_AMBER_EDGE,
        ls=":",
        rad=-0.18,
    )

    save(fig, "fig13_workflow_overview.png")


# ---------------------------------------------------------------------------
# Figure 14: Resumable 18-Configuration Benchmark Sweep (cf. Report Fig 4)
# ---------------------------------------------------------------------------
def make_fig14_eval_sweep() -> None:
    fig, ax = setup_canvas((12.0, 6.2), (0.0, 12.6), (0.0, 6.6))

    ax.text(
        0.3,
        6.15,
        "3 chunkers x 3 retrievers x 2 rerankers = 18 configs, resumable on disk",
        fontsize=12.5,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="center",
    )
    ax.text(
        0.3,
        5.75,
        "Kaggle T4 GPU sweep with bge-m3 and bge-reranker-v2-m3 (17 of 18 completed)",
        fontsize=8.8,
        color=C_SUBTLE,
        ha="left",
        va="center",
    )

    y_top = 4.65
    h_box = 1.15
    top_specs = [
        (1.65, 2.4, "Golden Set", ["31 Qs across 3 docs", "verbatim evidence_text"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (4.65, 2.4, "Resolve Spans", ["exact char offsets", "fails loudly on drift"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (7.70, 2.55, "Expand Sweep Grid", ["3 x 3 x 2 = 18 slugs", "grouped into 3 indexes"], C_BLUE_BG, C_BLUE_EDGE, 1.8),
        (10.80, 2.45, "Resume Check", ["skip if summary.json", "exists on disk"], C_CARD_BG, C_CARD_EDGE, 1.2),
    ]
    top_boxes = [draw_box(ax, x, y_top, w, h_box, t, lns, bg, ec, lw) for x, w, t, lns, bg, ec, lw in top_specs]
    for i in range(len(top_boxes) - 1):
        draw_arrow(ax, (top_boxes[i][1] + 0.04, y_top), (top_boxes[i + 1][0] - 0.04, y_top))

    # Branch down from Expand / Resume to per-config row
    y_mid = 2.65
    mid_specs = [
        (2.45, 2.8, "Build / Reuse Index", ["1 Chroma index per chunker", "shared by 6 configs"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (6.30, 3.0, "Unfiltered Retrieval", ["gate disabled, top_k=5", "measure latency & spans"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (10.15, 2.9, "LLM Judge Scoring", ["correctness & faithfulness", "cached in .verdict_cache"], C_CARD_BG, C_CARD_EDGE, 1.2),
    ]
    mid_boxes = [draw_box(ax, x, y_mid, w, h_box, t, lns, bg, ec, lw) for x, w, t, lns, bg, ec, lw in mid_specs]

    # Fan-out connectors from top row ("each pending config")
    hub_x, hub_y = 7.70, 3.62
    ax.plot([hub_x, hub_x], [top_boxes[2][2] - 0.03, hub_y], color=C_ARROW, lw=1.3, zorder=2)
    ax.plot([2.45, 10.15], [hub_y, hub_y], color=C_ARROW, lw=1.3, zorder=2)
    for x, _, _, _, _, _, _ in mid_specs:
        draw_arrow(ax, (x, hub_y), (x, y_mid + h_box / 2 + 0.04))
    ax.text(hub_x + 0.15, 3.82, "each pending config", fontsize=8.0, color=C_SUBTLE, ha="left", va="center")

    # Bottom row: Artifacts + Leaderboard
    y_bot = 0.80
    art_box = draw_box(
        ax,
        6.30,
        y_bot,
        3.6,
        1.10,
        "Per-Config Disk Artifacts",
        ["config.json, evaluations.json, summary.json", "written atomically per slug"],
        facecolor=C_GREEN_BG,
        edgecolor=C_GREEN_EDGE,
        lw=1.5,
        title_color=C_GREEN_DARK,
    )
    lb_box = draw_box(
        ax,
        10.45,
        y_bot,
        2.75,
        1.10,
        "Leaderboard & Plots",
        ["MRR, nDCG@5, Wilson CIs", "Pareto latency frontier"],
        facecolor=C_BLUE_BG,
        edgecolor=C_BLUE_EDGE,
        lw=1.4,
        title_color=C_BLUE_DARK,
    )

    for b in mid_boxes:
        cx_b = (b[0] + b[1]) / 2
        draw_arrow(ax, (cx_b, b[2] - 0.04), (6.30 + (cx_b - 6.30) * 0.25, art_box[3] + 0.04))
    draw_arrow(ax, (art_box[1] + 0.04, y_bot), (lb_box[0] - 0.04, y_bot))

    save(fig, "fig14_workflow_eval_sweep.png")


# ---------------------------------------------------------------------------
# Figure 15: Live Query Serving, Cache & Relevance Gate (cf. Report Fig 5)
# ---------------------------------------------------------------------------
def make_fig15_query_gate() -> None:
    fig, ax = setup_canvas((12.4, 6.3), (0.0, 12.8), (0.0, 6.7))

    ax.text(
        0.3,
        6.25,
        "Query embeddings hit a two-tier cache before cosine relevance gating",
        fontsize=12.5,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="center",
    )
    ax.text(
        0.3,
        5.85,
        "Local CPU service profile (bge-small-en-v1.5): warm cache cuts retrieval p50 from 54.8 ms to 26.0 ms",
        fontsize=8.8,
        color=C_SUBTLE,
        ha="left",
        va="center",
    )

    y_top = 4.75
    h_top = 1.15
    top_specs = [
        (1.55, 2.35, "User Query", ["POST /ask or /search", "FastAPI :8000 / UI :8501"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (4.55, 2.65, "Two-Tier Cache", ["In-proc LRU -> SQLite", "key: sha256(model | text)"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (7.70, 2.55, "Hybrid Retrieval", ["Chroma cosine + BM25", "RRF 1/(60 + rank)"], C_CARD_BG, C_CARD_EDGE, 1.2),
        (10.85, 2.55, "Relevance Gate", ["reads semantic_score", "ignores RRF rank score"], C_BLUE_BG, C_BLUE_EDGE, 1.8),
    ]
    top_boxes = [draw_box(ax, x, y_top, w, h_top, t, lns, bg, ec, lw) for x, w, t, lns, bg, ec, lw in top_specs]
    for i in range(len(top_boxes) - 1):
        draw_arrow(ax, (top_boxes[i][1] + 0.04, y_top), (top_boxes[i + 1][0] - 0.04, y_top))

    # Decision diamond below Relevance Gate
    cx_d, cy_d = 10.85, 2.70
    diam = draw_diamond(ax, cx_d, cy_d, 2.55, 1.35, ["Best cosine", ">= 0.66?"])
    draw_arrow(ax, (cx_d, top_boxes[3][2] - 0.04), (cx_d, diam[3] + 0.04))

    # "no" branch downward -> Refuse Out-of-Scope
    ref_box = draw_box(
        ax,
        cx_d,
        0.78,
        3.0,
        1.08,
        "Reject Out-of-Scope",
        ["\"Not covered by documents\"", "~8 ms total, 0 LLM calls"],
        facecolor=C_RED_BG,
        edgecolor=C_RED_EDGE,
        lw=1.4,
        title_color=C_RED_DARK,
    )
    draw_arrow(ax, (cx_d, diam[2] - 0.04), (cx_d, ref_box[3] + 0.04), color=C_RED_EDGE)
    ax.text(cx_d + 0.16, (diam[2] + ref_box[3]) / 2, "no", fontsize=8.5, fontweight="bold", color=C_RED_DARK, va="center")

    # "yes" branch leftward -> Filter & Rerank -> Grounded Generation
    filt_box = draw_box(
        ax,
        6.95,
        cy_d,
        2.65,
        1.15,
        "Filter & Opt. Rerank",
        ["keep chunks >= 0.60", "cross-encoder off by default"],
        facecolor=C_CARD_BG,
        edgecolor=C_CARD_EDGE,
        lw=1.2,
    )
    gen_box = draw_box(
        ax,
        2.85,
        cy_d,
        3.15,
        1.15,
        "Grounded LLM Answer",
        ["strict context-only prompt", "returns answer + [1]..[k] cites"],
        facecolor=C_GREEN_BG,
        edgecolor=C_GREEN_EDGE,
        lw=1.5,
        title_color=C_GREEN_DARK,
    )

    draw_arrow(ax, (diam[0] - 0.04, cy_d), (filt_box[1] + 0.04, cy_d), color=C_GREEN_EDGE)
    ax.text((diam[0] + filt_box[1]) / 2, cy_d + 0.18, "yes", fontsize=8.5, fontweight="bold", color=C_GREEN_DARK, ha="center")
    draw_arrow(ax, (filt_box[0] - 0.04, cy_d), (gen_box[1] + 0.04, cy_d), color=C_GREEN_EDGE)

    # Small latency note bottom-left
    draw_box(
        ax,
        3.55,
        0.78,
        5.85,
        1.02,
        "Measured Gate Separation (n=31 in-scope, n=12 OOD)",
        ["In-scope min: 0.691 | Median: 0.796 | Admits 31/31, blocks 11/12"],
        facecolor=C_CARD_BG,
        edgecolor=C_CARD_EDGE,
        lw=1.0,
        title_size=8.6,
        sub_size=7.6,
    )

    save(fig, "fig15_workflow_query_gate.png")


# ---------------------------------------------------------------------------
# Figure 16: Detailed Hybrid Retrieval & Dual-Environment Architecture (cf. Report Fig 6)
# ---------------------------------------------------------------------------
def make_fig16_architecture() -> None:
    fig, ax = setup_canvas((14.8, 7.1), (0.0, 15.6), (0.0, 7.5))

    ax.text(
        0.3,
        7.08,
        "DocQA Arena: Dual-Stream Hybrid Retrieval & Evaluation Architecture",
        fontsize=13.0,
        fontweight="bold",
        color=C_TEXT,
        ha="left",
        va="center",
    )
    ax.text(
        0.3,
        6.68,
        "Parallel dense vector and Okapi BM25 streams fused via Reciprocal Rank Fusion, with optional reranking and relevance gating",
        fontsize=8.8,
        color=C_SUBTLE,
        ha="left",
        va="center",
    )

    # Dark navy input block on the left
    inp_box = draw_box(
        ax,
        1.25,
        3.85,
        1.95,
        1.70,
        "Corpus & Query",
        ["3 markdown docs", "fixed / recursive /", "semantic chunks", "+ user / golden Q"],
        facecolor=C_NAVY_BG,
        edgecolor=C_NAVY_BG,
        lw=1.5,
        title_color="#ffffff",
        sub_color="#cbd5e1",
        title_size=9.5,
        sub_size=7.6,
    )

    # Blue dashed group: Dense Semantic Stream
    draw_group(ax, 2.75, 4.05, 5.15, 2.08, "Dense Semantic Stream", C_BLUE_BG, C_BLUE_EDGE, C_BLUE_DARK)
    b_emb = draw_box(
        ax,
        3.98,
        4.82,
        2.15,
        1.08,
        "Embedder + Cache",
        ["bge-m3 / bge-small", "LRU + SQLite WAL"],
        facecolor="#ffffff",
        edgecolor=C_BLUE_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    b_vec = draw_box(
        ax,
        6.58,
        4.82,
        2.25,
        1.08,
        "Chroma Vector Store",
        ["cosine similarity", "keeps semantic_score"],
        facecolor="#ffffff",
        edgecolor=C_BLUE_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    draw_arrow(ax, (b_emb[1] + 0.04, 4.82), (b_vec[0] - 0.04, 4.82), color=C_BLUE_EDGE)

    # Green dashed group: Lexical Stream
    draw_group(ax, 2.75, 1.60, 5.15, 2.08, "Lexical Stream", C_GREEN_BG, C_GREEN_EDGE, C_GREEN_DARK)
    b_tok = draw_box(
        ax,
        3.98,
        2.37,
        2.15,
        1.08,
        "Tokenizer",
        ["regex [a-z0-9]+", "stopword filter"],
        facecolor="#ffffff",
        edgecolor=C_GREEN_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    b_bm25 = draw_box(
        ax,
        6.58,
        2.37,
        2.25,
        1.08,
        "Okapi BM25",
        ["k1 = 1.5, b = 0.75", "chunk-aligned index"],
        facecolor="#ffffff",
        edgecolor=C_GREEN_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    draw_arrow(ax, (b_tok[1] + 0.04, 2.37), (b_bm25[0] - 0.04, 2.37), color=C_GREEN_EDGE)

    # Arrows from Input to both streams
    draw_arrow(ax, (inp_box[1] + 0.04, 4.25), (b_emb[0] - 0.04, 4.82), color=C_BLUE_EDGE)
    draw_arrow(ax, (inp_box[1] + 0.04, 3.45), (b_tok[0] - 0.04, 2.37), color=C_GREEN_EDGE)

    # Orange dashed group: Fusion, Rerank & Gate
    draw_group(ax, 8.45, 1.60, 3.25, 4.53, "Fusion, Rerank & Gate", C_ORANGE_BG, C_ORANGE_EDGE, C_ORANGE_DARK)
    b_rrf = draw_box(
        ax,
        10.075,
        4.95,
        2.75,
        1.06,
        "Reciprocal Rank Fusion",
        ["score = sum 1/(60 + rank)", "top-5 or 20 candidates"],
        facecolor="#ffffff",
        edgecolor=C_ORANGE_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    b_rr = draw_box(
        ax,
        10.075,
        3.60,
        2.75,
        1.02,
        "Optional Cross-Encoder",
        ["bge-reranker-v2-m3", "+0.091 MRR | +859 ms"],
        facecolor="#ffffff",
        edgecolor=C_ORANGE_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    b_gate = draw_box(
        ax,
        10.075,
        2.28,
        2.75,
        1.02,
        "Relevance Gate (Service)",
        ["min_top=0.66, min=0.60", "disabled in benchmark"],
        facecolor="#ffffff",
        edgecolor=C_ORANGE_EDGE,
        lw=1.2,
        title_size=9.0,
    )
    draw_arrow(ax, (10.075, b_rrf[2] - 0.03), (10.075, b_rr[3] + 0.03), color=C_ORANGE_EDGE)
    draw_arrow(ax, (10.075, b_rr[2] - 0.03), (10.075, b_gate[3] + 0.03), color=C_ORANGE_EDGE)

    # Arrows from streams into RRF
    draw_arrow(ax, (b_vec[1] + 0.04, 4.82), (b_rrf[0] - 0.04, 5.05), color=C_BLUE_EDGE)
    draw_arrow(ax, (b_bm25[1] + 0.04, 2.37), (b_rrf[0] - 0.04, 4.72), color=C_GREEN_EDGE, rad=-0.06)

    # Bottom amber summary bar under Fusion module
    draw_box(
        ax,
        8.60,
        0.72,
        7.8,
        0.92,
        "Key Measured Outcomes",
        ["Best Sweep MRR: 0.984 (recursive + cross-encoder) | Reranker Gain: +0.091 MRR", "Warm Embedding Cache: 26.0 ms retrieval p50 vs. 54.8 ms cold"],
        facecolor=C_AMBER_BG,
        edgecolor=C_AMBER_EDGE,
        lw=1.1,
        title_size=8.6,
        sub_size=7.5,
    )

    # Right side: Generator -> Service / Eval Outputs
    b_gen = draw_box(
        ax,
        13.75,
        4.80,
        2.75,
        1.28,
        "LLM Generator",
        ["llama-3.1-8b-instant", "context-only prompt", "returns cited answer"],
        facecolor=C_PURPLE_BG,
        edgecolor=C_PURPLE_EDGE,
        lw=1.4,
        title_color=C_PURPLE_DARK,
        title_size=9.3,
    )
    b_srv = draw_box(
        ax,
        13.75,
        3.20,
        2.75,
        1.08,
        "Docker CPU Service",
        ["FastAPI :8000 | UI :8501", "/ask, /search, /health"],
        facecolor=C_CARD_BG,
        edgecolor=C_CARD_EDGE,
        lw=1.2,
        title_size=9.2,
    )
    b_ev = draw_box(
        ax,
        13.75,
        1.82,
        2.75,
        1.12,
        "Benchmark Artifacts",
        ["17/18 sweeps + LLM judge", "summary.json & plots"],
        facecolor=C_CARD_BG,
        edgecolor=C_CARD_EDGE,
        lw=1.2,
        title_size=9.2,
    )

    draw_arrow(ax, (b_gate[1] + 0.04, 2.38), (b_gen[0] - 0.04, 4.55), color=C_ORANGE_EDGE, rad=-0.08)
    draw_arrow(ax, (13.75, b_gen[2] - 0.03), (13.75, b_srv[3] + 0.03), color=C_PURPLE_EDGE)
    draw_arrow(ax, (b_gate[1] + 0.04, 2.10), (b_ev[0] - 0.04, 1.88), color=C_ARROW, ls="--")

    save(fig, "fig16_workflow_architecture.png")


if __name__ == "__main__":
    print("Generating workflow figures:")
    make_fig13_overview()
    make_fig14_eval_sweep()
    make_fig15_query_gate()
    make_fig16_architecture()
    print(f"\nDone. Workflow figures saved in {OUT}/")
