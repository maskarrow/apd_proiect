# plot_results.py – Generate all benchmark charts for the APD2 report

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from config import RESULTS_DIR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

COLORS = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
MARKERS = ["o", "s", "^", "D"]


def load_data():
    path = os.path.join(RESULTS_DIR, "benchmark_summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run benchmark.py first. Missing: {path}")
    return pd.read_csv(path)


def plot_speedup(df):
    """Speedup vs. Workers for each corpus size (chunk_size=25)."""
    sub = df[df["chunk_size"] == 25].copy()
    workers = sorted(sub["n_workers"].unique())

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, n_docs in enumerate(sorted(sub["n_docs"].unique())):
        g = sub[sub["n_docs"] == n_docs].sort_values("n_workers")
        ax.plot(g["n_workers"], g["speedup"],
                marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)],
                label=f"{n_docs} documente", linewidth=2)

    ax.plot(workers, workers, "k--", linewidth=1, label="Speedup ideal")
    ax.set_xlabel("Numar de workeri Dask")
    ax.set_ylabel("Speedup")
    ax.set_title("Speedup fata de numarul de workeri\n(chunk_size = 25)")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig1_speedup_vs_workers.png")
    fig.savefig(out)
    print(f"[plot] Saved {out}")
    plt.close(fig)


def plot_time_vs_corpus(df):
    """Execution time vs. corpus size for each worker count (chunk_size=25)."""
    sub = df[df["chunk_size"] == 25].copy()

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, n_workers in enumerate(sorted(sub["n_workers"].unique())):
        g = sub[sub["n_workers"] == n_workers].sort_values("n_docs")
        ax.plot(g["n_docs"], g["avg_time_s"],
                marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)],
                label=f"{n_workers} worker(i)", linewidth=2)
        ax.fill_between(g["n_docs"],
                        g["avg_time_s"] - g["std_time_s"],
                        g["avg_time_s"] + g["std_time_s"],
                        alpha=0.15, color=COLORS[idx % len(COLORS)])

    ax.set_xlabel("Numar de documente")
    ax.set_ylabel("Timp mediu de executie (s)")
    ax.set_title("Timp de executie vs. dimensiunea corpusului\n(chunk_size = 25)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig2_time_vs_corpus.png")
    fig.savefig(out)
    print(f"[plot] Saved {out}")
    plt.close(fig)


def plot_throughput(df):
    """Throughput (pairs/s) bar chart for each worker count (n_docs=100, chunk_size=25)."""
    sub = df[(df["n_docs"] == 100) & (df["chunk_size"] == 25)].copy()
    sub = sub.sort_values("n_workers")

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(sub["n_workers"].astype(str),
                  sub["throughput_pairs_per_s"],
                  color=COLORS[:len(sub)], edgecolor="white", width=0.5)
    for bar, val in zip(bars, sub["throughput_pairs_per_s"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Numar de workeri Dask")
    ax.set_ylabel("Throughput (perechi/secunda)")
    ax.set_title("Throughput vs. Numar de workeri\n(100 documente, chunk_size=25)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig3_throughput_vs_workers.png")
    fig.savefig(out)
    print(f"[plot] Saved {out}")
    plt.close(fig)


def plot_time_vs_chunk(df):
    """Execution time vs. chunk size for each worker count (n_docs=100)."""
    sub = df[df["n_docs"] == 100].copy()

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, n_workers in enumerate(sorted(sub["n_workers"].unique())):
        g = sub[sub["n_workers"] == n_workers].sort_values("chunk_size")
        ax.plot(g["chunk_size"], g["avg_time_s"],
                marker=MARKERS[idx % len(MARKERS)],
                color=COLORS[idx % len(COLORS)],
                label=f"{n_workers} worker(i)", linewidth=2)

    ax.set_xlabel("Chunk size (perechi/task)")
    ax.set_ylabel("Timp mediu de executie (s)")
    ax.set_title("Influenta chunk size asupra timpului de executie\n(100 documente)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_time_vs_chunk.png")
    fig.savefig(out)
    print(f"[plot] Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    df = load_data()
    plot_speedup(df)
    plot_time_vs_corpus(df)
    plot_throughput(df)
    plot_time_vs_chunk(df)
    print("\n[plot] All figures saved to results/")
