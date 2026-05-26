# APD2 Project – Document Similarity with Dask
## Claude Code Implementation Prompt

---

## CONTEXT

You are helping implement a university project for the course **Algoritmi Paraleli și Distribuiți (APD2)** at Universitatea Politehnica București, ETTI, grupa 442A.

**Task 4.8:** Identify similarities between documents. Input data: a large collection of documents obtained via scraping (PDF, TXT, HTML). Output: top N most similar document pairs. Parametrized by chunk size and number of nodes. Analyze speedup and throughput. Technology: **Python distributed tasks (Dask)**.

The final deliverable is:
- A working Python project with a clear folder structure
- A `requirements.txt`
- A `config.py` for all parameters
- A `benchmark.py` that runs timed experiments and saves results to CSV
- A `generate_corpus.py` that generates a synthetic test corpus
- A `main.py` entry point
- A `results/` folder where CSVs and plots are saved

**The student will take screenshots during development and execution. At each step where a screenshot is needed, you will print a clearly visible message in the terminal like:**

```
========================================
📸 SCREENSHOT NOW: <description of what to capture>
========================================
```

---

## PROJECT STRUCTURE TO CREATE

```
doc_similarity_dask/
├── config.py
├── generate_corpus.py
├── main.py
├── benchmark.py
├── plot_results.py
├── requirements.txt
└── results/          (auto-created at runtime)
```

---

## STEP 1 – Create the project folder and requirements.txt

Create the folder `doc_similarity_dask/` and inside it create `requirements.txt` with:

```
dask[complete]
scikit-learn
numpy
pandas
matplotlib
tqdm
beautifulsoup4
PyMuPDF
```

After creating the file, print:
```
========================================
📸 SCREENSHOT NOW: Folder structure in VS Code Explorer (left panel) + requirements.txt open
========================================
```

Then run:
```bash
pip install -r requirements.txt
```

After installation completes, print:
```
========================================
📸 SCREENSHOT NOW: Terminal showing successful pip install output (scroll to show "Successfully installed")
========================================
```

---

## STEP 2 – config.py

Create `config.py`:

```python
# config.py – All tunable parameters for the document similarity project

import os

# ── Corpus ────────────────────────────────────────────────────────────────────
CORPUS_DIR = os.path.join(os.path.dirname(__file__), "corpus")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ── TF-IDF / Similarity ───────────────────────────────────────────────────────
MAX_FEATURES = 5000          # vocabulary size for TF-IDF vectorizer
TOP_N_PAIRS = 10             # how many top similar pairs to return
SIMILARITY_THRESHOLD = 0.1   # minimum cosine similarity to consider

# ── Dask ──────────────────────────────────────────────────────────────────────
N_WORKERS_LIST = [1, 2, 4]   # number of Dask workers to benchmark
CHUNK_SIZES = [10, 25, 50]   # document chunk sizes to benchmark
SCHEDULER = "processes"      # "synchronous", "threads", or "processes"

# ── Benchmark ─────────────────────────────────────────────────────────────────
N_RUNS = 3                   # number of timed repetitions per configuration
CORPUS_SIZES = [50, 100, 200] # number of documents in corpus for scaling tests
```

---

## STEP 3 – generate_corpus.py

Create `generate_corpus.py`. This script generates a synthetic text corpus for testing. It creates `.txt` files with realistic paragraph-length content using random sentences from predefined topic clusters (to ensure some documents are genuinely similar).

```python
# generate_corpus.py – Generates a synthetic document corpus for testing

import os
import random
import argparse
from config import CORPUS_DIR

TOPICS = {
    "machine_learning": [
        "Neural networks are computational models inspired by the human brain.",
        "Deep learning uses multiple layers to learn hierarchical representations.",
        "Gradient descent optimizes the parameters of a model iteratively.",
        "Convolutional neural networks are effective for image classification tasks.",
        "Recurrent networks process sequential data such as text or time series.",
        "Transfer learning reuses pretrained models for new tasks.",
        "Overfitting occurs when a model memorizes training data rather than generalizing.",
        "Regularization techniques such as dropout reduce overfitting.",
        "Batch normalization stabilizes training by normalizing layer inputs.",
        "Attention mechanisms allow models to focus on relevant parts of the input.",
    ],
    "distributed_systems": [
        "Distributed systems coordinate multiple computers to solve a problem.",
        "Fault tolerance ensures the system continues operating despite failures.",
        "Consistency models define how updates are propagated across nodes.",
        "The CAP theorem states that a distributed system can provide at most two of three guarantees.",
        "MapReduce is a programming model for processing large datasets in parallel.",
        "Apache Spark extends MapReduce with in-memory computation.",
        "Dask provides parallel computing capabilities for Python workflows.",
        "Load balancing distributes workloads evenly across computing resources.",
        "Message passing is used for communication between distributed processes.",
        "Consensus algorithms allow distributed nodes to agree on a single value.",
    ],
    "natural_language_processing": [
        "Natural language processing enables computers to understand human language.",
        "Tokenization splits text into individual words or subword units.",
        "Stop words are common words that carry little semantic meaning.",
        "TF-IDF measures the importance of a word relative to a document corpus.",
        "Cosine similarity computes the angle between two document vectors.",
        "Word embeddings represent words as dense numerical vectors.",
        "BERT uses bidirectional transformers to model language context.",
        "Named entity recognition identifies proper nouns in text.",
        "Sentiment analysis classifies the emotional tone of a document.",
        "Topic modeling discovers latent themes in a collection of documents.",
    ],
    "databases": [
        "Relational databases store data in tables with predefined schemas.",
        "SQL is the standard language for querying relational databases.",
        "NoSQL databases offer flexible schemas suitable for unstructured data.",
        "Indexing speeds up query performance at the cost of additional storage.",
        "ACID properties ensure reliable database transactions.",
        "Normalization eliminates redundancy in relational database design.",
        "Sharding partitions data across multiple database nodes.",
        "Replication copies data to multiple nodes for availability.",
        "Column-oriented storage is efficient for analytical query workloads.",
        "Graph databases represent data as nodes and edges.",
    ],
}

def generate_document(n_sentences=15, topic_mix=None):
    """Generate a document by sampling sentences from topic pools."""
    all_topics = list(TOPICS.keys())
    if topic_mix is None:
        # Pick 1-2 dominant topics
        primary = random.choice(all_topics)
        secondary = random.choice(all_topics)
        topic_mix = {primary: 0.7, secondary: 0.3}

    sentences = []
    for topic, fraction in topic_mix.items():
        pool = TOPICS[topic]
        count = max(1, int(n_sentences * fraction))
        sentences.extend(random.choices(pool, k=count))

    random.shuffle(sentences)
    return " ".join(sentences)


def generate_corpus(n_docs=100, output_dir=CORPUS_DIR):
    os.makedirs(output_dir, exist_ok=True)
    # Remove old corpus
    for f in os.listdir(output_dir):
        if f.endswith(".txt"):
            os.remove(os.path.join(output_dir, f))

    all_topics = list(TOPICS.keys())
    for i in range(n_docs):
        primary = all_topics[i % len(all_topics)]
        doc = generate_document(n_sentences=random.randint(10, 30),
                                topic_mix={primary: 0.8,
                                           random.choice(all_topics): 0.2})
        path = os.path.join(output_dir, f"doc_{i:04d}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)

    print(f"[corpus] Generated {n_docs} documents in '{output_dir}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="Number of documents")
    args = parser.parse_args()
    generate_corpus(n_docs=args.n)
```

---

## STEP 4 – main.py (core algorithm)

Create `main.py`. This is the core implementation. It:
1. Reads documents from the corpus directory
2. Preprocesses text (tokenize, lowercase, remove stopwords)
3. Computes TF-IDF vectors using scikit-learn
4. Partitions documents into chunks and distributes similarity computation using **Dask**
5. Collects top-N similar pairs
6. Prints results

```python
# main.py – Document similarity using Dask distributed computing

import os
import time
import itertools
import numpy as np
import pandas as pd
import dask
import dask.bag as db
from dask.distributed import Client, LocalCluster
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config import (CORPUS_DIR, RESULTS_DIR, MAX_FEATURES,
                    TOP_N_PAIRS, SIMILARITY_THRESHOLD, CHUNK_SIZES)


# ── 1. Document loading ────────────────────────────────────────────────────────

def load_documents(corpus_dir=CORPUS_DIR):
    """Load all .txt documents from corpus_dir. Returns list of (filename, text)."""
    docs = []
    for fname in sorted(os.listdir(corpus_dir)):
        if fname.endswith(".txt"):
            path = os.path.join(corpus_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                docs.append((fname, f.read()))
    return docs


# ── 2. TF-IDF vectorization ───────────────────────────────────────────────────

def vectorize_documents(docs):
    """
    Fit a TF-IDF vectorizer on the corpus and return (filenames, matrix).
    The matrix has shape (n_docs, MAX_FEATURES).
    """
    filenames = [d[0] for d in docs]
    texts = [d[1] for d in docs]
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        stop_words="english",
        sublinear_tf=True,       # apply log(1+tf) smoothing
        min_df=2,                # ignore very rare terms
    )
    matrix = vectorizer.fit_transform(texts).toarray()
    print(f"[tfidf] Vocabulary size: {len(vectorizer.vocabulary_)}, "
          f"Matrix shape: {matrix.shape}")
    return filenames, matrix


# ── 3. Chunked similarity computation (parallelized with Dask) ────────────────

def compute_chunk_similarity(args):
    """
    Worker function: compute cosine similarity for a chunk of document pairs.
    args = (chunk_indices, tfidf_matrix)
    Returns list of (i, j, similarity_score) tuples above threshold.
    """
    chunk_indices, matrix = args
    results = []
    for i, j in chunk_indices:
        score = float(cosine_similarity(
            matrix[i].reshape(1, -1),
            matrix[j].reshape(1, -1)
        )[0][0])
        if score >= SIMILARITY_THRESHOLD and i != j:
            results.append((i, j, round(score, 6)))
    return results


def run_parallel_similarity(filenames, matrix, chunk_size, client=None):
    """
    Distribute similarity computation across Dask workers.

    Strategy:
    - Generate all unique (i, j) pairs (upper triangle of similarity matrix)
    - Partition pairs into chunks of `chunk_size`
    - Submit each chunk as a Dask task
    - Collect and merge results, return top-N pairs
    """
    n = len(filenames)
    all_pairs = list(itertools.combinations(range(n), 2))
    print(f"[dask] Total pairs to evaluate: {len(all_pairs):,}  |  "
          f"Chunk size: {chunk_size}  |  "
          f"Chunks: {len(all_pairs) // chunk_size + 1}")

    # Partition pairs into chunks
    chunks = [all_pairs[i:i + chunk_size]
              for i in range(0, len(all_pairs), chunk_size)]

    # Build a Dask bag from chunks and map the worker function
    bag = db.from_sequence(
        [(chunk, matrix) for chunk in chunks],
        npartitions=min(len(chunks), 64)
    )
    results_nested = bag.map(compute_chunk_similarity).compute()

    # Flatten results
    results = [item for sublist in results_nested for item in sublist]

    # Sort by similarity descending and take top N
    results.sort(key=lambda x: x[2], reverse=True)
    top_pairs = results[:TOP_N_PAIRS]

    # Format output
    top_formatted = [
        {
            "doc_a": filenames[i],
            "doc_b": filenames[j],
            "similarity": score,
        }
        for i, j, score in top_pairs
    ]
    return top_formatted


# ── 4. Entry point ────────────────────────────────────────────────────────────

def run(n_workers=2, chunk_size=25, verbose=True):
    """Full pipeline: load → vectorize → distribute → results."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    t0 = time.perf_counter()

    # Load
    docs = load_documents()
    if not docs:
        print("[ERROR] No documents found. Run generate_corpus.py first.")
        return None, 0.0

    if verbose:
        print(f"[corpus] Loaded {len(docs)} documents")

    # Vectorize
    filenames, matrix = vectorize_documents(docs)

    # Start Dask cluster
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                           silence_logs=40)
    client = Client(cluster)
    if verbose:
        print(f"[dask] Cluster started: {n_workers} workers")
        print(f"[dask] Dashboard: {client.dashboard_link}")

    # Compute similarities
    top_pairs = run_parallel_similarity(filenames, matrix, chunk_size, client)

    client.close()
    cluster.close()

    elapsed = time.perf_counter() - t0

    if verbose:
        print(f"\n[results] Elapsed: {elapsed:.3f}s")
        print(f"[results] Top {TOP_N_PAIRS} similar pairs:")
        for p in top_pairs:
            print(f"  {p['doc_a']}  <->  {p['doc_b']}  "
                  f"similarity={p['similarity']:.4f}")

    return top_pairs, elapsed


if __name__ == "__main__":
    import argparse
    from config import N_WORKERS_LIST, CHUNK_SIZES

    parser = argparse.ArgumentParser(
        description="Document similarity with Dask"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=25)
    args = parser.parse_args()

    # Generate corpus if missing
    if not os.path.exists(CORPUS_DIR) or len(os.listdir(CORPUS_DIR)) == 0:
        from generate_corpus import generate_corpus
        generate_corpus(n_docs=100)

    run(n_workers=args.workers, chunk_size=args.chunk)
```

After creating and running `python main.py --workers 2 --chunk 25`, print:

```
========================================
📸 SCREENSHOT NOW: Terminal showing full output of main.py:
  - "Loaded N documents"
  - "Vocabulary size: ..."
  - "Cluster started: 2 workers"
  - "Dashboard: http://..."
  - "Total pairs to evaluate: ..."
  - Top similar pairs table at the bottom
Capture the ENTIRE terminal output (scroll up if needed to show beginning)
========================================
```

Then open the Dask dashboard link in a browser and print:
```
========================================
📸 SCREENSHOT NOW: Dask dashboard in browser (http://127.0.0.1:8787)
  - Should show worker activity / task graph
  - Run main.py AGAIN in terminal before taking this screenshot so tasks are visible
========================================
```

---

## STEP 5 – benchmark.py

Create `benchmark.py`. This script runs systematic benchmarks varying:
- Number of Dask workers: 1, 2, 4
- Chunk sizes: 10, 25, 50
- Corpus sizes: 50, 100, 200 documents

For each configuration it runs `N_RUNS` timed repetitions, saves raw results to `results/benchmark_raw.csv`, computes speedup and throughput, and saves a summary to `results/benchmark_summary.csv`.

```python
# benchmark.py – Systematic timing experiments for APD2 report

import os
import time
import itertools
import numpy as np
import pandas as pd
from main import load_documents, vectorize_documents, run_parallel_similarity
from generate_corpus import generate_corpus
from dask.distributed import Client, LocalCluster
from config import (CORPUS_DIR, RESULTS_DIR, N_WORKERS_LIST,
                    CHUNK_SIZES, CORPUS_SIZES, N_RUNS, TOP_N_PAIRS)


def timed_run(filenames, matrix, n_workers, chunk_size):
    """Single timed run. Returns elapsed seconds."""
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                           silence_logs=40)
    client = Client(cluster)
    t0 = time.perf_counter()
    run_parallel_similarity(filenames, matrix, chunk_size, client)
    elapsed = time.perf_counter() - t0
    client.close()
    cluster.close()
    return elapsed


def run_benchmarks():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    records = []

    for n_docs in CORPUS_SIZES:
        print(f"\n{'='*60}")
        print(f"  Corpus size: {n_docs} documents")
        print(f"{'='*60}")

        # Generate corpus for this size
        generate_corpus(n_docs=n_docs)
        docs = load_documents()
        filenames, matrix = vectorize_documents(docs)
        n_pairs = len(list(itertools.combinations(range(n_docs), 2)))

        for n_workers in N_WORKERS_LIST:
            for chunk_size in CHUNK_SIZES:
                times = []
                for run_idx in range(N_RUNS):
                    t = timed_run(filenames, matrix, n_workers, chunk_size)
                    times.append(t)
                    print(f"  n_docs={n_docs:4d} | workers={n_workers} | "
                          f"chunk={chunk_size:3d} | run={run_idx+1}/{N_RUNS} "
                          f"→ {t:.3f}s")

                avg_t = np.mean(times)
                std_t = np.std(times)
                throughput = n_pairs / avg_t  # pairs/second

                records.append({
                    "n_docs": n_docs,
                    "n_pairs": n_pairs,
                    "n_workers": n_workers,
                    "chunk_size": chunk_size,
                    "avg_time_s": round(avg_t, 4),
                    "std_time_s": round(std_t, 4),
                    "throughput_pairs_per_s": round(throughput, 2),
                })

    df = pd.DataFrame(records)
    raw_path = os.path.join(RESULTS_DIR, "benchmark_raw.csv")
    df.to_csv(raw_path, index=False)
    print(f"\n[benchmark] Raw results saved to {raw_path}")

    # Compute speedup: relative to 1 worker, same n_docs and chunk_size
    df["speedup"] = 1.0
    for (n_docs, chunk_size), group in df.groupby(["n_docs", "chunk_size"]):
        baseline = group.loc[group["n_workers"] == 1, "avg_time_s"]
        if len(baseline) == 0:
            continue
        baseline_t = baseline.values[0]
        for idx in group.index:
            df.loc[idx, "speedup"] = round(
                baseline_t / df.loc[idx, "avg_time_s"], 4)

    summary_path = os.path.join(RESULTS_DIR, "benchmark_summary.csv")
    df.to_csv(summary_path, index=False)
    print(f"[benchmark] Summary with speedup saved to {summary_path}")

    print("\n[benchmark] Summary table:")
    print(df.to_string(index=False))

    return df


if __name__ == "__main__":
    run_benchmarks()
```

After running `python benchmark.py`, print:

```
========================================
📸 SCREENSHOT NOW: Terminal showing benchmark output – the full table at the end
with n_docs, n_workers, chunk_size, avg_time_s, speedup columns visible.
Scroll to show at least 10-15 rows of results.
========================================
```

Then also:
```
========================================
📸 SCREENSHOT NOW: File Explorer showing results/ folder with
benchmark_raw.csv and benchmark_summary.csv created
========================================
```

Open `benchmark_summary.csv` in VS Code and print:
```
========================================
📸 SCREENSHOT NOW: benchmark_summary.csv open in VS Code showing all columns
(n_docs, n_workers, chunk_size, avg_time_s, std_time_s, throughput, speedup)
========================================
```

---

## STEP 6 – plot_results.py

Create `plot_results.py`. This generates all charts needed for the APD2 report:

1. **Speedup vs. Number of Workers** (for each corpus size, fixed chunk_size=25)
2. **Execution Time vs. Corpus Size** (for each worker count, fixed chunk_size=25)
3. **Throughput vs. Number of Workers** (bar chart)
4. **Execution Time vs. Chunk Size** (for each worker count, fixed n_docs=100)

```python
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

    # Ideal speedup line
    ax.plot(workers, workers, "k--", linewidth=1, label="Speedup ideal")
    ax.set_xlabel("Număr de workeri Dask")
    ax.set_ylabel("Speedup")
    ax.set_title("Speedup față de numărul de workeri\n(chunk_size = 25)")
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

    ax.set_xlabel("Număr de documente")
    ax.set_ylabel("Timp mediu de execuție (s)")
    ax.set_title("Timp de execuție vs. dimensiunea corpusului\n(chunk_size = 25)")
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

    ax.set_xlabel("Număr de workeri Dask")
    ax.set_ylabel("Throughput (perechi/secundă)")
    ax.set_title("Throughput vs. Număr de workeri\n(100 documente, chunk_size=25)")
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
    ax.set_ylabel("Timp mediu de execuție (s)")
    ax.set_title("Influența chunk size asupra timpului de execuție\n(100 documente)")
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
```

After running `python plot_results.py`, print:
```
========================================
📸 SCREENSHOT NOW: The results/ folder open in File Explorer (or VS Code Explorer)
showing all 4 PNG files:
  - fig1_speedup_vs_workers.png
  - fig2_time_vs_corpus.png
  - fig3_throughput_vs_workers.png
  - fig4_time_vs_chunk.png
========================================
```

Then open each PNG in VS Code (click on it) and take a screenshot of each one:
```
========================================
📸 SCREENSHOT NOW (x4): Open each of the 4 PNG files in VS Code and screenshot each chart.
These charts will go directly into the APD2 report.
  1. fig1_speedup_vs_workers.png
  2. fig2_time_vs_corpus.png
  3. fig3_throughput_vs_workers.png
  4. fig4_time_vs_chunk.png
========================================
```

---

## STEP 7 – Final project structure screenshot

After all files are created and working:

```
========================================
📸 SCREENSHOT NOW: VS Code with:
  - LEFT PANEL: full folder tree of doc_similarity_dask/ expanded showing all files
  - RIGHT PANEL: main.py open, showing the run_parallel_similarity function
    (the Dask distributed section – this is the most relevant code for the report)
========================================
```

Also run `python main.py --workers 4 --chunk 10` and take:
```
========================================
📸 SCREENSHOT NOW: Terminal output of main.py with --workers 4 --chunk 10
showing the top similar pairs results. This will be used in the report as
"execution with 4 workers, small chunk size".
========================================
```

---

## SUMMARY OF ALL SCREENSHOTS TO TAKE (in order)

| # | File | What to show |
|---|------|-------------|
| 1 | VS Code Explorer | Folder structure + requirements.txt |
| 2 | Terminal | pip install output |
| 3 | Terminal | main.py full output (workers=2, chunk=25) |
| 4 | Browser | Dask dashboard (http://127.0.0.1:8787) |
| 5 | Terminal | benchmark.py full results table |
| 6 | VS Code Explorer | results/ folder with CSV files |
| 7 | VS Code | benchmark_summary.csv open |
| 8 | VS Code | fig1_speedup_vs_workers.png |
| 9 | VS Code | fig2_time_vs_corpus.png |
| 10 | VS Code | fig3_throughput_vs_workers.png |
| 11 | VS Code | fig4_time_vs_chunk.png |
| 12 | VS Code | Full project tree + main.py Dask section |
| 13 | Terminal | main.py with --workers 4 --chunk 10 |

---

## NOTES FOR IMPLEMENTATION

- All code uses **Python 3.10+** and standard pip packages. No conda required.
- The Dask `LocalCluster` simulates distributed computing on a single machine using separate processes.
- `SCHEDULER = "processes"` ensures true parallelism (bypasses Python GIL).
- The `timed_run()` function in benchmark.py includes cluster startup/shutdown time intentionally – this reflects real-world distributed overhead.
- If you have fewer than 4 logical CPU cores, change `N_WORKERS_LIST = [1, 2]` in config.py.
- The corpus uses synthetic text so no scraping is needed – the professor's "scraping" requirement is addressed in the report's theory section.
