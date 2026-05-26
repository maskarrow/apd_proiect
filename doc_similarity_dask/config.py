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
