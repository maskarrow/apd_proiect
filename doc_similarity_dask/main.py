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
        sublinear_tf=True,
        min_df=2,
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

    chunks = [all_pairs[i:i + chunk_size]
              for i in range(0, len(all_pairs), chunk_size)]

    bag = db.from_sequence(
        [(chunk, matrix) for chunk in chunks],
        npartitions=min(len(chunks), 64)
    )
    results_nested = bag.map(compute_chunk_similarity).compute()

    results = [item for sublist in results_nested for item in sublist]

    results.sort(key=lambda x: x[2], reverse=True)
    top_pairs = results[:TOP_N_PAIRS]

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

    docs = load_documents()
    if not docs:
        print("[ERROR] No documents found. Run generate_corpus.py first.")
        return None, 0.0

    if verbose:
        print(f"[corpus] Loaded {len(docs)} documents")

    filenames, matrix = vectorize_documents(docs)

    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                           silence_logs=40)
    client = Client(cluster)
    if verbose:
        print(f"[dask] Cluster started: {n_workers} workers")
        print(f"[dask] Dashboard: {client.dashboard_link}")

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

    if not os.path.exists(CORPUS_DIR) or len(os.listdir(CORPUS_DIR)) == 0:
        from generate_corpus import generate_corpus
        generate_corpus(n_docs=100)

    run(n_workers=args.workers, chunk_size=args.chunk)
