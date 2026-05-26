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
                          f"-> {t:.3f}s")

                avg_t = np.mean(times)
                std_t = np.std(times)
                throughput = n_pairs / avg_t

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
