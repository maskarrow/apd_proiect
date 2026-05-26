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
