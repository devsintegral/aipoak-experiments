#!/usr/bin/env python3
"""
Create a small sample corpus + queries for threshold experiments and optionally
compute embeddings using Sentence-Transformers (`all-MiniLM-L6-v2`).

Outputs (default `backend/data/threshold_sample`):
- corpus_meta.csv (id,text)
- queries.csv (id,text,relevant_ids)
- corpus_embeddings.npy (N x D)
- query_embeddings.npy (Q x D)

Usage:
  python backend/scripts/prepare_threshold_sample.py --out-dir backend/data/threshold_sample --use-sbert

If `--use-sbert` is provided but `sentence-transformers` isn't installed,
this script will explain how to install it and will fall back to deterministic
random embeddings.
"""

import argparse
import os
import csv
import numpy as np
import random
import textwrap

try:
    from sentence_transformers import SentenceTransformer
    HAVE_SBERT = True
except Exception:
    HAVE_SBERT = False

SAMPLE_DOCS = [
    ("fruit", "Apple is a sweet red fruit often eaten fresh."),
    ("fruit", "Bananas are yellow and rich in potassium."),
    ("fruit", "Citrus fruits like orange are high in vitamin C."),
    ("coding", "Python is a high-level programming language known for readability."),
    ("coding", "JavaScript runs in the browser and on Node.js."),
    ("coding", "TypeScript adds static types to JavaScript for safer code."),
    ("database", "Postgres is a powerful open-source relational database."),
    ("database", "pgvector stores vector embeddings inside Postgres tables."),
    ("database", "ltree provides materialized path hierarchical queries in Postgres."),
    ("docs", "Scanned PDF invoices require OCR to extract text and tables."),
    ("docs", "Document layout includes headings, tables, and figures requiring structured extraction."),
    ("embeddings", "Embeddings encode semantic similarity for retrieval tasks."),
    ("embeddings", "Cosine similarity is commonly used to compare dense vectors."),
    ("ocr", "Gemini multimodal OCR can extract structured text from images."),
    ("ocr", "Classical OCR provides deterministic character extraction but limited semantics."),
]

DEFAULT_DIM = 384


def write_csv(rows, path, headers):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline= "\n") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            writer.writerow(r)


def generate_sample(out_dir, num_docs=20, num_queries=8, use_sbert=False):
    os.makedirs(out_dir, exist_ok=True)

    # Build corpus by repeating/modifying sample docs until we have num_docs
    corpus_texts = []
    corpus_topics = []
    i = 0
    while len(corpus_texts) < num_docs:
        topic, base = SAMPLE_DOCS[i % len(SAMPLE_DOCS)]
        # add slight variation
        suffix = " " + "".join(random.sample(["notes","guide","tutorial","analysis","summary"], 1))
        text = base + suffix
        corpus_texts.append(text)
        corpus_topics.append(topic)
        i += 1

    corpus_ids = [f"doc-{idx:04d}" for idx in range(1, len(corpus_texts)+1)]

    # Write corpus_meta.csv
    corpus_rows = list(zip(corpus_ids, corpus_texts))
    write_csv(corpus_rows, os.path.join(out_dir, "corpus_meta.csv"), ["id", "text"])

    # Create queries: choose a topic and select 1-3 relevant docs that match that topic
    queries = []
    for qid in range(1, num_queries+1):
        chosen_topic = random.choice(list(set(corpus_topics)))
        query_text = f"Find documents about {chosen_topic} and related concepts."
        # pick relevant documents indices where topic matches
        candidate_ids = [cid for cid, t in zip(corpus_ids, corpus_topics) if t == chosen_topic]
        relevant = random.sample(candidate_ids, k=min(len(candidate_ids), random.randint(1, 3)))
        queries.append((f"q-{qid:03d}", query_text, ",".join(relevant)))

    write_csv(queries, os.path.join(out_dir, "queries.csv"), ["id", "text", "relevant_ids"])

    # Compute embeddings
    corpus_emb_path = os.path.join(out_dir, "corpus_embeddings.npy")
    query_emb_path = os.path.join(out_dir, "query_embeddings.npy")

    if use_sbert:
        if not HAVE_SBERT:
            print("sentence-transformers not installed. Install with:\n  pip install sentence-transformers\nFalling back to deterministic random embeddings.")
        else:
            print("Computing embeddings with Sentence-Transformers (all-MiniLM-L6-v2)...")
            model = SentenceTransformer('all-MiniLM-L6-v2')
            corpus_vectors = model.encode(corpus_texts, convert_to_numpy=True, show_progress_bar=True)
            query_texts = [q[1] for q in queries]
            query_vectors = model.encode(query_texts, convert_to_numpy=True, show_progress_bar=False)
            np.save(corpus_emb_path, corpus_vectors.astype(np.float32))
            np.save(query_emb_path, query_vectors.astype(np.float32))
            print(f"Saved embeddings: {corpus_emb_path}, {query_emb_path}")
            return

    # Fallback deterministic random embeddings
    print("Generating deterministic random embeddings (fallback)...")
    rng = np.random.default_rng(42)
    corpus_vectors = rng.standard_normal((len(corpus_texts), DEFAULT_DIM)).astype(np.float32)
    query_vectors = rng.standard_normal((len(queries), DEFAULT_DIM)).astype(np.float32)
    np.save(corpus_emb_path, corpus_vectors)
    np.save(query_emb_path, query_vectors)
    print(f"Saved fallback embeddings: {corpus_emb_path}, {query_emb_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="backend/data/threshold_sample")
    parser.add_argument("--num-docs", type=int, default=20)
    parser.add_argument("--num-queries", type=int, default=8)
    parser.add_argument("--use-sbert", action="store_true", help="Use sentence-transformers to compute embeddings if installed")

    args = parser.parse_args()
    generate_sample(args.out_dir, num_docs=args.num_docs, num_queries=args.num_queries, use_sbert=args.use_sbert)
