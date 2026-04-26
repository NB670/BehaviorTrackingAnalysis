#!/usr/bin/env python3
"""
Read `embedding` vectors from the embeddings collection (default:
`accessibility_text_embeddings`) and assign sentiment using anchor cosine
similarity (same embedding model as embed_plaintext.py).

Writes back (unless --dry-run) on the same embeddings document:
`sentiment_score`, `sentiment_label`, `sentiment_method`.

Env:
  GOOGLE_APPLICATION_CREDENTIALS, OPENAI_API_KEY
Optional:
  FIRESTORE_EMBEDDINGS_COLLECTION — default: accessibility_text_embeddings
  OPENAI_EMBEDDING_MODEL — default: text-embedding-3-small
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from dotenv import load_dotenv

load_dotenv()

EMBEDDINGS_COLLECTION_DEFAULT = "accessibility_text_embeddings"
EMBED_MODEL_DEFAULT = "text-embedding-3-small"

POSITIVE_ANCHORS = [
    "I feel wonderful, grateful, and delighted.",
    "This is excellent, amazing, and I'm so happy.",
    "Great news, success, joy and positive energy.",
]
NEGATIVE_ANCHORS = [
    "I feel awful, angry, and devastated.",
    "This is terrible, horrible, I'm miserable and upset.",
    "Bad news, failure, grief and negative feelings.",
]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment from stored embeddings (anchor cosine method).")
    parser.add_argument(
        "--collection",
        default=os.environ.get("FIRESTORE_EMBEDDINGS_COLLECTION", EMBEDDINGS_COLLECTION_DEFAULT),
        metavar="EMBEDDINGS_COLLECTION",
        help="Collection that stores vectors (default: accessibility_text_embeddings).",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_EMBEDDING_MODEL", EMBED_MODEL_DEFAULT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Max documents (0 = all).")
    parser.add_argument("--threshold", type=float, default=0.05, help="|score| below this → neutral.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is required (for anchor embeddings).", file=sys.stderr)
        sys.exit(1)

    import firebase_admin
    from firebase_admin import credentials, firestore
    from openai import OpenAI

    if not firebase_admin._apps:
        cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if cred_path:
            firebase_admin.initialize_app(credentials.Certificate(cred_path))
        else:
            firebase_admin.initialize_app()

    db = firestore.client()
    oai = OpenAI(api_key=api_key)
    col = db.collection(args.collection)

    def embed_lines(lines: list[str]) -> list[list[float]]:
        r = oai.embeddings.create(model=args.model, input=lines)
        ordered = sorted(r.data, key=lambda d: d.index)
        return [d.embedding for d in ordered]

    pos_vecs = np.array(embed_lines(POSITIVE_ANCHORS), dtype=np.float64)
    neg_vecs = np.array(embed_lines(NEGATIVE_ANCHORS), dtype=np.float64)
    pos_centroid = pos_vecs.mean(axis=0)
    neg_centroid = neg_vecs.mean(axis=0)

    n_done = 0
    n_skip = 0
    for snap in col.stream():
        if args.limit and n_done >= args.limit:
            break
        data = snap.to_dict() or {}
        emb = data.get("embedding")
        if emb is None:
            n_skip += 1
            continue
        stored_model = data.get("embedding_model")
        if stored_model and stored_model != args.model:
            print(
                f"warn: doc {snap.id} embedding_model={stored_model!r} != {args.model!r}",
                file=sys.stderr,
            )

        v = np.array(emb, dtype=np.float64)
        sp = cosine_sim(v, pos_centroid)
        sn = cosine_sim(v, neg_centroid)
        score = (sp - sn) / 2.0
        if score > args.threshold:
            label = "positive"
        elif score < -args.threshold:
            label = "negative"
        else:
            label = "neutral"

        if args.dry_run:
            preview = (data.get("plainText") or "")[:80]
            print(f"{snap.id}\tscore={score:.4f}\t{label}\t{preview!r}")
        else:
            col.document(snap.id).set(
                {
                    "sentiment_score": score,
                    "sentiment_label": label,
                    "sentiment_method": f"anchor_cosine:{args.model}",
                },
                merge=True,
            )
        n_done += 1

    print(f"Done. Analyzed: {n_done}, skipped (no embedding): {n_skip}, collection={args.collection!r}")


if __name__ == "__main__":
    main()
