#!/usr/bin/env python3
"""
Read every document from a source Firestore collection (default:
`accessibility_text_events`), embed `plainText` with OpenAI, and write results
to a separate collection (default: `accessibility_text_embeddings`).

Each output document uses the same document ID as the source event so rows
stay aligned. Fields written: `embedding`, `embedding_model`, `source_event_id`,
`plainText` (copy), `embedded_at`.

Env:
  GOOGLE_APPLICATION_CREDENTIALS — path to Firebase service account JSON
  OPENAI_API_KEY — OpenAI API key
Optional:
  FIRESTORE_SOURCE_COLLECTION — source collection (default: accessibility_text_events)
  FIRESTORE_EMBEDDINGS_COLLECTION — output collection (default: accessibility_text_embeddings)
  OPENAI_EMBEDDING_MODEL — default: text-embedding-3-small
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()

SOURCE_COLLECTION_DEFAULT = "accessibility_text_events"
EMBEDDINGS_COLLECTION_DEFAULT = "accessibility_text_embeddings"
EMBED_MODEL_DEFAULT = "text-embedding-3-small"
BATCH_SIZE = 64


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed plainText from source collection into a dedicated embeddings collection.",
    )
    parser.add_argument(
        "--source-collection",
        default=os.environ.get("FIRESTORE_SOURCE_COLLECTION", SOURCE_COLLECTION_DEFAULT),
        help="Collection that contains plainText (default: accessibility_text_events).",
    )
    parser.add_argument(
        "--embeddings-collection",
        default=os.environ.get("FIRESTORE_EMBEDDINGS_COLLECTION", EMBEDDINGS_COLLECTION_DEFAULT),
        help="Collection to store vectors (default: accessibility_text_embeddings).",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_EMBEDDING_MODEL", EMBED_MODEL_DEFAULT))
    parser.add_argument("--dry-run", action="store_true", help="Do not write to Firestore.")
    parser.add_argument("--limit", type=int, default=0, help="Max documents to embed (0 = all).")
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-embed even if the embeddings doc already has `embedding`.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is required.", file=sys.stderr)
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
    client = OpenAI(api_key=api_key)
    source = db.collection(args.source_collection)
    dest = db.collection(args.embeddings_collection)

    processed = 0
    skipped = 0
    batch_rows: list[tuple[str, str]] = []

    def flush_batch() -> None:
        nonlocal processed, batch_rows
        while batch_rows and (args.limit == 0 or processed < args.limit):
            take = BATCH_SIZE
            if args.limit:
                take = min(BATCH_SIZE, args.limit - processed)
            chunk = batch_rows[:take]
            batch_rows = batch_rows[take:]
            if not chunk:
                break
            texts = [t for _, t in chunk]
            resp = client.embeddings.create(model=args.model, input=texts)
            items = sorted(resp.data, key=lambda d: d.index)
            for (doc_id, text), ed in zip(chunk, items):
                vec = ed.embedding
                if args.dry_run:
                    print(f"[dry-run] {doc_id} -> {args.embeddings_collection}: {len(vec)}-dim")
                else:
                    dest.document(doc_id).set(
                        {
                            "embedding": vec,
                            "embedding_model": args.model,
                            "source_event_id": doc_id,
                            "plainText": text,
                            "embedded_at": firestore.SERVER_TIMESTAMP,
                        },
                        merge=False,
                    )
                processed += 1

    for snap in source.stream():
        if args.limit and processed >= args.limit:
            break

        data = snap.to_dict() or {}
        text = data.get("plainText")
        if not text or not str(text).strip():
            skipped += 1
            continue

        doc_id = snap.id
        if not args.no_skip_existing:
            existing = dest.document(doc_id).get()
            if existing.exists and (existing.to_dict() or {}).get("embedding") is not None:
                skipped += 1
                continue

        batch_rows.append((doc_id, str(text)))
        if len(batch_rows) >= BATCH_SIZE:
            flush_batch()
            if args.limit and processed >= args.limit:
                break

    flush_batch()

    print(
        f"Done. Embedded: {processed}, skipped: {skipped}, "
        f"source={args.source_collection!r} -> dest={args.embeddings_collection!r}",
    )


if __name__ == "__main__":
    main()
