# Python scripts: embeddings and sentiment

This project includes two small CLI tools that work together: one copies accessibility event text from Firestore and stores OpenAI embeddings, and the second derives sentiment from those same vectors using a lightweight anchor-cosine method.

## Prerequisites

- **Python 3** with dependencies from `requirements.txt`:

  ```bash
  python -m venv .venv
  source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```

- **Firebase / Firestore**: a service account JSON with access to the relevant collections, or another Application Default Credentials setup your environment supports.

- **OpenAI API key** with access to the embedding model you use (default: `text-embedding-3-small`).

- **Environment**: create a `.env` file in the project root (optional but convenient) or export variables in your shell. The scripts use `python-dotenv` to load `.env` automatically.

### Required environment variables

| Variable | Purpose |
| -------- | ------- |
| `OPENAI_API_KEY` | OpenAI API key (required by both scripts). |
| `GOOGLE_APPLICATION_CREDENTIALS` | Path to your Firebase service account JSON. If unset, the Firebase Admin SDK may fall back to other ADC sources (e.g. `gcloud` login), depending on your machine. |

### Optional environment variables

| Variable | Default | Used by |
| -------- | ------- | ------- |
| `FIRESTORE_SOURCE_COLLECTION` | `accessibility_text_events` | `embed_plaintext.py` (source) |
| `FIRESTORE_EMBEDDINGS_COLLECTION` | `accessibility_text_embeddings` | both scripts (embeddings collection) |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | both scripts |

Collection names can be overridden per run with CLI flags; see each script’s `--help`.

---

## 1. `embed_plaintext.py` — text → vectors

**What it does**

- Streams every document from a **source** collection (by default `accessibility_text_events`).
- For each document, reads the `plainText` field. Empty or missing text is **skipped** (counted in the summary).
- Calls the OpenAI Embeddings API in **batches of 64** texts.
- Writes one document per source event into the **destinations** collection (by default `accessibility_text_embeddings`), using the **same document ID** as the source event so rows stay aligned.

**Fields written to each destination document** (non–dry-run)

- `embedding` — float vector from OpenAI
- `embedding_model` — model name used
- `source_event_id` — same as the document ID (and the source event’s ID)
- `plainText` — copy of the embedded string
- `embedded_at` — server timestamp

**Idempotence**

- By default, if a destination document already exists and has an `embedding` field, that event is **skipped** so you can re-run safely. Use `--no-skip-existing` to re-embed everything you process.

**Common CLI options**

| Flag | Meaning |
| ---- | ------- |
| `--source-collection` | Source Firestore collection. |
| `--embeddings-collection` | Destination collection for vectors. |
| `--model` | OpenAI embedding model name. |
| `--dry-run` | Call OpenAI and print what would be written; **does not** write to Firestore. |
| `--limit N` | Process at most `N` embeddings (0 = no limit). |
| `--no-skip-existing` | Re-embed even when `embedding` already exists. |

**Example**

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
export OPENAI_API_KEY="sk-..."

python embed_plaintext.py --limit 100
```

Dry run (no Firestore writes):

```bash
python embed_plaintext.py --dry-run --limit 5
```

---

## 2. `sentiment_from_embeddings.py` — vectors → sentiment labels

**What it does**

- Streams documents from the **embeddings** collection (default: `accessibility_text_embeddings` — the same collection `embed_plaintext.py` writes to).
- For each document that has an `embedding` array, it computes sentiment; documents **without** `embedding` are skipped.
- **Anchor method**: the script embeds a fixed set of **positive** and **negative** English phrases (three each) with the same OpenAI model, averages each set into a **centroid** vector, then compares each stored embedding to those centroids with **cosine similarity**.
- **Score**: `score = (cos_pos - cos_neg) / 2` so the result is roughly in a bounded range (not a formal probability).
- **Label**:
  - `positive` if `score > threshold`
  - `negative` if `score < -threshold`
  - `neutral` otherwise (default `threshold` = `0.05`)

**Fields merged onto the same document** (unless `--dry-run`)

- `sentiment_score` — float
- `sentiment_label` — `"positive"` | `"negative"` | `"neutral"`
- `sentiment_method` — e.g. `anchor_cosine:text-embedding-3-small`

If `embedding_model` on the document differs from the `--model` you pass, a **warning** is printed to stderr (the math still uses the stored vector).

**Common CLI options**

| Flag | Meaning |
| ---- | ------- |
| `--collection` | Embeddings collection to read and update. |
| `--model` | Must match (or be consistent with) the model used to create stored embeddings, for the anchor step. |
| `--dry-run` | Print `id`, score, label, and a text preview; **no** Firestore updates. |
| `--limit N` | Max documents to analyze (0 = all). |
| `--threshold` | Ne band around zero treated as `neutral` (default `0.05`). |

**Example**

```bash
python sentiment_from_embeddings.py
```

Preview without writing:

```bash
python sentiment_from_embeddings.py --dry-run --limit 20
```

---

## Typical order of operations

1. Ingest or sync accessibility text into the source collection (`plainText` on each doc).
2. Run **`embed_plaintext.py`** to fill `accessibility_text_embeddings` (or your chosen name).
3. Run **`sentiment_from_embeddings.py`** to add `sentiment_*` fields on those same embedding documents.

Re-running the second script is cheap relative to a full re-embed: it reuses Firestore vectors and only needs OpenAI to embed the short anchor lines once at startup (plus Firestore reads/writes for each document).

---

## Security note

The Firebase service account JSON is sensitive. Do not commit it. Point `GOOGLE_APPLICATION_CREDENTIALS` at a path outside the repo, or use a secret manager; keep `.json` key files in `.gitignore` if you store them inside the project tree.

---

## Help

```bash
python embed_plaintext.py --help
python sentiment_from_embeddings.py --help
```
