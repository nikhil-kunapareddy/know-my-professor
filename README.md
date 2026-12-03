# Know My Professor

Ask a question about Northeastern faculty, courses or degree programs and get an
answer with citations.

**[Try it →](https://knowmyprof.web.app)**

---

> **Who at Khoury works on cryptography?**
>
> Several Khoury faculty work on cryptography:
>
> - **Daniel Wichs** — all aspects of modern cryptography, including homomorphic
>   encryption and outsourcing computation to the cloud **[2]**
> - **Zhengzhong Jin** — proof systems for delegating computation, with
>   blockchain applications **[3]**
> - **Cody Freitag** — cryptographic proof systems, blockchains, and quantum
>   threats to cryptographic protocols **[1]**
> - **Joshua Gancher** — cryptographic software and formal verification **[4]**
>
> *Sources: [1] Cody Freitag — biography · [2] Daniel Wichs — biography · …*

Every claim is numbered, and every number resolves to the section it came from.
If the data can't answer, it says so instead of guessing.

---

## How it works

```
OFFLINE: Cloud Run Jobs, on a schedule
  faculty directories ──┐
  faculty websites ─────┤
  publications, grants ─┼──► JSON in GCS ──► chunk ──► embed ──► Pinecone
  course catalog ───────┤                                        3 namespaces:
  term schedule ────────┤                                        people · courses · research
  degree programs ──────┘

ONLINE: POST /v1/chat
  question ──► embed ──► search each namespace (11 chunks each) ──► rerank ──► Claude ──► cited answer
```

A chunk is one section of one record: a professor's biography, a course's
description, one area of a degree's requirements. A citation therefore points at
a specific claim, not a whole page.

## Stack

| | |
|---|---|
| **Embeddings** | Mistral `mistral-embed-2312` (1024-d) |
| **Vector search** | Pinecone serverless, cosine, plus Pinecone's hosted reranker |
| **Generation** | Claude Opus 5 |
| **Extraction** | Claude for profile pages without structure, Gemini Flash Lite for faculty websites |
| **Serving** | FastAPI + Streamlit on Cloud Run, behind a Firebase Hosting page |
| **Refresh** | one Cloud Run Job per source, then an ingest Job that re-embeds only what changed |

Everything runs inside free tiers.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run serving/frontend/app.py    # talks to the live API — no keys needed
pytest tests/ -q                         # offline test suite — no keys needed
```

To run the backend yourself, put `MISTRAL_API_KEY`, `PINECONE_API_KEY` and
`ANTHROPIC_API_KEY` in a `.env` at the repo root.

## A few decisions worth explaining

**Queries and documents can't drift apart.** `embed_query()` calls the same
`embed_texts()` that ingest uses — one code path, so the two vector spaces are
the same by construction rather than by convention.

**Each corpus gets its own search slots.** People, courses and research live in
separate Pinecone namespaces, and each is searched for its own top 11. A course
description is *about a topic*, so in one shared list it outscores the bio of the
person who researches that topic and pushes them out.

**Adding a provider or a data source is one line.** Embedders, chat models,
rerankers and data sources are registries; ingest names no source and the API
names no provider, so neither changes when you add one.

**Mistakes fail loudly and early.** A chunk's text is hashed, so ingest
re-embeds only what changed; an embedder whose dimension doesn't match the index
refuses to start rather than failing halfway through an upsert.

**Answers are measured, not trusted.** A golden question set scores retrieval
and citations on every change, so "does this feel better?" becomes a number.

## Layout

```
core/           the RAG pipeline: retrieve → rerank → generate
preprocessing/  one folder per data source (scrape → JSON), chunking, ingest
shared/         config, settings, embeddings, the API contract
serving/        FastAPI backend · Streamlit frontend
evaluation/     golden questions + scoring
tests/          offline test suite
deploy/         one Dockerfile → eight jobs + two services; Firebase wrapper page
```
