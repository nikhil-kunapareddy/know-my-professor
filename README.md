# Know My Professor

An AI assistant that answers questions about Northeastern University faculty and
courses, with a citation for every claim.

**[Try it → knowmyprof.web.app](https://knowmyprof.web.app)**

Ask *"Who works on cryptography?"* or *"Who teaches Compilers?"* and get an
answer built from real faculty profiles, websites, publications, grants, the
course catalog and the current class schedule. If the data can't answer, it says
so instead of guessing.

## How it works

![System design](assets/system-design.png)

- **Refresh (monthly):** scheduled jobs collect public data, split it into
  ~29,000 passages, and store them as vectors in Pinecone.
- **Answer (every question):** the question is matched against those passages,
  the best ones are reranked, and Claude writes an answer citing each source.

## Tech stack

Python · FastAPI · Streamlit · Google Cloud Run · Cloud Build CI/CD · Pinecone ·
Mistral embeddings · Claude · Gemini

## Highlights

- **Measured, not guessed:** retrieval and answers are scored against a set of
  test questions. Adding a reranker raised ranking quality (MRR) from 0.85 to 0.90.
- **Production setup on free-tier cloud:** automatic deploys from `main`,
  scheduled data refresh, and re-embedding only the text that changed. Hosting
  runs on GCP, Pinecone and Firebase free tiers.
- **Easy to extend:** a new AI provider or data source is one class plus one
  line to register it.

## Run locally

```bash
pip install -r requirements.txt
streamlit run serving/frontend/app.py   # uses the live API, no keys needed
pytest tests/ -q                        # offline tests
```
