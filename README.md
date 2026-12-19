# HR Policy Assistant (RAG)

- **Course:** Agentic AI — Batch 105
- **Instructor:** Sir Zeeshan Ali (P2P Clouds, Lahore, Pakistan)

## Problem Statement

Employees keep asking HR the same questions: how much leave they get, which days are office days, what expenses are reimbursed. This project answers such questions from policy documents using **retrieval-augmented generation (RAG)**: it finds the most relevant policy passages first, then either returns them or asks an LLM to write a short answer that cites them. Answers always come with their sources, and out-of-scope questions get "I could not find that" instead of a guess.

> **Note:** The company ("Brightpath Studio") and all policy text in `policies/` are fictional and written for coursework.

## Architecture

```
policies/*.md
     |  split by "## heading" into chunks (max ~700 chars)
     v
TF-IDF index (1-2 grams, English stop words)
     |
question --> cosine similarity --> top-3 chunks (score >= 0.10)
                                        |
                  +---------------------+----------------------+
                  |                                            |
        LLM_API_KEY set?                                 not set
   chunks + question -> LLM -> cited answer       best chunk returned as answer
                  |                                            |
                  +----------------> answer + sources <--------+
```

Retrieval uses TF-IDF so the project runs anywhere with no model downloads. Swapping in embeddings (for example `sentence-transformers` with FAISS) only requires replacing the `PolicyRetriever` class in `rag_core.py`.

## Files

| File | Purpose |
|------|---------|
| `rag_core.py` | Chunking, retriever, answer logic, optional LLM call |
| `ask.py` | Command-line questions |
| `app.py` | Streamlit web app |
| `evaluate.py` | Retrieval accuracy check on 10 questions |
| `policies/` | 5 sample policy documents |
| `.env.example` | Settings for the optional LLM |

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python evaluate.py
python ask.py "How many days of annual leave do I get?"
streamlit run app.py
```

## Optional: Use an LLM for Written Answers

1. Copy `.env.example` to `.env` (never commit `.env`).
2. Fill in `LLM_API_KEY`. For providers other than OpenAI, also set `LLM_BASE_URL` and `LLM_MODEL` to match your provider's documentation.
3. Restart the app. The sidebar will show "LLM (API key found)".

On Streamlit Community Cloud, put the same three values in **App settings → Secrets** instead of a file.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public).
2. Open https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Select this repo, branch `main`, main file `app.py`, then **Deploy**.

## Adding Your Own Documents

Add `.md` files to `policies/` using `# Title` and `## Section` headings. Each section becomes one retrievable chunk.
