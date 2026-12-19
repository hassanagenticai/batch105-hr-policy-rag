"""Core retrieval-augmented question answering over HR policy documents.

Retrieval is TF-IDF cosine similarity (offline, no model downloads). If an
OpenAI-compatible API key is configured, the retrieved passages are passed to an
LLM to write the final answer; otherwise the best passages are returned directly.
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

POLICY_DIR = Path(__file__).parent / "policies"
MIN_SCORE = 0.10


@dataclass
class Chunk:
    source: str
    heading: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.source} > {self.heading}"


def load_chunks(folder: Path = POLICY_DIR, max_chars: int = 700) -> list:
    """Split every markdown file into section-based chunks."""
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        heading, buffer = "Overview", []

        def flush():
            body = "\n".join(buffer).strip()
            if not body:
                return
            current = ""
            for para in re.split(r"\n\s*\n", body):
                if current and len(current) + len(para) > max_chars:
                    chunks.append(Chunk(path.name, heading, current.strip()))
                    current = ""
                current += para + "\n\n"
            if current.strip():
                chunks.append(Chunk(path.name, heading, current.strip()))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                heading, buffer = line[3:].strip(), []
            elif line.startswith("# "):
                continue
            else:
                buffer.append(line)
        flush()
    return chunks


class PolicyRetriever:
    def __init__(self, chunks: list):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(f"{c.heading}. {c.text}" for c in chunks)

    def search(self, query: str, k: int = 3) -> list:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked]


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def _llm_answer(question: str, hits: list) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.getenv("LLM_BASE_URL") or None)
    context = "\n\n".join(f"[{i + 1}] ({c.label})\n{c.text}" for i, (c, _) in enumerate(hits))
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL") or "gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "You answer employee questions using ONLY the policy excerpts provided. "
                "Cite excerpts like [1]. If the answer is not in the excerpts, say you could not find it.",
            },
            {"role": "user", "content": f"Policy excerpts:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content.strip()


def answer_question(question: str, retriever: PolicyRetriever, k: int = 3, use_llm: bool = True) -> dict:
    hits = [(c, s) for c, s in retriever.search(question, k) if s >= MIN_SCORE]
    if not hits:
        return {"answer": "I could not find that in the policy documents.", "sources": [], "mode": "no_match"}
    sources = [{"source": c.label, "score": round(s, 3), "text": c.text} for c, s in hits]
    if use_llm and llm_configured():
        try:
            return {"answer": _llm_answer(question, hits), "sources": sources, "mode": "llm"}
        except Exception as exc:  # fall back so the app keeps working
            note = f"(LLM unavailable: {type(exc).__name__}. Showing the best matching policy text.)\n\n"
            return {"answer": note + hits[0][0].text, "sources": sources, "mode": "extractive"}
    return {"answer": hits[0][0].text, "sources": sources, "mode": "extractive"}


def build_retriever() -> PolicyRetriever:
    return PolicyRetriever(load_chunks())
