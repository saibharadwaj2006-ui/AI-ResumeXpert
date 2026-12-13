"""
Dual-Source RAG Pipeline
========================
Indexes BOTH the extracted Resume text and the target Job Description text
into a metadata-tagged vector store (`source: "resume"` vs. `source: "job_description"`).

Uses smoothed TF-IDF embeddings and cosine similarity for zero-overhead,
grounded context retrieval before Gemini AI coaching generation.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional


def split_into_chunks(
    text: str,
    chunk_size: int = 140,
    overlap: int = 30,
    source: str = "resume",
    start_chunk_id: int = 0,
) -> List[Dict]:
    """
    Split text into overlapping word chunks with source metadata tags.
    """
    if not text or not text.strip():
        return []

    words = text.split()
    chunks: List[Dict] = []
    start = 0
    chunk_id = start_chunk_id

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)

        chunks.append({
            "chunk_id": chunk_id,
            "source": source,
            "text": chunk_text,
            "word_count": len(chunk_words),
            "start_word": start,
            "end_word": end,
        })

        if end == len(words):
            break
        start = max(end - overlap, start + 1)
        chunk_id += 1

    return chunks


def tokenize(text: str) -> List[str]:
    """Tokenize text preserving technical tokens like python, c++, node.js."""
    text = (text or "").lower()
    text = re.sub(r"[^\w\s+#.-]", " ", text)
    tokens = [t.strip(".-") for t in text.split()]
    return [t for t in tokens if len(t) > 1]


def compute_tf(tokens: List[str]) -> Dict[str, float]:
    if not tokens:
        return {}
    counter = Counter(tokens)
    total = len(tokens)
    return {word: count / total for word, count in counter.items()}


def compute_idf(chunks: List[Dict]) -> Dict[str, float]:
    """
    Smoothed Inverse Document Frequency:
      IDF(word) = log((1 + N) / (1 + df)) + 1.0
    Prevents zero weights when a term appears in all chunks or in 1-chunk docs.
    """
    total_docs = len(chunks)
    if total_docs == 0:
        return {}

    word_doc_count: Dict[str, int] = {}
    for chunk in chunks:
        unique_words = set(tokenize(chunk["text"]))
        for word in unique_words:
            word_doc_count[word] = word_doc_count.get(word, 0) + 1

    return {
        word: math.log((1.0 + total_docs) / (1.0 + count)) + 1.0
        for word, count in word_doc_count.items()
    }


def compute_tfidf_vector(tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
    tf = compute_tf(tokens)
    return {word: tf_val * idf.get(word, 1.0) for word, tf_val in tf.items()}


def cosine_similarity(vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
    common_words = set(vec1.keys()) & set(vec2.keys())
    dot_product = sum(vec1[w] * vec2[w] for w in common_words)
    mag1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
    mag2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
    if mag1 == 0.0 or mag2 == 0.0:
        return 0.0
    return dot_product / (mag1 * mag2)


class SimpleVectorStore:
    """In-memory metadata-tagged TF-IDF vector store."""

    def __init__(self):
        self.chunks: List[Dict] = []
        self.vectors: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}
        self.is_indexed = False

    def index(self, chunks: List[Dict]):
        self.chunks = chunks
        self.idf = compute_idf(chunks)
        self.vectors = []
        for chunk in chunks:
            tokens = tokenize(chunk["text"])
            self.vectors.append(compute_tfidf_vector(tokens, self.idf))
        self.is_indexed = True
        return self

    def search(
        self, query: str, top_k: int = 3, source: Optional[str] = None
    ) -> List[Dict]:
        """
        Retrieve top-k chunks matching query, optionally filtered by
        `source` ('resume' or 'job_description').
        """
        if not self.is_indexed or not self.chunks:
            return []

        query_tokens = tokenize(query)
        query_vector = compute_tfidf_vector(query_tokens, self.idf)

        similarities = []
        for i, chunk_vector in enumerate(self.vectors):
            if source and self.chunks[i].get("source") != source:
                continue
            sim = cosine_similarity(query_vector, chunk_vector)
            similarities.append((i, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, sim_score in similarities[:top_k]:
            result = dict(self.chunks[idx])
            result["similarity_score"] = round(sim_score, 4)
            results.append(result)

        return results


class DualContextRAGPipeline:
    """
    Dual-source RAG pipeline indexing both Resume and Job Description chunks
    with explicit `source` metadata tags.
    """

    def __init__(self, resume_text: str, job_description: str = ""):
        self.resume_text = resume_text or ""
        self.job_description = job_description or ""
        self.vector_store = SimpleVectorStore()
        self.resume_chunk_count = 0
        self.jd_chunk_count = 0
        self.chunk_count = 0
        self._build_index()

    def _build_index(self):
        resume_chunks = split_into_chunks(
            self.resume_text,
            chunk_size=140,
            overlap=30,
            source="resume",
            start_chunk_id=0,
        )
        jd_chunks = split_into_chunks(
            self.job_description,
            chunk_size=120,
            overlap=25,
            source="job_description",
            start_chunk_id=len(resume_chunks),
        )
        all_chunks = resume_chunks + jd_chunks
        self.resume_chunk_count = len(resume_chunks)
        self.jd_chunk_count = len(jd_chunks)
        self.chunk_count = len(all_chunks)
        self.vector_store.index(all_chunks)

    def retrieve(
        self, query: str, top_k: int = 3, source: Optional[str] = None
    ) -> List[Dict]:
        return self.vector_store.search(query, top_k=top_k, source=source)

    def get_dual_context(self, query: str, top_k_per_source: int = 3) -> Dict[str, str]:
        """
        Retrieve balanced context separately from both Resume and Job Description
        so neither document crowds out the other.
        """
        resume_hits = self.retrieve(query, top_k=top_k_per_source, source="resume")
        jd_hits = self.retrieve(query, top_k=top_k_per_source, source="job_description")

        resume_ctx = "\n\n".join(hit["text"] for hit in resume_hits) or self.resume_text[:1200]
        jd_ctx = "\n\n".join(hit["text"] for hit in jd_hits) or self.job_description[:1000]

        return {
            "resume_context": resume_ctx,
            "jd_context": jd_ctx,
            "resume_chunks": resume_hits,
            "jd_chunks": jd_hits,
        }

    def get_context_for_query(self, query: str, top_k: int = 3) -> str:
        """
        Return formatted dual-source context string with [RESUME] and [JOB DESCRIPTION]
        labels (used both by Gemini prompts and the interactive RAG API endpoint).
        """
        dual = self.get_dual_context(query, top_k_per_source=top_k)
        parts = [f"[RESUME CONTEXT]\n{dual['resume_context']}"]
        if self.job_description.strip():
            parts.append(f"[JOB DESCRIPTION CONTEXT]\n{dual['jd_context']}")
        return "\n\n---\n\n".join(parts)

    def get_pipeline_info(self) -> Dict:
        return {
            "chunk_count": self.chunk_count,
            "resume_chunks": self.resume_chunk_count,
            "jd_chunks": self.jd_chunk_count,
            "resume_length": len(self.resume_text.split()),
            "jd_length": len(self.job_description.split()),
            "index_type": "Dual-Source TF-IDF Vector Store (Resume + JD)",
            "similarity_metric": "Cosine Similarity",
        }


# Backward-compatible alias
class ResumeRAGPipeline(DualContextRAGPipeline):
    """Backward-compatible alias supporting optional job_description."""
    pass
