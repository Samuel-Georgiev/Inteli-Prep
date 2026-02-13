"""
RAG vector store for interview mistake history.

Uses ChromaDB (persistent) + sentence-transformers embeddings to store
candidate interactions and retrieve semantically similar past mistakes
to inject into the system prompt for personalized feedback.

Usage:
    from agent.rag.vector_store import InterviewMemory
    mem = InterviewMemory()
    mem.store_interaction("Two Sum", "def sol(n): return n", "missed edge case", "logic")
    similar = mem.retrieve_similar_mistakes("Two Sum", "def f(a): return a[0]")
"""

from __future__ import annotations

import os
import time
import uuid
from typing import List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

_DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "db")
_COLLECTION_NAME = "candidate_mistakes"
_EMBED_MODEL = "all-MiniLM-L6-v2"

# Error types that are useful context (logic/algorithmic mistakes).
# Syntax errors are filtered out  - they don't help personalize deeper feedback.
_USEFUL_ERROR_TYPES = {"logic", "complexity", "edge_case", "algorithm", "timeout"}


class InterviewMemory:
    """
    Persistent vector store for candidate interview history.

    Each stored interaction is a (question, code, error_type) triple.
    Retrieval returns the top-k most semantically similar past mistakes,
    filtered to exclude syntax-only errors.
    """

    def __init__(self, db_path: str | None = None):
        db_path = db_path or os.environ.get("INTERVIEW_DB_PATH", _DEFAULT_DB_PATH)
        os.makedirs(db_path, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = SentenceTransformer(_EMBED_MODEL)

    def store_interaction(
        self,
        question: str,
        user_code: str,
        feedback: str,
        error_type: str,
        candidate_id: str = "default",
    ) -> None:
        """
        Persist a candidate interaction for future retrieval.

        Args:
            question:     The interview question that was asked.
            user_code:    The code the candidate submitted.
            feedback:     The feedback/evaluation that was generated.
            error_type:   Category of mistake: "logic", "complexity", "edge_case",
                          "algorithm", "timeout", or "syntax".
            candidate_id: Identifier for the candidate (default: "default").
        """
        document = (
            f"Question: {question}\n"
            f"Candidate code: {user_code}\n"
            f"Feedback: {feedback}"
        )
        self._collection.add(
            documents=[document],
            metadatas=[{
                "error_type": error_type,
                "candidate_id": candidate_id,
                "timestamp": time.time(),
            }],
            ids=[str(uuid.uuid4())],
        )

    def retrieve_similar_mistakes(
        self,
        current_question: str,
        current_code: str,
        candidate_id: str = "default",
        n_results: int = 3,
    ) -> List[str]:
        """
        Retrieve past mistakes semantically similar to the current submission.

        Filters out "syntax" error_type entries  - only logic/algorithm mistakes
        are useful context for generating personalized feedback.

        Returns a list of document strings (empty list if store is empty).
        """
        total = self._collection.count()
        if total == 0:
            return []

        query_text = f"{current_question}\n{current_code}"

        # Build where clause to filter by candidate and exclude syntax errors.
        where: dict = {
            "$and": [
                {"candidate_id": {"$eq": candidate_id}},
                {"error_type": {"$nin": ["syntax"]}},
            ]
        }

        # ChromaDB requires n_results <= total documents.
        safe_n = min(n_results, total)

        try:
            results = self._collection.query(
                query_texts=[query_text],
                n_results=safe_n,
                where=where,
            )
            docs = results.get("documents", [[]])[0]
            return docs if docs else []
        except Exception:
            # If filtered query returns nothing (no matching metadata), fall back
            # to unfiltered retrieval so the agent always has some context.
            try:
                results = self._collection.query(
                    query_texts=[query_text],
                    n_results=safe_n,
                )
                return results.get("documents", [[]])[0] or []
            except Exception:
                return []

    def clear(self, candidate_id: str | None = None) -> None:
        """Delete stored interactions. Clears all if candidate_id is None."""
        if candidate_id is None:
            self._client.delete_collection(_COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            results = self._collection.get(where={"candidate_id": {"$eq": candidate_id}})
            ids = results.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
