# tests/test_retrieval.py
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import load_embedding_model, create_faiss_index, embed_and_store
from src.retrieval import retrieve_chunks


@pytest.fixture(scope="module")
def pipeline():
    model = load_embedding_model()
    index = create_faiss_index()
    chunk_store = []

    test_chunks = [
        "Chekhov was a Russian playwright and short story writer.",
        "The cat sat on the mat in the garden.",
        "Machine learning models learn from data.",
        "Anton Chekhov wrote many famous letters to his family.",
        "Neural networks are inspired by the human brain."
    ]

    embed_and_store(test_chunks, index, chunk_store, model)

    return {
        "model": model,
        "index": index,
        "chunk_store": chunk_store,
        "test_chunks": test_chunks
    }


class TestRetrieveChunks:
    def test_returns_correct_number_of_results(self, pipeline):
        results = retrieve_chunks(
            "Who was Chekhov?", pipeline["index"],
            pipeline["chunk_store"], pipeline["model"], top_k=3
        )
        assert len(results) == 3

    def test_results_have_required_keys(self, pipeline):
        results = retrieve_chunks(
            "Who was Chekhov?", pipeline["index"],
            pipeline["chunk_store"], pipeline["model"], top_k=1
        )
        assert "chunk_text" in results[0]
        assert "similarity_score" in results[0]
        assert "chunk_index" in results[0]

    def test_similarity_scores_between_0_and_1(self, pipeline):
        results = retrieve_chunks(
            "Russian writer", pipeline["index"],
            pipeline["chunk_store"], pipeline["model"], top_k=3
        )
        for result in results:
            assert 0.0 <= result["similarity_score"] <= 1.0

    def test_results_sorted_by_similarity(self, pipeline):
        results = retrieve_chunks(
            "Chekhov letters family", pipeline["index"],
            pipeline["chunk_store"], pipeline["model"], top_k=3
        )
        scores = [r["similarity_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_relevant_chunk_is_top_result(self, pipeline):
        results = retrieve_chunks(
            "cat sitting on mat", pipeline["index"],
            pipeline["chunk_store"], pipeline["model"], top_k=1
        )
        assert "cat" in results[0]["chunk_text"].lower()

    def test_empty_index_raises_error(self, pipeline):
        empty_index = create_faiss_index()
        with pytest.raises(ValueError):
            retrieve_chunks("any query", empty_index, [], pipeline["model"], top_k=3)
