# tests/test_generation.py
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generation import build_prompt, generate_answer_mock

SAMPLE_CHUNKS = [
    {
        "chunk_text": "Chekhov was a Russian playwright and short story writer.",
        "similarity_score": 0.89,
        "chunk_index": 0
    },
    {
        "chunk_text": "Anton Chekhov wrote many famous letters to his family.",
        "similarity_score": 0.76,
        "chunk_index": 3
    }
]


class TestBuildPrompt:
    def test_prompt_contains_query(self):
        query = "Who was Chekhov?"
        assert query in build_prompt(query, SAMPLE_CHUNKS)

    def test_prompt_contains_chunk_text(self):
        prompt = build_prompt("Who was Chekhov?", SAMPLE_CHUNKS)
        assert "Russian playwright" in prompt

    def test_prompt_contains_all_sources(self):
        prompt = build_prompt("Who was Chekhov?", SAMPLE_CHUNKS)
        assert "Source 1" in prompt
        assert "Source 2" in prompt

    def test_prompt_contains_similarity_scores(self):
        prompt = build_prompt("Who was Chekhov?", SAMPLE_CHUNKS)
        assert "0.8900" in prompt

    def test_prompt_is_string(self):
        assert isinstance(build_prompt("test query", SAMPLE_CHUNKS), str)

    def test_prompt_not_empty(self):
        assert len(build_prompt("test query", SAMPLE_CHUNKS)) > 0


class TestMockGeneration:
    def test_returns_string(self):
        result = generate_answer_mock("Who was Chekhov?", SAMPLE_CHUNKS)
        assert isinstance(result, str)

    def test_contains_mock_label(self):
        result = generate_answer_mock("Who was Chekhov?", SAMPLE_CHUNKS)
        assert "MOCK" in result

    def test_contains_query(self):
        query = "Who was Chekhov?"
        result = generate_answer_mock(query, SAMPLE_CHUNKS)
        assert query in result

    def test_contains_retrieved_text(self):
        result = generate_answer_mock("Who was Chekhov?", SAMPLE_CHUNKS)
        assert "Russian playwright" in result

    def test_empty_chunks_handled(self):
        result = generate_answer_mock("test query", [])
        assert isinstance(result, str)
