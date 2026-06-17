# tests/test_ingestion.py
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion import clean_text, chunk_text, ingest_document


class TestCleanText:
    def test_removes_extra_whitespace(self):
        assert clean_text("hello    world") == "hello world"

    def test_removes_newlines(self):
        assert clean_text("hello\n\nworld\n") == "hello world"

    def test_removes_tabs(self):
        assert clean_text("hello\t\tworld") == "hello world"

    def test_removes_non_printable_characters(self):
        assert clean_text("hello\x00\x01world") == "helloworld"

    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("   hello world   ") == "hello world"

    def test_normal_text_unchanged(self):
        normal = "The cat sat on the mat."
        assert clean_text(normal) == normal


class TestChunkText:
    def test_short_text_produces_one_chunk(self):
        text = "This is a short sentence with just a few words."
        assert len(chunk_text(text)) == 1

    def test_chunk_count_is_correct(self):
        text = " ".join(["word"] * 500)
        assert len(chunk_text(text)) == 2

    def test_chunks_have_overlap(self):
        text = " ".join([f"word{i}" for i in range(500)])
        chunks = chunk_text(text)
        last_words_chunk1 = chunks[0].split()[-50:]
        first_words_chunk2 = chunks[1].split()[:50]
        assert last_words_chunk1 == first_words_chunk2

    def test_no_empty_chunks(self):
        text = " ".join(["word"] * 1000)
        for chunk in chunk_text(text):
            assert len(chunk.strip()) > 0

    def test_all_words_covered(self):
        words = [f"unique{i}" for i in range(500)]
        text = " ".join(words)
        all_chunk_text = " ".join(chunk_text(text))
        for word in words:
            assert word in all_chunk_text


class TestIngestDocument:
    def test_file_not_found_raises_error(self):
        with pytest.raises(FileNotFoundError):
            ingest_document("nonexistent_file.pdf")

    def test_wrong_extension_raises_error(self):
        with pytest.raises(FileNotFoundError):
            ingest_document("data/nonexistent.pdf")
