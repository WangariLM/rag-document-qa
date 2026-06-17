# src/retrieval.py
# Responsible for: embedding queries and searching FAISS index
# Single responsibility — nothing else happens in this file

import logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.embeddings import normalise_embeddings
from config import TOP_K

# Set up logger for this module
logger = logging.getLogger(__name__)


def retrieve_chunks(
    query: str,
    index: faiss.IndexFlatIP,
    chunk_store: list,
    model: SentenceTransformer,
    top_k: int = TOP_K
) -> list:
    """
    Retrieve the most relevant chunks for a given query.

    Steps:
        1. Embed the query into a vector
        2. Normalise the query vector
        3. Search FAISS for top_k most similar vectors
        4. Return the corresponding chunk texts with scores

    Args:
        query:       user's question as a string
        index:       FAISS index containing chunk embeddings
        chunk_store: parallel list of raw chunk texts
        model:       loaded SentenceTransformer model
        top_k:       number of chunks to retrieve

    Returns:
        list of dicts, each containing:
            chunk_text:       the raw text of the chunk
            similarity_score: cosine similarity to query (0 to 1)
            chunk_index:      position in chunk_store
    """
    logger.info(f"Retrieving top {top_k} chunks for query: {query}")

    if index.ntotal == 0:
        logger.error("FAISS index is empty — no documents have been ingested")
        raise ValueError("No documents in index. Please ingest a document first.")

    # Step 1 — embed the query
    query_embedding = model.encode([query])

    # Step 2 — normalise
    query_normalised = normalise_embeddings(query_embedding)

    # Step 3 — search FAISS
    similarities, indices = index.search(query_normalised, top_k)

    # Step 4 — build results
    retrieved = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            # FAISS returns -1 when fewer results than top_k exist
            continue

        retrieved.append({
            "chunk_text": chunk_store[idx],
            "similarity_score": float(similarities[0][i]),
            "chunk_index": int(idx)
        })

    logger.info(
        f"Retrieved {len(retrieved)} chunks — "
        f"top similarity: {retrieved[0]['similarity_score']:.4f}"
    )

    return retrieved
