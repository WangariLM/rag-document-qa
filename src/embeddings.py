# src/embeddings.py
# Responsible for: loading embedding model, creating FAISS index,
# embedding chunks and storing them in FAISS

import logging
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, EMBEDDING_DIM

# Set up logger for this module
logger = logging.getLogger(__name__)


def load_embedding_model() -> SentenceTransformer:
    """
    Load the pre-trained sentence embedding model.

    Returns:
        loaded SentenceTransformer model
    """
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Embedding model loaded successfully")
    return model


def create_faiss_index() -> faiss.IndexFlatIP:
    """
    Create an empty FAISS index for storing embeddings.
    Uses Inner Product (IP) which equals cosine similarity
    for normalised vectors.

    Returns:
        empty FAISS IndexFlatIP
    """
    logger.info(f"Creating FAISS index with dimension: {EMBEDDING_DIM}")
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    logger.info("FAISS index created successfully")
    return index


def normalise_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    Normalise embedding vectors to unit length.
    Required so that inner product equals cosine similarity.

    Args:
        embeddings: numpy array of shape (n, EMBEDDING_DIM)

    Returns:
        normalised embeddings of same shape
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalised = embeddings / norms
    return normalised.astype(np.float32)


def embed_and_store(
    chunks: list,
    index: faiss.IndexFlatIP,
    chunk_store: list,
    model: SentenceTransformer,
    batch_size: int = 32
) -> None:
    """
    Embed all chunks in batches and store in FAISS index.
    Also stores raw chunk text in chunk_store for retrieval.

    Args:
        chunks:      list of text chunks to embed
        index:       FAISS index to store vectors in
        chunk_store: list to store raw chunk text
        model:       loaded SentenceTransformer model
        batch_size:  number of chunks to embed at once

    Returns:
        None — modifies index and chunk_store in place
    """
    logger.info(f"Embedding {len(chunks)} chunks in batches of {batch_size}")

    for batch_start in range(0, len(chunks), batch_size):
        batch_end = min(batch_start + batch_size, len(chunks))
        batch = chunks[batch_start:batch_end]

        # Embed the batch
        batch_embeddings = model.encode(batch, show_progress_bar=False)

        # Normalise for cosine similarity
        batch_embeddings_normalised = normalise_embeddings(batch_embeddings)

        # Add to FAISS index
        index.add(batch_embeddings_normalised)

        # Store raw text in parallel list
        chunk_store.extend(batch)

        logger.info(f"Processed chunks {batch_start} to {batch_end} of {len(chunks)}")

    logger.info(f"Embedding complete — {index.ntotal} vectors stored in FAISS")
