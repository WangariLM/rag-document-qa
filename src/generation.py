# src/generation.py
# Responsible for: building prompts and calling the LLM
# Single responsibility — nothing else happens in this file

import time
import logging
import requests

from config import HF_MODEL, MAX_NEW_TOKENS, TEMPERATURE

# Set up logger for this module
logger = logging.getLogger(__name__)

# HuggingFace Inference API endpoint
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"


def build_prompt(query: str, retrieved_chunks: list) -> str:
    """
    Build a grounded prompt from the query and retrieved chunks.

    Args:
        query:            user's question
        retrieved_chunks: list of dicts from retrieval.py

    Returns:
        formatted prompt string ready for LLM
    """
    # Format retrieved chunks as numbered sources
    context_parts = []
    for i, result in enumerate(retrieved_chunks):
        context_parts.append(
            f"Source {i+1} (similarity: {result['similarity_score']:.4f}):\n"
            f"{result['chunk_text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful assistant that answers questions 
strictly based on the provided source passages.

Rules:
- If the answer is clearly in the sources, answer directly and cite which source
- If the sources are only partially relevant, say what you can find and note the limitation
- If the answer is not in the sources at all, say so honestly
- Never make up information not present in the sources
- Quote directly from the sources when useful

Sources:
{context}

Question: {query}

Answer:"""

    return prompt


def generate_answer(
    query: str,
    retrieved_chunks: list,
    hf_token: str
) -> str:
    """
    Generate a grounded answer using the HuggingFace Inference API.

    Args:
        query:            user's question
        retrieved_chunks: list of dicts from retrieval.py
        hf_token:         HuggingFace API token from environment

    Returns:
        generated answer as a string
    """
    logger.info(f"Generating answer for query: {query}")

    # Build the prompt
    prompt = build_prompt(query, retrieved_chunks)

    # Set up API call
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "return_full_text": False
        }
    }

    # Call HuggingFace Inference API
    start_time = time.time()

    try:
        response = requests.post(
            HF_API_URL,
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()

    except requests.exceptions.ConnectionError:
        logger.error("Could not connect to HuggingFace API")
        raise ConnectionError(
            "Could not reach HuggingFace API. "
            "Check your internet connection."
        )

    except requests.exceptions.Timeout:
        logger.error("HuggingFace API request timed out")
        raise TimeoutError(
            "HuggingFace API timed out after 30 seconds. "
            "The model may be loading — try again in 20 seconds."
        )

    except requests.exceptions.HTTPError as e:
        logger.error(f"HuggingFace API returned error: {e}")
        raise RuntimeError(
            f"HuggingFace API error: {e}. "
            "Check your API token and model name in config.py."
        )

    # Parse response
    elapsed = time.time() - start_time
    answer = response.json()[0]["generated_text"]

    logger.info(f"Answer generated in {elapsed:.2f} seconds")
    return answer.strip()


def generate_answer_mock(
    query: str,
    retrieved_chunks: list
) -> str:
    """
    Mock generation function for testing without API access.
    Returns retrieved chunks formatted as an answer.
    Used in CI/CD and testing environments.

    Args:
        query:            user's question
        retrieved_chunks: list of dicts from retrieval.py

    Returns:
        mock answer showing retrieved evidence
    """
    logger.info(f"Mock generation for query: {query}")

    context_parts = []
    for i, result in enumerate(retrieved_chunks):
        context_parts.append(
            f"Source {i+1} (similarity: {result['similarity_score']:.4f}):\n"
            f"{result['chunk_text'][:300]}..."
        )
    context = "\n\n".join(context_parts)

    return (
        f"[MOCK RESPONSE — API not available]\n\n"
        f"Query: {query}\n\n"
        f"Retrieved evidence:\n{context}"
    )
