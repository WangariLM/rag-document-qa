# main.py
# Entry point for the RAG Document Q&A system
# Ties all modules together into one pipeline

import os
import sys
import logging

from dotenv import load_dotenv

from config import LOG_FILE, LOG_LEVEL
from src.ingestion import ingest_document
from src.embeddings import load_embedding_model, create_faiss_index, embed_and_store
from src.retrieval import retrieve_chunks
from src.generation import generate_answer, generate_answer_mock


def setup_logging():
    """
    Configure logging for the entire application.
    Logs to both terminal and log file simultaneously.
    """
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)

    # Set up logging format
    log_format = "%(asctime)s %(levelname)-8s %(name)s — %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=log_format,
        datefmt=date_format,
        handlers=[
            # Write to log file
            logging.FileHandler(LOG_FILE),
            # Also print to terminal
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info("Logging initialised")
    return logger


def load_environment():
    """
    Load environment variables from .env file.
    Validates that required variables are present.

    Returns:
        dict of environment variables

    Raises:
        EnvironmentError: if required variables are missing
    """
    load_dotenv()

    hf_token = os.getenv("HF_TOKEN")

    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN not found. "
            "Add your HuggingFace token to the .env file: "
            "HF_TOKEN=hf_your-token-here"
        )

    return {"hf_token": hf_token}


def build_pipeline(document_path: str) -> tuple:
    """
    Build the RAG pipeline for a given document.
    Runs ingestion, embedding, and FAISS indexing.

    Args:
        document_path: path to the PDF document

    Returns:
        tuple of (index, chunk_store, embedding_model)
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Building RAG pipeline for: {document_path}")

    # Step 1 — load embedding model
    embedding_model = load_embedding_model()

    # Step 2 — create empty FAISS index
    index = create_faiss_index()
    chunk_store = []

    # Step 3 — ingest document
    chunks = ingest_document(document_path)

    # Step 4 — embed and store chunks
    embed_and_store(chunks, index, chunk_store, embedding_model)

    logger.info("RAG pipeline ready")
    return index, chunk_store, embedding_model


def ask(
    query: str,
    index,
    chunk_store: list,
    embedding_model,
    hf_token: str,
    use_mock: bool = False
) -> dict:
    """
    Ask a question against the ingested document.

    Args:
        query:           user's question
        index:           FAISS index
        chunk_store:     list of raw chunk texts
        embedding_model: loaded SentenceTransformer
        hf_token:        HuggingFace API token
        use_mock:        if True, use mock generation (no API call)

    Returns:
        dict containing answer and retrieved sources
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Processing query: {query}")

    # Retrieve relevant chunks
    retrieved = retrieve_chunks(query, index, chunk_store, embedding_model)

    # Generate answer
    if use_mock:
        answer = generate_answer_mock(query, retrieved)
    else:
        answer = generate_answer(query, retrieved, hf_token)

    return {
        "query": query,
        "answer": answer,
        "sources": retrieved
    }


def main():
    """
    Main entry point.
    Runs an interactive Q&A session on a document.
    """
    # Set up logging
    logger = setup_logging()
    logger.info("Starting RAG Document Q&A System")

    # Load environment variables
    try:
        env = load_environment()
    except EnvironmentError as e:
        print(f"\nConfiguration error: {e}")
        sys.exit(1)

    # Get document path from user
    print("\n" + "="*50)
    print("RAG Document Q&A System")
    print("="*50)

    document_path = input("\nEnter path to your PDF document: ").strip()

    if not os.path.exists(document_path):
        print(f"Error: File not found: {document_path}")
        sys.exit(1)

    # Build pipeline
    print("\nIngesting document — please wait...")
    try:
        index, chunk_store, embedding_model = build_pipeline(document_path)
    except Exception as e:
        print(f"Error building pipeline: {e}")
        sys.exit(1)

    print(f"\nDocument ready. {index.ntotal} chunks indexed.")
    print("Type 'quit' to exit.\n")

    # Interactive Q&A loop
    while True:
        query = input("Your question: ").strip()

        if not query:
            continue

        if query.lower() in ["quit", "exit", "q"]:
            print("Goodbye.")
            logger.info("Session ended by user")
            break

        try:
            result = ask(
                query=query,
                index=index,
                chunk_store=chunk_store,
                embedding_model=embedding_model,
                hf_token=env["hf_token"],
                use_mock=False
            )

            print(f"\nAnswer:\n{result['answer']}")
            print(f"\nSources used:")
            for i, source in enumerate(result["sources"]):
                print(
                    f"  Source {i+1} "
                    f"(similarity: {source['similarity_score']:.4f}): "
                    f"{source['chunk_text'][:100]}..."
                )
            print()

        except Exception as e:
            logger.error(f"Error processing query: {e}")
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
