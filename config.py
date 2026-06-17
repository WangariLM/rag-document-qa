# config.py
# Central configuration — change settings here, affects entire pipeline

# Document processing
CHUNK_SIZE = 400        # words per chunk
OVERLAP = 50            # words shared between consecutive chunks

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384     # output dimension of embedding model

# Retrieval
TOP_K = 3               # number of chunks to retrieve per query

# Generation
HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
MAX_NEW_TOKENS = 500
TEMPERATURE = 0.1       # low = factual, high = creative

# Logging
LOG_FILE = "logs/rag.log"
LOG_LEVEL = "INFO"
