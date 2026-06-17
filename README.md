# RAG Document Q&A System

A retrieval-augmented generation system that lets you upload any PDF document and ask questions about it. Answers are grounded in the actual document content, with source citations and similarity scores for transparency.

## Why I built this

I wanted to understand RAG from first principles before using it in any "real" application, not just call an API and hope it works, but actually understand what happens at each step: how text becomes vectors, how a vector database finds relevant content, and how that content gets fed into an LLM to produce a grounded answer.

This project was built as part of my self-directed NLP curriculum (covering embeddings, transformers, BERT/GPT, and LLM fundamentals), and serves as a practical application of those concepts. I tested it end to end using a 500-page collection of Anton Chekhov's letters before generalising it into a clean, reusable pipeline.

## What it does

You give it a PDF. It:

1. Extracts and cleans the text
2. Splits it into overlapping chunks so context isn't lost at boundaries
3. Converts each chunk into a dense vector using a pre-trained sentence embedding model
4. Stores those vectors in a FAISS index for fast similarity search
5. When you ask a question, it embeds your question, finds the most semantically relevant chunks, and sends them to an LLM along with strict instructions to answer only from that evidence
6. Returns the answer along with the exact sources used and how confident the retrieval was

## Architecture
PDF Document

|

v

Text Extraction (pypdf)

|

v

Cleaning + Chunking (400 words, 50 word overlap)

|

v

Embedding (sentence-transformers, all-MiniLM-L6-v2)

|

v

FAISS Vector Index

|

v

[ Query comes in ] --> Embed query --> Search FAISS --> Top 3 chunks

|

v

Prompt construction (chunks + rules + question)

|

v

LLM Generation (HuggingFace Inference API)

|

v

Answer + Sources

## Project structure
rag-document-qa/

├── main.py                  Entry point, runs the interactive Q&A loop

├── config.py                All settings in one place

├── src/

│   ├── ingestion.py          PDF extraction, cleaning, chunking

│   ├── embeddings.py         Embedding model + FAISS index management

│   ├── retrieval.py          Query embedding + similarity search

│   └── generation.py         Prompt building + LLM calls

├── tests/                    30 tests covering all three modules

├── Dockerfile                Container definition

├── docker-compose.yml        Local deployment with volume persistence

└── .github/workflows/ci.yml  Automated testing on every push


## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-document-qa.git
cd rag-document-qa
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up your API key

Get a free token from [HuggingFace](https://huggingface.co/settings/tokens) (Read access is enough) and create a `.env` file: 
HF_TOKEN=hf_your-token-here
### 4. Run it

```bash
python main.py
```

You'll be prompted for a PDF path, then you can ask questions interactively.

### Or run it with Docker

```bash
docker-compose up --build
```

## Running tests

```bash
python -m pytest tests/ -v
```

30 tests across ingestion, retrieval, and generation. All passing.

## Design decisions worth explaining

**Why chunk with overlap?** Without overlap, an important sentence sitting right at a chunk boundary could get split in half, with neither chunk containing the complete thought. A 50-word overlap means anything important near a boundary appears fully in at least one chunk.

**Why FAISS instead of a managed vector database?** For a project this size, an in-memory FAISS index is simpler, faster to set up, and has zero external dependencies or signup requirements. It also makes the retrieval mechanics fully transparent rather than hidden behind a managed service.

**Why normalise embeddings before storing them?** FAISS's inner product search only equals cosine similarity when vectors are normalised to unit length. Skipping this step would let longer chunks dominate similarity scores simply because of their length, not their actual relevance.

**Why a mock generation function?** It lets the full pipeline be tested and demonstrated without depending on a live API call, and it's what the CI pipeline uses so tests don't fail due to network issues or rate limits in GitHub's runners.

## What I'd add with more time

- Support for multiple documents in one session, with per-document source attribution
- A simple web interface instead of the terminal loop
- Persistent FAISS index storage so documents don't need to be re-embedded every run and switch from FAISS to a production level vector db like Weaviate
- Swappable LLM backends (the generation module is already isolated enough to make this straightforward)

## About

Built as part of a self-directed deep learning and NLP curriculum, applying first-principles understanding of embeddings, vector search, and retrieval-augmented generation to a working system.

