# src/ingestion.py
# Responsible for: PDF extraction, text cleaning, chunking
# Single responsibility — nothing else happens in this file

import re
import logging
import pypdf

from config import CHUNK_SIZE, OVERLAP

# Set up logger for this module
logger = logging.getLogger(__name__)


def extract_text_from_pdf(filepath: str) -> str:
    """
    Extract raw text from a PDF file.
    
    Args:
        filepath: path to the PDF file
        
    Returns:
        raw text as a single string
        
    Raises:
        FileNotFoundError: if the PDF does not exist
        ValueError: if the PDF has no extractable text
    """
    logger.info(f"Extracting text from: {filepath}")
    
    try:
        reader = pypdf.PdfReader(filepath)
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        raise FileNotFoundError(f"Document not found: {filepath}")
    
    text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += page_text
            
    if not text.strip():
        logger.error(f"No extractable text found in: {filepath}")
        raise ValueError(f"No text could be extracted from: {filepath}")
    
    logger.info(f"Extracted {len(text)} characters from {len(reader.pages)} pages")
    return text


def clean_text(text: str) -> str:
    """
    Clean raw extracted text.
    Removes irregular whitespace and non-printable characters.
    
    Args:
        text: raw text from PDF extraction
        
    Returns:
        cleaned text string
    """
    logger.info("Cleaning extracted text")
    
    # Replace any sequence of whitespace with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Remove non-printable ASCII characters
    text = re.sub(r'[^\x20-\x7E]', '', text)
    
    cleaned = text.strip()
    logger.info(f"Cleaned text: {len(cleaned)} characters")
    return cleaned


def chunk_text(text: str) -> list:
    """
    Split text into overlapping chunks of fixed word count.
    
    Args:
        text: cleaned text string
        
    Returns:
        list of text chunks
    """
    logger.info(f"Chunking text with size={CHUNK_SIZE}, overlap={OVERLAP}")
    
    words = text.split()
    chunks = []
    start = 0
    
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        
        if end >= len(words):
            break
            
        start = end - OVERLAP
    
    logger.info(f"Created {len(chunks)} chunks")
    return chunks


def ingest_document(filepath: str) -> list:
    """
    Full ingestion pipeline for a single document.
    Runs extract → clean → chunk in sequence.
    
    Args:
        filepath: path to PDF file
        
    Returns:
        list of text chunks ready for embedding
    """
    logger.info(f"Starting ingestion pipeline for: {filepath}")
    
    raw_text = extract_text_from_pdf(filepath)
    cleaned_text = clean_text(raw_text)
    chunks = chunk_text(cleaned_text)
    
    logger.info(f"Ingestion complete — {len(chunks)} chunks ready for embedding")
    return chunks
