# Advanced RAG System — Constitution of India

Production-oriented Retrieval-Augmented Generation system over the Constitution of India, with hybrid retrieval, reranking, grounded generation, evaluation, observability, API serving, and Docker support.

## Pipeline

```text
Constitution PDF
→ Article-aware structural chunking
→ MiniLM embeddings + BM25
→ Chroma Vector DB
→ Reciprocal Rank Fusion (RRF)
→ CrossEncoder reranking
→ Answerability check
→ Gemini grounded generation
→ Citation validation
→ Response
```

## Features

- Structural PDF ingestion with page/article metadata
- SentenceTransformer embeddings and persistent Chroma
- BM25 + vector hybrid retrieval
- Reciprocal Rank Fusion (RRF)
- CrossEncoder reranking
- Answerability detection
- Neighbor-chunk context expansion
- Gemini grounded generation
- Citation validation
- Retrieval, answerability, citation, and groundedness evaluation
- Threshold tuning and regression evaluation
- Latency, token, cost, cache, and failure observability
- Caching and retry handling
- FastAPI REST API
- Gradio interface
- Docker support

## Project Structure

```text
src/
├── ingestion.py
├── retrieval.py
├── generation.py
├── api.py
├── evaluate.py
├── retrieval_evaluation.py
├── groundedness_evaluation.py
├── citation_evaluation.py
├── threshold_tuning.py
├── regression_evaluation.py
├── observability.py
└── observability_report.py
```

## Run

```bash
pip install -r requirements.txt
python src/ingestion.py
python src/generation.py
```

Run the API:

```bash
uvicorn src.api:app --reload
```

Run with Docker:

```bash
docker build -t advanced-rag-system .
docker run -p 8000:8000 advanced-rag-system
```

## Tech Stack

`Python` `PyMuPDF` `SentenceTransformers` `ChromaDB` `BM25` `CrossEncoder` `Gemini` `FastAPI` `Docker`

## Core Idea

This project goes beyond a basic PDF-to-vector-database demo by measuring and improving retrieval quality, groundedness, answerability, citations, latency, cost, and reliability.
