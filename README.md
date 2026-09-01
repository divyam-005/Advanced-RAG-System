# Production-Grade RAG System for the Constitution of India

A production-oriented Retrieval-Augmented Generation (RAG) system built
over the Constitution of India.

This project goes beyond a basic **PDF → Vector DB → LLM** demo. It
implements structural ingestion, hybrid retrieval, reranking,
answerability detection, grounded generation, citation validation,
evaluation, observability, caching, retries, regression testing,
FastAPI, Gradio, and Docker.

The goal is to build a RAG system whose **retrieval quality, generation
quality, latency, cost, and reliability can be measured and improved**.

------------------------------------------------------------------------

## Features

-   Structural PDF ingestion with article and page metadata
-   SentenceTransformer embeddings
-   Persistent Chroma vector database
-   BM25 lexical retrieval
-   Hybrid retrieval using Reciprocal Rank Fusion (RRF)
-   CrossEncoder reranking
-   Answerability detection using reranker scores
-   Neighbor-chunk expansion for context
-   Gemini-based grounded answer generation
-   Structured JSON responses
-   Application-side citation validation
-   Retrieval evaluation using Recall@K
-   Answerability evaluation using Accuracy, Precision, Recall, and F1
-   Citation accuracy evaluation
-   Groundedness evaluation
-   Answerability-threshold tuning
-   Latency, token, cost, cache, and failure observability
-   Exact-query response caching
-   Retry handling with exponential backoff
-   Retrieval regression gates for CI
-   FastAPI REST API
-   Gradio interface
-   Docker support

------------------------------------------------------------------------

## Architecture

### Offline Ingestion

``` text
Constitution PDF
      ↓
PyMuPDF
      ↓
Article-aware structural chunking
      ↓
Chunk metadata
(chunk_id, page, article, text)
      ↓
 ┌──────────────┬───────────────┐
 ↓                              ↓
MiniLM embeddings          Tokenized text
 ↓                              ↓
Chroma Vector DB             BM25 Index
```

### Online Query Pipeline

``` text
User Question
      ↓
Response Cache
      ↓ cache miss
Hybrid Retrieval
 ┌───────────────┬───────────────┐
 ↓                               ↓
Vector Search                   BM25
 ↓                               ↓
 └───────────────┬───────────────┘
                 ↓
       Reciprocal Rank Fusion
                 ↓
          CrossEncoder Reranker
                 ↓
          Answerability Check
             /          \
           NO            YES
           ↓              ↓
    Reject safely     Build Context
                          ↓
                        Gemini
                          ↓
                  Structured JSON
                          ↓
                 Citation Validation
                          ↓
                       Response
```

------------------------------------------------------------------------

## Tech Stack

  Component           Technology
  ------------------- ----------------------------------------
  Language            Python
  PDF Processing      PyMuPDF
  Text Splitting      RecursiveCharacterTextSplitter
  Embeddings          `all-MiniLM-L6-v2`
  Vector Database     Chroma
  Lexical Retrieval   BM25 (`rank_bm25`)
  Hybrid Fusion       Reciprocal Rank Fusion
  Reranker            `cross-encoder/ms-marco-MiniLM-L-6-v2`
  LLM                 Gemini 2.5 Flash-Lite
  API                 FastAPI
  UI                  Gradio
  Containerization    Docker
  CI                  GitHub Actions

------------------------------------------------------------------------

## Structural Document Ingestion

The source document is the Constitution of India PDF. Instead of
treating it as plain text, the ingestion pipeline preserves useful
structural metadata.

Article headings are detected using:

``` python
r"^\s*(\d+[A-Z]?)\.\s+"
```

Each chunk contains metadata similar to:

``` python
{
    "chunk_id": "chunk_000123",
    "text": "...",
    "page_number": 28,
    "article": "Article 58",
    "document": "..."
}
```

Current chunking configuration:

``` python
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
```

After chunking, text is embedded and stored in Chroma, while the same
structural chunks are used to build the BM25 index.

------------------------------------------------------------------------

## Hybrid Retrieval

The system uses two complementary retrieval strategies.

**Vector search** uses:

``` python
SentenceTransformer("all-MiniLM-L6-v2")
```

to retrieve semantically similar chunks from Chroma.

**BM25** retrieves chunks using lexical similarity and is useful for
exact words, names, and constitutional terminology.

The two rankings are combined with Reciprocal Rank Fusion:

``` text
Vector Ranking
      +
BM25 Ranking
      ↓
     RRF
      ↓
Combined candidates
```

RRF combines rankings without requiring raw BM25 and vector scores to be
directly comparable.

------------------------------------------------------------------------

## CrossEncoder Reranking

The fused candidates are reranked using:

``` python
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
```

The CrossEncoder evaluates the query and candidate chunk together and
produces a stronger relevance score.

Current configuration:

``` python
RETRIEVAL_TOP_K = 20
RERANK_TOP_K = 20
```

An evaluation experiment showed why this matters. Reducing
`RERANK_TOP_K` to 10 excluded the relevant Article 57 candidate for the
re-election question and reduced retrieval quality. Keeping 20 allowed
the reranker to evaluate and promote that source.

------------------------------------------------------------------------

## Answerability Detection

The system does not automatically send every query to Gemini.

The top reranker score is used as an answerability signal:

``` python
MIN_BEST_SCORE = -6.0
```

``` text
Best reranker score >= threshold
        ↓
      Answerable

Best reranker score < threshold
        ↓
     Not answerable
```

If the question is not answerable, the system returns:

``` text
The answer is not available in the provided document.
```

This reduces unsupported generation and unnecessary LLM calls.

------------------------------------------------------------------------

## Context Construction

The system separates the number of retrieved candidates from the amount
of context sent to Gemini.

``` python
CONTEXT_TOP_K = 2
NEIGHBOR_CHUNKS = 1
```

Top reranked chunks are selected and nearby chunks from the same Article
can be added to preserve continuity. Selected chunks are sorted back
into document order before context construction.

This balances retrieval coverage against prompt size, latency, and cost.

------------------------------------------------------------------------

## Grounded Generation

Gemini is instructed to:

-   use only retrieved context
-   avoid outside knowledge
-   avoid inventing facts
-   cite only retrieved chunk IDs
-   avoid generating article/page metadata itself
-   return structured JSON

Example:

``` json
{
  "answer": "The minimum age required to become President of India is 35 years.",
  "citations": [
    {
      "chunk_id": "chunk_000123"
    }
  ]
}
```

------------------------------------------------------------------------

## Citation Validation

LLM output is not trusted blindly.

Python verifies that every cited chunk:

1.  appeared in the retrieved results
2.  exists in the structural chunk lookup

The application then derives the Article and page from trusted chunk
metadata.

``` text
Gemini citation
      ↓
Retrieved chunk?
      ↓
Known chunk?
      ↓
Trusted metadata
      ↓
Validated citation
```

Only answers with valid citations are stored in the response cache.

------------------------------------------------------------------------

## Evaluation

The project evaluates different stages independently so failures are
easier to diagnose.

### Retrieval Evaluation

The golden dataset contains a question, expected Article, and expected
page. A source is correct only when both Article and page match.

Current benchmark:

  Metric        Result
  ----------- --------
  Recall@1      71.43%
  Recall@3      85.71%
  Recall@5        100%
  Recall@10       100%

Recall@K measures how often the expected source appears somewhere within
the top K reranked results.

### Answerability Evaluation

The dataset contains answerable Constitution questions and unrelated
questions that should be rejected.

Metrics:

``` text
TP / TN / FP / FN
Accuracy
Precision
Recall
F1 Score
```

### Threshold Tuning

Multiple reranker-score thresholds are evaluated against the labeled
answerability dataset. This allows the answerability threshold to be
selected empirically rather than arbitrarily.

### Citation Evaluation

Generated citations are compared against expected Article/page
references.

Metrics include:

``` text
Correct citations
Incorrect citations
Missing citations
Citation accuracy
```

### Groundedness Evaluation

A separate Gemini evaluator receives the question, generated answer, and
retrieved context and judges whether every factual claim is supported by
that context.

Example:

``` json
{
  "grounded": true,
  "reason": "The answer is supported by the retrieved context."
}
```

------------------------------------------------------------------------

## Regression Testing

Retrieval quality gates protect against silent regressions.

``` text
Recall@1  >= 70%
Recall@3  >= 80%
Recall@5  >= 80%
Recall@10 >= 80%
```

The regression script exits with a non-zero status if any gate fails,
making it suitable for CI.

This is useful when changing chunking, embeddings, retrieval parameters,
reranking, or fusion logic.

------------------------------------------------------------------------

## Observability

Each RAG request is written as a structured JSON trace to:

``` text
rag_traces.jsonl
```

The system tracks:

``` text
Latency
- vector search
- BM25
- RRF
- reranking
- answerability
- context building
- retrieval total
- generation
- citation validation
- end-to-end latency

Usage
- input tokens
- output tokens
- total tokens
- estimated LLM cost

Quality
- answerability
- reranker scores
- citation validity

Reliability
- success
- rejected
- cached
- failed
- failure rate

Cache
- hits
- misses
- hit rate
```

The report also calculates average, P50, P95, and P99 latency.

------------------------------------------------------------------------

## Caching

The current implementation uses an exact-query in-memory cache.

``` python
cache_key = question.strip().lower()
```

``` text
Question
   ↓
Cache lookup
  /        \
HIT        MISS
 ↓           ↓
Return      Full RAG
cached      pipeline
answer
```

A cache hit skips retrieval, reranking, and Gemini generation.

The current cache is intentionally lightweight and disappears when the
process restarts. A distributed production deployment could use a shared
cache such as Redis.

------------------------------------------------------------------------

## Reliability

Gemini generation includes retry handling with exponential backoff.

``` python
MAX_RETRIES = 3
```

Conceptually:

``` text
Gemini call
    ↓ failure
wait 1 second
    ↓
retry
    ↓ failure
wait 2 seconds
    ↓
retry
```

After retries are exhausted, the request is recorded as failed.

Production extensions could include explicit timeouts, selective
retries, jitter, circuit breakers, fallback models, and graceful
degradation.

------------------------------------------------------------------------

## API

The pipeline is exposed through FastAPI.

Run:

``` bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Interactive API documentation:

``` text
http://localhost:8000/docs
```

------------------------------------------------------------------------

## Gradio UI

Run the lightweight UI with:

``` bash
python app.py
```

The UI is intentionally simple because the focus of this project is RAG
engineering, evaluation, and production behavior rather than frontend
development.

------------------------------------------------------------------------

## Project Structure

``` text
project/
│
├── data/
│   └── documents/
│       └── constitution_of_india.pdf
│
├── src/
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── api.py
│   ├── observability.py
│   ├── observability_report.py
│   ├── retrieval_evaluation.py
│   ├── evaluation_queries.py
│   ├── citation_evaluation.py
│   ├── groundedness_evaluation.py
│   ├── regression_evaluation.py
│   └── threshold_tuning.py
│
├── chroma_db_structural/
├── chunks_structural.pkl
├── rag_traces.jsonl
├── app.py
├── requirements.txt
├── Dockerfile
└── README.md
```

------------------------------------------------------------------------

## Installation

Clone the repository:

``` bash
git clone <repository-url>
cd <repository-name>
```

Create a virtual environment:

``` bash
python -m venv .venv
```

Windows:

``` bash
.venv\Scripts\activate
```

macOS/Linux:

``` bash
source .venv/bin/activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## Environment Configuration

Create a `.env` file:

``` text
GEMINI_API_KEY=your_api_key
```

Never commit `.env` or API keys to source control.

------------------------------------------------------------------------

## Build the Index

Run:

``` bash
python -m src.ingestion
```

This performs:

``` text
PDF parsing
    ↓
Structural chunking
    ↓
Metadata extraction
    ↓
Embedding generation
    ↓
Chroma indexing
    ↓
Chunk persistence
```

------------------------------------------------------------------------

## Run the Application

Interactive Python mode:

``` bash
python -m src.generation
```

FastAPI:

``` bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Gradio:

``` bash
python app.py
```

------------------------------------------------------------------------

## Run Evaluations

Retrieval:

``` bash
python -m src.retrieval_evaluation
```

Answerability:

``` bash
python -m src.evaluation_queries
```

Citation accuracy:

``` bash
python -m src.citation_evaluation
```

Groundedness:

``` bash
python -m src.groundedness_evaluation
```

Threshold tuning:

``` bash
python -m src.threshold_tuning
```

Regression evaluation:

``` bash
python -m src.regression_evaluation
```

Observability report:

``` bash
python -m src.observability_report
```

------------------------------------------------------------------------

## Docker

Build:

``` bash
docker build -t production-rag .
```

Run:

``` bash
docker run --env-file .env -p 8000:8000 production-rag
```

Then open:

``` text
http://localhost:8000/docs
```

------------------------------------------------------------------------

## Key Engineering Decisions

**Hybrid retrieval instead of vector-only retrieval:** semantic and
lexical retrieval provide complementary signals.

**RRF for fusion:** BM25 and vector scores are not naturally comparable,
so rankings are fused instead of raw scores.

**CrossEncoder reranking:** expensive but stronger relevance scoring is
applied only after broad first-stage retrieval.

**Answerability before generation:** low-relevance questions can be
rejected before spending an LLM call.

**Application-side citation validation:** the model proposes citations;
deterministic Python code verifies them.

**Small final context:** retrieval breadth is kept separate from the
amount of text sent to the LLM.

**Independent evaluation layers:** retrieval, answerability,
groundedness, and citation correctness measure different failure modes.

**Regression gates:** retrieval quality is treated as a testable
property in CI.

------------------------------------------------------------------------

## Production Architecture

The current project intentionally uses lightweight local infrastructure.
At larger scale, the architecture could evolve into:

``` text
Users
  ↓
Authentication
  ↓
Rate Limiting
  ↓
Load Balancer
  ↓
Stateless FastAPI Replicas
  ↓
Shared Cache
  ↓
Hybrid Retrieval
 ┌─────────────┬─────────────┐
 ↓                           ↓
Vector Search            Lexical Search
 └─────────────┬─────────────┘
               ↓
              RRF
               ↓
            Reranker
               ↓
              LLM
```

Document ingestion could run separately:

``` text
Documents
   ↓
Object Storage
   ↓
Job Queue
   ↓
Ingestion Workers
   ↓
Parse → Chunk → Embed → Index
```

This separates latency-sensitive online querying from expensive
background ingestion.

------------------------------------------------------------------------

## Production Security

For a private enterprise corpus, document permissions should be enforced
during retrieval.

Chunks could carry metadata such as:

``` text
tenant
department
classification
allowed roles/groups
document ACL
```

Authenticated user permissions would be applied to both vector and
lexical retrieval.

``` text
User permissions
       ↓
 ┌─────┴─────┐
 ↓           ↓
Vector      Lexical
filter      filter
 └─────┬─────┘
       ↓
Authorized chunks only
       ↓
Reranking
       ↓
LLM
```

The LLM should never receive documents that the user is not authorized
to retrieve.

Other production controls include secret management, input limits, file
validation, rate limiting, output validation, and least-privilege
access.

------------------------------------------------------------------------

## Failure and Degradation Strategy

Different dependencies have different failure behavior.

**Cache unavailable:** bypass cache and run the normal RAG pipeline.

**Vector search unavailable:** a production version could temporarily
use BM25-only retrieval.

**BM25 unavailable:** vector-only retrieval could be used temporarily.

**Both retrieval systems unavailable:** fail safely rather than sending
an ungrounded question directly to the LLM.

**Gemini unavailable:** retry transient failures and then return a
controlled failure or product-specific degraded response.

**One API instance crashes:** a load balancer can route requests to
healthy stateless replicas while the platform replaces the failed
instance.

------------------------------------------------------------------------

## Scaling Considerations

A production deployment should distinguish:

**Liveness** --- Is the process alive?

**Readiness** --- Has the application finished loading its models,
indexes, and required connections and can it receive traffic?

Autoscaling can add API instances when load increases, but the whole
dependency chain must be considered.

Scaling FastAPI alone can simply move the bottleneck to:

``` text
Vector DB
Reranker
LLM API
Cache
```

At larger scale, expensive model components such as reranking could be
moved to independently scalable inference services when the additional
complexity is justified.

------------------------------------------------------------------------

## Current Implementation vs Production Extensions

### Implemented

-   structural PDF ingestion
-   article/page metadata
-   MiniLM embeddings
-   Chroma vector retrieval
-   BM25 lexical retrieval
-   RRF hybrid fusion
-   CrossEncoder reranking
-   answerability detection
-   context construction
-   Gemini generation
-   structured output
-   citation validation
-   retrieval evaluation
-   answerability evaluation
-   threshold tuning
-   citation evaluation
-   groundedness evaluation
-   observability
-   latency percentiles
-   token tracking
-   cost estimation
-   exact-query caching
-   retry handling
-   failure logging
-   regression quality gates
-   FastAPI
-   Gradio
-   Docker
-   CI-oriented retrieval regression testing

### Production Extensions

-   Redis/shared caching
-   distributed vector and lexical search
-   multiple stateless API replicas
-   load balancing and autoscaling
-   authentication
-   RBAC/ACL retrieval filtering
-   secret manager integration
-   durable ingestion queues
-   worker pools and dead-letter queues
-   circuit breakers
-   managed monitoring and alerting
-   high availability and replication

------------------------------------------------------------------------

## Future Improvements

-   Expand the golden evaluation dataset
-   Improve PDF layout-aware parsing
-   Benchmark alternative embedding models
-   Benchmark alternative rerankers
-   Compare vector-only, BM25-only, and hybrid retrieval
-   Add distributed caching
-   Add retrieval-time ACL filtering
-   Add asynchronous document ingestion
-   Add explicit LLM timeouts
-   Add selective retry policies and jitter
-   Add circuit-breaker behavior
-   Add managed vector/search infrastructure
-   Add distributed tracing and alerting
-   Deploy with multiple stateless API replicas and autoscaling

------------------------------------------------------------------------

## What This Project Demonstrates

A basic RAG demo often looks like:

``` text
PDF → Chunks → Vector DB → LLM
```

This project treats RAG as a complete system:

``` text
Ingestion
   ↓
Hybrid Retrieval
   ↓
Reranking
   ↓
Answerability
   ↓
Context Construction
   ↓
Generation
   ↓
Citation Validation
   ↓
Evaluation
   ↓
Observability
   ↓
Reliability / CI
```

The main engineering lessons are:

-   retrieval quality should be measured independently from generation
    quality
-   semantic and lexical retrieval provide complementary signals
-   candidate-pool size can materially affect reranking quality
-   answerability detection can reduce unsupported generation
-   LLM output should be validated by deterministic application code
-   context size affects token usage, latency, and cost
-   evaluation metrics can act as CI regression gates
-   AI systems require quality observability in addition to traditional
    latency/error monitoring
-   caching and retries should be designed around correctness
-   production RAG requires security, scalability, reliability, and
    failure-mode thinking in addition to model quality

------------------------------------------------------------------------

## Summary

This repository implements an end-to-end, production-oriented RAG
pipeline over the Constitution of India with a focus on **retrieval
quality, grounded generation, measurable evaluation, citation
correctness, observability, reliability, and production system design**.

Rather than treating the LLM as the entire application, the project
treats generation as one component inside a larger retrieval,
validation, and evaluation system.
