import os
import json
import pickle
import time

from dotenv import load_dotenv
from google import genai

from src.retrieval import retrieve
from src.observability import log_trace


# ============================================================
# CONFIG
# ============================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found.\n"
        "Make sure it is present in your .env file."
    )

MODEL_NAME = "gemini-2.5-flash-lite"

INPUT_COST_PER_MILLION = 0.10
OUTPUT_COST_PER_MILLION = 0.40

MAX_RETRIES = 3

# ============================================================
# RESPONSE CACHE
# ============================================================

# Simple in-memory exact-query cache.
#
# Structure:
#
# {
#     "normalized question": {
#         "answer": "...",
#         "citations": [...]
#     }
# }
#
# This cache disappears when the Python process stops.

response_cache = {}


# ============================================================
# LOAD CHUNKS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

CHUNKS_PATH = os.path.join(
    BASE_DIR,
    "chunks_structural.pkl"
)

print("Loading chunks for citation validation...")

if not os.path.exists(CHUNKS_PATH):
    raise FileNotFoundError(
        f"Structural chunks not found: {CHUNKS_PATH}\n"
        "Run ingestion.py first."
    )

with open(
    CHUNKS_PATH,
    "rb"
) as file:
    chunks = pickle.load(file)


chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}

print(
    f"Loaded {len(chunks)} structural chunks."
)


# ============================================================
# GEMINI CLIENT
# ============================================================

print("Loading Gemini...")

client = genai.Client(
    api_key=API_KEY
)


# ============================================================
# GENERATION PROMPT
# ============================================================

def build_prompt(question, context):

    return f"""
You are a question-answering assistant working inside a RAG system.

Answer the user's question using ONLY the retrieved context.

IMPORTANT RULES:

1. Use ONLY information present in the retrieved context.
2. Do NOT use outside knowledge.
3. Do NOT invent facts.
4. You may combine information from multiple retrieved chunks.
5. Every factual claim must be supported by one or more retrieved chunks.
6. Every citation MUST use a chunk_id that appears in the retrieved context.
7. DO NOT invent or modify chunk IDs.
8. DO NOT provide page numbers or article numbers yourself.
9. The Python application will obtain page and article information
   from the chunk_id.
10. If the answer cannot be determined from the context, say:
    "The answer is not available in the provided document."
11. Keep the answer concise and factual.
12. Return ONLY valid JSON.
13. Do not use markdown.
14. Do not add explanations outside the JSON.

The JSON format MUST be:

{{
    "answer": "your concise answer",
    "citations": [
        {{
            "chunk_id": "chunk ID from the retrieved context"
        }}
    ]
}}

Retrieved Context:
----------------------------

{context}

----------------------------

Question:
{question}

Return ONLY JSON.
"""


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(question, context):

    prompt = build_prompt(
        question,
        context
    )

    MAX_RETRIES = 3

    for attempt in range(MAX_RETRIES):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            break

        except Exception as error:

            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Gemini failed after {MAX_RETRIES} attempts: {error}"
                )

            wait_time = 2 ** attempt

            print(
                f"Gemini request failed. "
                f"Retrying in {wait_time} second(s)..."
            )

            time.sleep(wait_time)

    raw_response = response.text.strip()

    # --------------------------------------------------------
    # Remove markdown code fences if Gemini adds them
    # --------------------------------------------------------

    if raw_response.startswith("```"):

        lines = raw_response.splitlines()

        if lines:
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        raw_response = "\n".join(lines).strip()

    # --------------------------------------------------------
    # Parse JSON
    # --------------------------------------------------------

    try:

        result = json.loads(
            raw_response
        )

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Gemini returned invalid JSON:\n"
            f"{raw_response}\n\n"
            f"Error: {error}"
        )

    # --------------------------------------------------------
    # Basic structure validation
    # --------------------------------------------------------

    if "answer" not in result:
        raise ValueError(
            "Gemini response does not contain 'answer'."
        )

    if "citations" not in result:
        result["citations"] = []

    # --------------------------------------------------------
    # TOKEN USAGE
    # --------------------------------------------------------

    usage = response.usage_metadata

    result["token_usage"] = {
        "input_tokens": usage.prompt_token_count or 0,
        "output_tokens": usage.candidates_token_count or 0,
        "total_tokens": usage.total_token_count or 0
    }

    return result


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_citations(
    answer,
    retrieved_results
):

    retrieved_chunk_ids = {
        chunk_id
        for chunk_id, score in retrieved_results
    }

    citations = answer.get(
        "citations",
        []
    )

    validated_citations = []

    for citation in citations:

        chunk_id = citation.get(
            "chunk_id"
        )

        # ----------------------------------------------------
        # Citation must exist in retrieved results
        # ----------------------------------------------------

        if chunk_id not in retrieved_chunk_ids:

            print(
                f"Invalid citation ignored: {chunk_id}"
            )

            continue

        # ----------------------------------------------------
        # Chunk must exist in structural chunk lookup
        # ----------------------------------------------------

        if chunk_id not in chunk_lookup:

            print(
                f"Chunk not found in chunk lookup: {chunk_id}"
            )

            continue

        chunk = chunk_lookup[
            chunk_id
        ]

        validated_citations.append({

            "chunk_id": chunk_id,

            "page": chunk.get(
                "page_number"
            ),

            "article": chunk.get(
                "article"
            )

        })

    # --------------------------------------------------------
    # Remove duplicate citations
    # --------------------------------------------------------

    unique_citations = []

    seen = set()

    for citation in validated_citations:

        chunk_id = citation["chunk_id"]

        if chunk_id not in seen:

            unique_citations.append(
                citation
            )

            seen.add(
                chunk_id
            )

    # --------------------------------------------------------
    # Replace citations
    # --------------------------------------------------------

    answer["citations"] = unique_citations

    # --------------------------------------------------------
    # Citation validation
    # --------------------------------------------------------

    answer["citation_valid"] = (
        len(citations) > 0
        and len(unique_citations) > 0
        and len(unique_citations) == len(citations)
    )

    return answer


# ============================================================
# FORMAT FINAL ANSWER
# ============================================================

def format_final_answer(answer):

    print(
        "\n================ FINAL ANSWER ================\n"
    )

    print(
        answer["answer"]
    )

    print(
        "\n================ SOURCES ================\n"
    )

    citations = answer.get(
        "citations",
        []
    )

    if not citations:

        print(
            "No valid citations."
        )

        return

    for index, citation in enumerate(
        citations,
        start=1
    ):

        article = citation.get(
            "article"
        )

        page = citation.get(
            "page"
        )

        chunk_id = citation.get(
            "chunk_id"
        )

        if article:

            print(
                f"[{index}] {article}, "
                f"Page {page} "
                f"({chunk_id})"
            )

        else:

            print(
                f"[{index}] Page {page} "
                f"({chunk_id})"
            )

    print(
        "\nCitation validation:",
        "PASSED"
        if answer.get("citation_valid")
        else "FAILED"
    )


# ============================================================
# PROCESS QUESTION
# ============================================================

def ask_question(question):

    # --------------------------------------------------------
    # TOTAL REQUEST TIMER
    # --------------------------------------------------------

    request_start = time.perf_counter()

    print(
        "\n" + "=" * 100
    )

    print(
        f"QUESTION: {question}"
    )

    print(
        "=" * 100
    )

    # ========================================================
    # CACHE LOOKUP
    # ========================================================

    cache_key = question.strip().lower()

    if cache_key in response_cache:

        cached_answer = response_cache[
            cache_key
        ]

        total_latency = (
            time.perf_counter()
            - request_start
        )

        print(
            "\nCACHE HIT"
        )

        print(
            "Returning previously generated answer."
        )

        format_final_answer(
            cached_answer
        )

        # ----------------------------------------------------
        # OBSERVABILITY: CACHE HIT
        # ----------------------------------------------------

        log_trace({

            "query": question,

            "latency_seconds": round(
                total_latency,
                4
            ),

            "cache_hit": True,

            # Retrieval and Gemini were skipped
            "generation_latency": 0.0,

            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            },

            "estimated_cost_usd": 0.0,

            "citation_latency": 0.0,

            "answerable": True,

            "citation_valid":
                cached_answer.get(
                    "citation_valid",
                    False
                ),

            "citation_count": len(
                cached_answer.get(
                    "citations",
                    []
                )
            ),

            "status": "cached"

        })

        return cached_answer

    # ========================================================
    # CACHE MISS
    # ========================================================

    print(
        "\nCACHE MISS"
    )

    # --------------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------------

    result = retrieve(
        question,
        verbose=False
    )

    # --------------------------------------------------------
    # ANSWERABILITY
    # --------------------------------------------------------

    if not result["answerable"]:

        print(
            "\nQuestion is not answerable "
            "from the document."
        )

        total_latency = (
            time.perf_counter()
            - request_start
        )

        # ----------------------------------------------------
        # OBSERVABILITY: REJECTED REQUEST
        # ----------------------------------------------------

        log_trace({

            "query": question,

            "latency_seconds": round(
                total_latency,
                4
            ),

            "cache_hit": False,

            "retrieval_timing":
                result["timing"],

            # Gemini is intentionally skipped
            "generation_latency": 0.0,

            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            },

            "estimated_cost_usd": 0.0,

            "citation_latency": 0.0,

            "answerable": False,

            "best_reranker_score":
                result["best_score"],

            "avg_top3":
                result["avg_top3"],

            "score_gap":
                result["score_gap"],

            "retrieved_results": len(
                result["results"]
            ),

            "citation_valid": True,

            "citation_count": 0,

            "status": "rejected"

        })

        return {

            "answer":
                "The answer is not available "
                "in the provided document.",

            "citations": [],

            "citation_valid": True
        }

    print(
        "\nRelevant context found."
    )

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    print(
        "\nGenerating answer with Gemini..."
    )

    generation_start = time.perf_counter()

    try:
        answer = generate_answer(
            question,
            result["context"]
        )

    except Exception as error:

        total_latency = (
            time.perf_counter()
            - request_start
        )

        log_trace({
            "query": question,
            "latency_seconds": round(total_latency, 4),
            "cache_hit": False,
            "answerable": True,
            "generation_latency": 0.0,
            "token_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            },
            "estimated_cost_usd": 0.0,
            "citation_latency": 0.0,
            "status": "failed",
            "error": str(error)
        })

        raise

    # --------------------------------------------------------
    # TOKEN USAGE
    # --------------------------------------------------------

    token_usage = answer[
        "token_usage"
    ]

    # --------------------------------------------------------
    # COST CALCULATION
    # --------------------------------------------------------

    input_cost = (
        token_usage["input_tokens"]
        / 1_000_000
        * INPUT_COST_PER_MILLION
    )

    output_cost = (
        token_usage["output_tokens"]
        / 1_000_000
        * OUTPUT_COST_PER_MILLION
    )

    estimated_cost = (
        input_cost
        + output_cost
    )

    generation_latency = (
        time.perf_counter()
        - generation_start
    )

    # --------------------------------------------------------
    # SOURCE / CITATION VALIDATION
    # --------------------------------------------------------

    citation_start = time.perf_counter()

    answer = validate_citations(
        answer,
        result["results"]
    )

    citation_latency = (
        time.perf_counter()
        - citation_start
    )

    # --------------------------------------------------------
    # SAVE SUCCESSFUL ANSWER TO CACHE
    # --------------------------------------------------------

    if answer["citation_valid"]:

        response_cache[
            cache_key
        ] = answer

    # --------------------------------------------------------
    # FINAL ANSWER
    # --------------------------------------------------------

    format_final_answer(
        answer
    )

    # --------------------------------------------------------
    # TOTAL LATENCY
    # --------------------------------------------------------

    total_latency = (
        time.perf_counter()
        - request_start
    )

    # --------------------------------------------------------
    # OBSERVABILITY: SUCCESSFUL REQUEST
    # --------------------------------------------------------

    log_trace({

        "query": question,

        "latency_seconds": round(
            total_latency,
            4
        ),

        "cache_hit": False,

        "retrieval_timing":
            result["timing"],

        "generation_latency": round(
            generation_latency,
            4
        ),

        "token_usage":
            token_usage,

        "estimated_cost_usd": round(
            estimated_cost,
            8
        ),

        "citation_latency": round(
            citation_latency,
            4
        ),

        "answerable": True,

        "best_reranker_score":
            result["best_score"],

        "avg_top3":
            result["avg_top3"],

        "score_gap":
            result["score_gap"],

        "retrieved_results": len(
            result["results"]
        ),

        "citation_valid":
            answer["citation_valid"],

        "citation_count": len(
            answer["citations"]
        ),

        "status": "success"

    })

    return answer


# ============================================================
# INTERACTIVE CHAT
# ============================================================

def main():

    print("\n")

    print(
        "=" * 100
    )

    print(
        "ADVANCED RAG CHATBOT"
    )

    print(
        "=" * 100
    )

    print(
        "\nDocument: Constitution of India"
    )

    print(
        "Model:",
        MODEL_NAME
    )

    print(
        "\nAsk questions about the document."
    )

    print(
        "Type 'exit' or 'quit' to stop."
    )

    while True:

        print(
            "\n" + "-" * 100
        )

        question = input(
            "You: "
        ).strip()

        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if question.lower() in [
            "exit",
            "quit"
        ]:

            print(
                "\nExiting RAG chatbot."
            )

            break

        # ----------------------------------------------------
        # EMPTY INPUT
        # ----------------------------------------------------

        if not question:

            print(
                "Please enter a question."
            )

            continue

        # ----------------------------------------------------
        # ASK QUESTION
        # ----------------------------------------------------

        try:

            ask_question(
                question
            )

        except Exception as error:

            print(
                "\nError while processing question:"
            )

            print(
                error
            )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()