import os
import json
import pickle

from dotenv import load_dotenv
from google import genai

from src.retrieval import retrieve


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

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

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

    return result


# ============================================================
# SOURCE VALIDATION
# ============================================================

def validate_citations(
    answer,
    retrieved_results
):

    # --------------------------------------------------------
    # Only chunks actually returned by retrieval are allowed
    # --------------------------------------------------------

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
                f"⚠️ Invalid citation ignored: {chunk_id}"
            )

            continue

        # ----------------------------------------------------
        # Chunk must exist in our structural chunk lookup
        # ----------------------------------------------------

        if chunk_id not in chunk_lookup:

            print(
                f"⚠️ Chunk not found in chunk lookup: {chunk_id}"
            )

            continue

        chunk = chunk_lookup[
            chunk_id
        ]

        # ----------------------------------------------------
        # IMPORTANT:
        # We IGNORE Gemini's page/article metadata.
        #
        # Python gets the real metadata directly from
        # chunks_structural.pkl.
        # ----------------------------------------------------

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

    print(
        "\n" + "=" * 100
    )

    print(
        f"QUESTION: {question}"
    )

    print(
        "=" * 100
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
            "\n❌ Question is not answerable "
            "from the document."
        )

        return {
            "answer":
                "The answer is not available "
                "in the provided document.",

            "citations": [],

            "citation_valid": True
        }

    print(
        "\n✅ Relevant context found."
    )

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    print(
        "\nGenerating answer with Gemini..."
    )

    answer = generate_answer(
        question,
        result["context"]
    )

    # --------------------------------------------------------
    # SOURCE VALIDATION
    # --------------------------------------------------------

    answer = validate_citations(
        answer,
        result["results"]
    )

    # --------------------------------------------------------
    # FINAL ANSWER
    # --------------------------------------------------------

    format_final_answer(
        answer
    )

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
                "\n❌ Error while processing question:"
            )

            print(
                error
            )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()