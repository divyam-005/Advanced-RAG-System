import os
import pickle
import time

import chromadb
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# STRUCTURAL INDEX
# ============================================================

CHROMA_PATH = os.path.join(
    BASE_DIR,
    "chroma_db_structural"
)

CHUNKS_PATH = os.path.join(
    BASE_DIR,
    "chunks_structural.pkl"
)

COLLECTION_NAME = "documents_structural"


# ============================================================
# RETRIEVAL CONFIG
# ============================================================

RETRIEVAL_TOP_K = 20

RERANK_TOP_K = 20

CONTEXT_TOP_K = 2

# Number of neighbors on either side.
NEIGHBOR_CHUNKS = 1


# ============================================================
# ANSWERABILITY
# ============================================================

MIN_BEST_SCORE = -6.0

MIN_AVG_SCORE = -10.0

MIN_SCORE_GAP = 0.5


# ============================================================
# MODELS
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Loading reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ============================================================
# LOAD CHROMA
# ============================================================

print("Loading Chroma...")

if not os.path.exists(CHROMA_PATH):

    raise FileNotFoundError(
        f"Structural Chroma database not found:\n"
        f"{CHROMA_PATH}\n\n"
        "Run ingestion.py first."
    )

chroma_client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)


# ============================================================
# LOAD CHUNKS
# ============================================================

print("Loading chunks...")

if not os.path.exists(CHUNKS_PATH):

    raise FileNotFoundError(
        f"Structural chunks file not found:\n"
        f"{CHUNKS_PATH}\n\n"
        "Run ingestion.py first."
    )

with open(
    CHUNKS_PATH,
    "rb"
) as file:

    chunks = pickle.load(file)


print(
    f"Loaded {len(chunks)} structural chunks."
)


# ============================================================
# CHUNK LOOKUP
# ============================================================

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}


# ============================================================
# CHUNK POSITION LOOKUP
# ============================================================

chunk_position_lookup = {
    chunk["chunk_id"]: index
    for index, chunk in enumerate(chunks)
}


# ============================================================
# BM25
# ============================================================

print("Creating BM25 index...")

bm25_documents = [
    chunk["text"].lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(
    bm25_documents
)


# ============================================================
# VECTOR SEARCH
# ============================================================

def vector_search(query):

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    return collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=RETRIEVAL_TOP_K
    )


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(query):

    scores = bm25.get_scores(
        query.lower().split()
    )

    top_indices = np.argsort(
        scores
    )[::-1][
        :RETRIEVAL_TOP_K
    ]

    return [
        {
            "chunk": chunks[index],

            "score": float(
                scores[index]
            ),

            "rank": rank
        }

        for rank, index in enumerate(
            top_indices,
            start=1
        )
    ]


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    rankings,
    k=60
):

    rrf_scores = {}

    for ranking in rankings:

        for rank, chunk_id in enumerate(
            ranking,
            start=1
        ):

            rrf_scores[chunk_id] = (
                rrf_scores.get(
                    chunk_id,
                    0
                )
                +
                1 / (
                    k + rank
                )
            )

    return sorted(
        rrf_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )


# ============================================================
# RERANK
# ============================================================

def rerank(
    query,
    rrf_results
):

    candidate_ids = [
        chunk_id

        for chunk_id, _ in
        rrf_results[:RERANK_TOP_K]
    ]

    pairs = [
        [
            query,

            chunk_lookup[
                chunk_id
            ]["text"]
        ]

        for chunk_id in candidate_ids
    ]

    scores = reranker.predict(
        pairs
    )

    reranked_results = sorted(
        [
            (
                chunk_id,
                float(score)
            )

            for chunk_id, score in zip(
                candidate_ids,
                scores
            )
        ],

        key=lambda x: x[1],

        reverse=True
    )

    return reranked_results


# ============================================================
# ANSWERABILITY
# ============================================================

def check_answerability(
    reranked_results
):

    if not reranked_results:

        return {
            "answerable": False,
            "best_score": None,
            "avg_top3": None,
            "score_gap": None
        }

    scores = [
        score

        for _, score
        in reranked_results
    ]

    best_score = scores[0]

    second_score = (
        scores[1]

        if len(scores) > 1

        else -999
    )

    top3_scores = scores[:3]

    avg_top3 = (
        sum(top3_scores)
        /
        len(top3_scores)
    )

    score_gap = (
        best_score
        -
        second_score
    )

    answerable = (
        best_score
        >=
        MIN_BEST_SCORE
    )

    return {
        "answerable": answerable,
        "best_score": best_score,
        "avg_top3": avg_top3,
        "score_gap": score_gap
    }


# ============================================================
# ADD NEIGHBORING CHUNKS
# ============================================================

def get_neighbor_chunks(
    chunk_id
):

    """
    Return nearby chunks for a selected chunk.
    """

    if chunk_id not in chunk_position_lookup:

        return []

    center_index = (
        chunk_position_lookup[
            chunk_id
        ]
    )

    center_chunk = chunk_lookup[
        chunk_id
    ]

    center_article = (
        center_chunk.get(
            "article"
        )
    )

    neighbors = []

    start_index = max(
        0,
        center_index - NEIGHBOR_CHUNKS
    )

    end_index = min(
        len(chunks),
        center_index
        + NEIGHBOR_CHUNKS
        + 1
    )

    for index in range(
        start_index,
        end_index
    ):

        if index == center_index:
            continue

        neighbor = chunks[index]

        # ----------------------------------------------------
        # Prefer same Article
        # ----------------------------------------------------

        if (
            center_article
            and
            neighbor.get("article")
            == center_article
        ):

            neighbors.append(
                neighbor
            )

            continue

        # ----------------------------------------------------
        # If there is no Article metadata,
        # allow same-page neighbors.
        # ----------------------------------------------------

        if (
            not center_article
            and
            neighbor.get(
                "page_number"
            )
            ==
            center_chunk.get(
                "page_number"
            )
        ):

            neighbors.append(
                neighbor
            )

    return neighbors


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(
    reranked_results
):

    selected_chunks = {}

    # --------------------------------------------------------
    # Select top reranked chunks
    # --------------------------------------------------------

    top_results = reranked_results[
        :CONTEXT_TOP_K
    ]

    for chunk_id, score in top_results:

        chunk = chunk_lookup[
            chunk_id
        ]

        # ----------------------------------------------------
        # Add actual retrieved chunk
        # ----------------------------------------------------

        selected_chunks[
            chunk_id
        ] = {
            "chunk": chunk,
            "score": score,
            "type": "reranked"
        }

        # ----------------------------------------------------
        # Add neighbors
        # ----------------------------------------------------

        neighbors = get_neighbor_chunks(
            chunk_id
        )

        for neighbor in neighbors:

            neighbor_id = (
                neighbor["chunk_id"]
            )

            if neighbor_id in selected_chunks:
                continue

            selected_chunks[
                neighbor_id
            ] = {
                "chunk": neighbor,
                "score": None,
                "type": "neighbor"
            }

    # --------------------------------------------------------
    # Sort according to original document order
    # --------------------------------------------------------

    sorted_chunks = sorted(
        selected_chunks.values(),

        key=lambda item:
        chunk_position_lookup[
            item["chunk"]["chunk_id"]
        ]
    )

    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    context_chunks = []

    print(
        "\n================ FINAL CONTEXT CHUNKS "
        "================\n"
    )

    for item in sorted_chunks:

        chunk = item["chunk"]

        score = item["score"]

        if score is not None:

            label = (
                f"RERANKED "
                f"({score:.4f})"
            )

        else:

            label = "NEIGHBOR"

        print(
            f"{label} | "
            f"{chunk['chunk_id']} | "
            f"Page {chunk['page_number']} | "
            f"{chunk.get('article')}"
        )

        if score is not None:

            score_text = (
                f"{score:.4f}"
            )

        else:

            score_text = "neighbor"

        context_chunks.append(
            f"Page: "
            f"{chunk['page_number']}\n"

            f"Article: "
            f"{chunk.get('article')}\n"

            f"Chunk ID: "
            f"{chunk['chunk_id']}\n"

            f"Reranker Score: "
            f"{score_text}\n"

            f"Text:\n"
            f"{chunk['text']}"
        )

    print(
        "\n=======================================================\n"
    )

    return "\n\n".join(
        context_chunks
    )


# ============================================================
# COMPLETE RETRIEVAL
# ============================================================

def retrieve(
    query,
    verbose=False
):

    # --------------------------------------------------------
    # TOTAL RETRIEVAL TIMER
    # --------------------------------------------------------

    retrieval_start = time.perf_counter()


    # ========================================================
    # VECTOR SEARCH
    # ========================================================

    vector_start = time.perf_counter()

    vector_results = vector_search(
        query
    )

    vector_latency = (
        time.perf_counter()
        -
        vector_start
    )

    vector_ids = (
        vector_results[
            "ids"
        ][0]
    )


    # --------------------------------------------------------
    # DEBUG VECTOR RESULTS
    # --------------------------------------------------------

    if verbose:

        print(
            "\n================ VECTOR RESULTS ================\n"
        )

        for rank, chunk_id in enumerate(
            vector_ids,
            start=1
        ):

            chunk = chunk_lookup[
                chunk_id
            ]

            print(
                f"Rank {rank} | "
                f"{chunk_id} | "
                f"{chunk.get('article')} | "
                f"Page {chunk.get('page_number')}"
            )


    # ========================================================
    # BM25 SEARCH
    # ========================================================

    bm25_start = time.perf_counter()

    bm25_results = bm25_search(
        query
    )

    bm25_latency = (
        time.perf_counter()
        -
        bm25_start
    )

    bm25_ids = [
        result[
            "chunk"
        ][
            "chunk_id"
        ]

        for result in bm25_results
    ]


    # --------------------------------------------------------
    # DEBUG BM25 RESULTS
    # --------------------------------------------------------

    if verbose:

        print(
            "\n================ BM25 RESULTS ================\n"
        )

        for rank, chunk_id in enumerate(
            bm25_ids,
            start=1
        ):

            chunk = chunk_lookup[
                chunk_id
            ]

            print(
                f"Rank {rank} | "
                f"{chunk_id} | "
                f"{chunk.get('article')} | "
                f"Page {chunk.get('page_number')}"
            )


    # ========================================================
    # RRF
    # ========================================================

    rrf_start = time.perf_counter()

    rrf_results = reciprocal_rank_fusion(
        [
            vector_ids,
            bm25_ids
        ]
    )

    rrf_latency = (
        time.perf_counter()
        -
        rrf_start
    )


    # --------------------------------------------------------
    # DEBUG RRF RESULTS
    # --------------------------------------------------------

    if verbose:

        print(
            "\n================ RRF RESULTS ================\n"
        )

        for rank, (
            chunk_id,
            score
        ) in enumerate(
            rrf_results[:20],
            start=1
        ):

            chunk = chunk_lookup[
                chunk_id
            ]

            print(
                f"Rank {rank} | "
                f"{chunk_id} | "
                f"{chunk.get('article')} | "
                f"Page {chunk.get('page_number')} | "
                f"RRF Score {score:.6f}"
            )


    # ========================================================
    # RERANK
    # ========================================================

    rerank_start = time.perf_counter()

    reranked_results = rerank(
        query,
        rrf_results
    )

    rerank_latency = (
        time.perf_counter()
        -
        rerank_start
    )


    # ========================================================
    # DEBUG RERANKER RESULTS
    # ========================================================

    if verbose:

        print(
            "\n================ RERANKER RESULTS "
            "================\n"
        )

        for rank, (
            chunk_id,
            score
        ) in enumerate(
            reranked_results,
            start=1
        ):

            chunk = chunk_lookup[
                chunk_id
            ]

            print(
                f"Rank: {rank}"
            )

            print(
                f"ID: {chunk_id}"
            )

            print(
                f"Score: {score:.4f}"
            )

            print(
                f"Page: "
                f"{chunk['page_number']}"
            )

            print(
                f"Article: "
                f"{chunk.get('article')}"
            )

            print(
                f"Text: "
                f"{chunk['text']}"
            )

            print(
                "-" * 60
            )


    # ========================================================
    # ANSWERABILITY
    # ========================================================

    answerability_start = time.perf_counter()

    answerability = check_answerability(
        reranked_results
    )

    answerability_latency = (
        time.perf_counter()
        -
        answerability_start
    )

    answerable = answerability[
        "answerable"
    ]

    best_score = answerability[
        "best_score"
    ]


    # ========================================================
    # ANSWERABILITY LOGGING
    # ========================================================

    print(
        "\n================ ANSWERABILITY CHECK "
        "================\n"
    )

    if best_score is not None:

        print(
            f"Best score: "
            f"{best_score:.4f}"
        )

        print(
            f"Threshold: "
            f"{MIN_BEST_SCORE:.4f}"
        )

    print(
        f"Answerable: "
        f"{'YES' if answerable else 'NO'}"
    )


    # ========================================================
    # NOT ANSWERABLE
    # ========================================================

    if not answerable:

        retrieval_latency = (
            time.perf_counter()
            -
            retrieval_start
        )

        timing = {
            "vector_search": round(
                vector_latency,
                4
            ),

            "bm25": round(
                bm25_latency,
                4
            ),

            "rrf": round(
                rrf_latency,
                4
            ),

            "reranking": round(
                rerank_latency,
                4
            ),

            "answerability": round(
                answerability_latency,
                4
            ),

            "context_building": 0.0,

            "retrieval_total": round(
                retrieval_latency,
                4
            )
        }

        return {
            "answerable": False,

            "context": None,

            "results": reranked_results,

            "best_score": best_score,

            "avg_top3": answerability[
                "avg_top3"
            ],

            "score_gap": answerability[
                "score_gap"
            ],

            "timing": timing
        }


    # ========================================================
    # BUILD FINAL CONTEXT
    # ========================================================

    context_start = time.perf_counter()

    context = build_context(
        reranked_results
    )

    context_latency = (
        time.perf_counter()
        -
        context_start
    )


    # ========================================================
    # TOTAL RETRIEVAL LATENCY
    # ========================================================

    retrieval_latency = (
        time.perf_counter()
        -
        retrieval_start
    )


    # ========================================================
    # TIMING RESULTS
    # ========================================================

    timing = {
        "vector_search": round(
            vector_latency,
            4
        ),

        "bm25": round(
            bm25_latency,
            4
        ),

        "rrf": round(
            rrf_latency,
            4
        ),

        "reranking": round(
            rerank_latency,
            4
        ),

        "answerability": round(
            answerability_latency,
            4
        ),

        "context_building": round(
            context_latency,
            4
        ),

        "retrieval_total": round(
            retrieval_latency,
            4
        )
    }


    # ========================================================
    # OPTIONAL TIMING DEBUG
    # ========================================================

    if verbose:

        print(
            "\n================ RETRIEVAL TIMING "
            "================\n"
        )

        for name, latency in timing.items():

            print(
                f"{name}: "
                f"{latency:.4f}s"
            )

        print(
            "\n============================================\n"
        )


    # ========================================================
    # RETURN
    # ========================================================

    return {
        "answerable": True,

        "context": context,

        "results": reranked_results,

        "best_score": best_score,

        "avg_top3": answerability[
            "avg_top3"
        ],

        "score_gap": answerability[
            "score_gap"
        ],

        "timing": timing
    }