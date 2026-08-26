from src.retrieval import retrieve, chunk_lookup


# ============================================================
# RETRIEVAL EVALUATION DATASET
# ============================================================

EVALUATION_DATA = [

    {
        "query": "What is the minimum age to become President of India?",
        "expected_article": "Article 58",
        "expected_page": 28
    },

    {
        "query": "Who elects the President of India?",
        "expected_article": "Article 54",
        "expected_page": 26
    },

    {
        "query": "Can the President of India be re-elected?",
        "expected_article": "Article 57",
        "expected_page": 28
    },

    {
        "query": "What is the term of office of the Vice-President?",
        "expected_article": "Article 67",
        "expected_page": 32
    },

    {
        "query": "What is the minimum age to become Vice-President?",
        "expected_article": "Article 66",
        "expected_page": 32
    },

    {
        "query": "Who is the ex-officio Chairman of the Council of States?",
        "expected_article": "Article 64",
        "expected_page": 31
    },

    {
        "query": "How long does a Governor hold office?",
        "expected_article": "Article 156",
        "expected_page": 77
    }

]


# ============================================================
# CHECK WHETHER CORRECT SOURCE IS IN TOP K
# ============================================================

def is_correct_source_in_top_k(
    results,
    expected_article,
    expected_page,
    k
):

    """
    Check whether the expected source appears
    within the top-k reranked retrieval results.

    A source is considered correct only when
    BOTH article and page match.
    """

    for rank, (chunk_id, score) in enumerate(
        results[:k],
        start=1
    ):

        chunk = chunk_lookup.get(
            chunk_id
        )

        if not chunk:
            continue

        article = chunk.get(
            "article"
        )

        page = chunk.get(
            "page_number"
        )

        if (
            article == expected_article
            and page == expected_page
        ):

            return {
                "found": True,
                "rank": rank,
                "chunk_id": chunk_id,
                "score": score,
                "article": article,
                "page": page
            }

    return {
        "found": False,
        "rank": None,
        "chunk_id": None,
        "score": None,
        "article": None,
        "page": None
    }


# ============================================================
# FIND EXACT RANK OF CORRECT SOURCE
# ============================================================

def find_correct_source_rank(
    results,
    expected_article,
    expected_page
):

    """
    Find the exact rank of the correct source
    within all reranked results.
    """

    for rank, (chunk_id, score) in enumerate(
        results,
        start=1
    ):

        chunk = chunk_lookup.get(
            chunk_id
        )

        if not chunk:
            continue

        article = chunk.get(
            "article"
        )

        page = chunk.get(
            "page_number"
        )

        if (
            article == expected_article
            and page == expected_page
        ):

            return {
                "rank": rank,
                "chunk_id": chunk_id,
                "score": score
            }

    return {
        "rank": None,
        "chunk_id": None,
        "score": None
    }


# ============================================================
# RETRIEVAL EVALUATION
# ============================================================

def run_retrieval_evaluation():

    print("\n")
    print("=" * 100)
    print("RETRIEVAL EVALUATION")
    print("=" * 100)

    total = len(
        EVALUATION_DATA
    )

    print(
        f"\nTotal questions: {total}"
    )

    recall_1_count = 0
    recall_3_count = 0
    recall_5_count = 0
    recall_10_count = 0

    results_summary = []


    # ========================================================
    # PROCESS EACH QUESTION
    # ========================================================

    for index, item in enumerate(
        EVALUATION_DATA,
        start=1
    ):

        query = item[
            "query"
        ]

        expected_article = item[
            "expected_article"
        ]

        expected_page = item[
            "expected_page"
        ]


        print("\n")
        print("=" * 100)

        print(
            f"QUESTION {index}/{total}"
        )

        print(
            f"Query: {query}"
        )

        print(
            f"Expected Article: "
            f"{expected_article}"
        )

        print(
            f"Expected Page: "
            f"{expected_page}"
        )

        print("=" * 100)


        # ----------------------------------------------------
        # RUN RETRIEVAL
        # ----------------------------------------------------

        try:

            retrieval_result = retrieve(
                query,
                verbose=False
            )

        except Exception as error:

            print(
                f"\n❌ Retrieval error: {error}"
            )

            results_summary.append({

                "query": query,

                "expected_article":
                    expected_article,

                "expected_page":
                    expected_page,

                "rank": None,

                "recall_at_1": False,

                "recall_at_3": False,

                "recall_at_5": False,

                "recall_at_10": False

            })

            continue


        ranked_results = retrieval_result.get(
            "results",
            []
        )


        # ----------------------------------------------------
        # CHECK RECALL@K
        # ----------------------------------------------------

        result_at_1 = is_correct_source_in_top_k(
            ranked_results,
            expected_article,
            expected_page,
            1
        )

        result_at_3 = is_correct_source_in_top_k(
            ranked_results,
            expected_article,
            expected_page,
            3
        )

        result_at_5 = is_correct_source_in_top_k(
            ranked_results,
            expected_article,
            expected_page,
            5
        )

        result_at_10 = is_correct_source_in_top_k(
            ranked_results,
            expected_article,
            expected_page,
            10
        )


        # ----------------------------------------------------
        # UPDATE COUNTS
        # ----------------------------------------------------

        if result_at_1["found"]:
            recall_1_count += 1

        if result_at_3["found"]:
            recall_3_count += 1

        if result_at_5["found"]:
            recall_5_count += 1

        if result_at_10["found"]:
            recall_10_count += 1


        # ----------------------------------------------------
        # FIND EXACT RANK
        # ----------------------------------------------------

        exact_rank = find_correct_source_rank(
            ranked_results,
            expected_article,
            expected_page
        )


        # ----------------------------------------------------
        # PRINT QUESTION RESULT
        # ----------------------------------------------------

        print("\nRetrieval result:")

        if exact_rank["rank"] is not None:

            print(
                f"✅ Correct source found at "
                f"rank {exact_rank['rank']}"
            )

            print(
                f"Chunk ID: "
                f"{exact_rank['chunk_id']}"
            )

            print(
                f"Reranker score: "
                f"{exact_rank['score']:.4f}"
            )

        else:

            print(
                "❌ Correct source was not found "
                "in reranked results."
            )


        print("\nRecall checks:")

        print(
            f"Recall@1: "
            f"{'✅' if result_at_1['found'] else '❌'}"
        )

        print(
            f"Recall@3: "
            f"{'✅' if result_at_3['found'] else '❌'}"
        )

        print(
            f"Recall@5: "
            f"{'✅' if result_at_5['found'] else '❌'}"
        )

        print(
            f"Recall@10: "
            f"{'✅' if result_at_10['found'] else '❌'}"
        )


        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results_summary.append({

            "query":
                query,

            "expected_article":
                expected_article,

            "expected_page":
                expected_page,

            "rank":
                exact_rank["rank"],

            "recall_at_1":
                result_at_1["found"],

            "recall_at_3":
                result_at_3["found"],

            "recall_at_5":
                result_at_5["found"],

            "recall_at_10":
                result_at_10["found"]

        })


    # ========================================================
    # FINAL METRICS
    # ========================================================

    recall_at_1 = (
        recall_1_count / total
        if total > 0
        else 0
    )

    recall_at_3 = (
        recall_3_count / total
        if total > 0
        else 0
    )

    recall_at_5 = (
        recall_5_count / total
        if total > 0
        else 0
    )

    recall_at_10 = (
        recall_10_count / total
        if total > 0
        else 0
    )


    print("\n")
    print("=" * 100)
    print("FINAL RETRIEVAL EVALUATION")
    print("=" * 100)

    print(
        f"\nTotal questions: {total}"
    )

    print(
        f"\nRecall@1:  "
        f"{recall_at_1:.2%}"
    )

    print(
        f"Recall@3:  "
        f"{recall_at_3:.2%}"
    )

    print(
        f"Recall@5:  "
        f"{recall_at_5:.2%}"
    )

    print(
        f"Recall@10: "
        f"{recall_at_10:.2%}"
    )


    # ========================================================
    # FAILED QUESTIONS
    # ========================================================

    failed = [

        result

        for result in results_summary

        if not result[
            "recall_at_10"
        ]

    ]


    print("\n")
    print("=" * 100)
    print("FAILED RETRIEVAL QUESTIONS")
    print("=" * 100)

    if not failed:

        print(
            "\n✅ All correct sources were found "
            "within the top 10."
        )

    else:

        for result in failed:

            print("\nQuery:")
            print(
                result["query"]
            )

            print(
                f"Expected: "
                f"{result['expected_article']} "
                f"| Page "
                f"{result['expected_page']}"
            )

            print(
                "Correct source not found "
                "within top 10."
            )


    print(
        "\n================ COMPLETE ================\n"
    )

    return results_summary


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_retrieval_evaluation()