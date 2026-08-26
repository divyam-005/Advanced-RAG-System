from src.generation import ask_question


# ============================================================
# CITATION EVALUATION DATASET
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
# METRICS
# ============================================================

total = 0
correct = 0
incorrect = 0
missing = 0


# ============================================================
# EVALUATION
# ============================================================

print("\n")
print("=" * 100)
print("CITATION EVALUATION")
print("=" * 100)

print(
    f"\nTotal questions: {len(EVALUATION_DATA)}"
)


for index, item in enumerate(
    EVALUATION_DATA,
    start=1
):

    print("\n")
    print("=" * 100)

    print(
        f"QUESTION {index}/{len(EVALUATION_DATA)}"
    )

    print(
        f"Query: {item['query']}"
    )

    print(
        f"Expected Article: {item['expected_article']}"
    )

    print(
        f"Expected Page: {item['expected_page']}"
    )

    print("=" * 100)

    try:

        result = ask_question(
            item["query"]
        )

    except Exception as error:

        print(
            f"\n❌ Error: {error}"
        )

        continue

    total += 1

    citations = result.get(
        "citations",
        []
    )

    # --------------------------------------------------------
    # NO CITATION
    # --------------------------------------------------------

    if not citations:

        print(
            "\n❌ Citation missing"
        )

        missing += 1

        continue

    # --------------------------------------------------------
    # CHECK CITATIONS
    # --------------------------------------------------------

    citation_correct = False

    for citation in citations:

        article = citation.get(
            "article"
        )

        page = citation.get(
            "page"
        )

        if (
            article == item["expected_article"]
            and page == item["expected_page"]
        ):

            citation_correct = True

            break

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if citation_correct:

        print(
            "\n✅ Citation CORRECT"
        )

        correct += 1

    else:

        print(
            "\n❌ Citation INCORRECT"
        )

        print(
            "Expected:",
            item["expected_article"],
            "| Page",
            item["expected_page"]
        )

        print(
            "Actual citations:"
        )

        for citation in citations:

            print(
                citation
            )

        incorrect += 1


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 100)
print("FINAL CITATION EVALUATION")
print("=" * 100)

print(
    f"\nTotal evaluated: {total}"
)

print(
    f"Correct citations: {correct}"
)

print(
    f"Incorrect citations: {incorrect}"
)

print(
    f"Missing citations: {missing}"
)


# ============================================================
# ACCURACY
# ============================================================

if total > 0:

    citation_accuracy = (
        correct / total
    )

    print(
        f"\nCitation Accuracy: "
        f"{citation_accuracy:.2%}"
    )

else:

    print(
        "\nCitation Accuracy: N/A"
    )


print(
    "\n================ COMPLETE ================\n"
)