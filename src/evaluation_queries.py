from src.retrieval import retrieve


# ============================================================
# EVALUATION DATASET
# ============================================================

EVALUATION_DATA = [

    # -------------------- ANSWERABLE --------------------

    {
        "query": "What is the minimum age to become President of India?",
        "answerable": True
    },

    {
        "query": "How long is the term of the President of India?",
        "answerable": True
    },

    {
        "query": "What qualifications are required to become President of India?",
        "answerable": True
    },

    {
        "query": "Who elects the President of India?",
        "answerable": True
    },

    {
        "query": "Can the President of India be re-elected?",
        "answerable": True
    },

    {
        "query": "What is the term of office of the Vice-President?",
        "answerable": True
    },

    {
        "query": "What is the minimum age to become Vice-President?",
        "answerable": True
    },

    {
        "query": "Who is the ex-officio Chairman of the Council of States?",
        "answerable": True
    },

    {
        "query": "What are the qualifications for election as Vice-President?",
        "answerable": True
    },

    {
        "query": "How long does a Governor hold office?",
        "answerable": True
    },


    # -------------------- NOT ANSWERABLE --------------------

    {
        "query": "How many days of annual leave can an employee carry forward?",
        "answerable": False
    },

    {
        "query": "What is the salary of a software engineer?",
        "answerable": False
    },

    {
        "query": "What is the employee bonus policy?",
        "answerable": False
    },

    {
        "query": "How many paid holidays does an employee receive?",
        "answerable": False
    },

    {
        "query": "What is the retirement age for software engineers?",
        "answerable": False
    },

    {
        "query": "What is the company's work from home policy?",
        "answerable": False
    },

    {
        "query": "How much income tax does a software engineer pay?",
        "answerable": False
    },

    {
        "query": "What is the average salary in India?",
        "answerable": False
    },

    {
        "query": "How many hours should an employee work per week?",
        "answerable": False
    },

    {
        "query": "What is the annual bonus for employees?",
        "answerable": False
    }
]


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    true_positive,
    true_negative,
    false_positive,
    false_negative
):

    total = (
        true_positive
        + true_negative
        + false_positive
        + false_negative
    )

    accuracy = (
        (true_positive + true_negative) / total
        if total > 0
        else 0
    )

    precision = (
        true_positive
        / (true_positive + false_positive)
        if (true_positive + false_positive) > 0
        else 0
    )

    recall = (
        true_positive
        / (true_positive + false_negative)
        if (true_positive + false_negative) > 0
        else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# EVALUATION
# ============================================================

def run_evaluation():

    print("\n")
    print("=" * 100)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 100)

    print(
        f"\nTotal questions: "
        f"{len(EVALUATION_DATA)}"
    )

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    results = []


    # ========================================================
    # PROCESS QUESTIONS
    # ========================================================

    for index, item in enumerate(
        EVALUATION_DATA,
        start=1
    ):

        query = item["query"]

        expected = item["answerable"]


        print("\n")
        print("=" * 100)

        print(
            f"QUESTION {index}/{len(EVALUATION_DATA)}"
        )

        print(
            f"Query: {query}"
        )

        print(
            f"Expected answerable: "
            f"{'YES' if expected else 'NO'}"
        )

        print("=" * 100)


        # ----------------------------------------------------
        # RETRIEVAL
        # ----------------------------------------------------

        try:

            result = retrieve(
                query,
                verbose=False
            )

            predicted = result[
                "answerable"
            ]

            best_score = result[
                "best_score"
            ]


        except Exception as error:

            print(
                f"\nERROR: {error}"
            )

            predicted = False

            best_score = None


        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        if expected and predicted:

            true_positive += 1

            classification = "TP"

        elif not expected and not predicted:

            true_negative += 1

            classification = "TN"

        elif not expected and predicted:

            false_positive += 1

            classification = "FP"

        else:

            false_negative += 1

            classification = "FN"


        # ----------------------------------------------------
        # PRINT RESULT
        # ----------------------------------------------------

        print(
            f"\nPredicted: "
            f"{'YES' if predicted else 'NO'}"
        )

        if best_score is not None:

            print(
                f"Best score: "
                f"{best_score:.4f}"
            )

        print(
            f"Classification: "
            f"{classification}"
        )


        results.append({

            "query": query,

            "expected": expected,

            "predicted": predicted,

            "best_score": best_score,

            "classification": classification

        })


    # ========================================================
    # FINAL METRICS
    # ========================================================

    metrics = calculate_metrics(

        true_positive,

        true_negative,

        false_positive,

        false_negative

    )


    print("\n")
    print("=" * 100)
    print("FINAL EVALUATION RESULTS")
    print("=" * 100)


    print(
        f"\nTP: {true_positive}"
    )

    print(
        f"TN: {true_negative}"
    )

    print(
        f"FP: {false_positive}"
    )

    print(
        f"FN: {false_negative}"
    )


    print("\n---------------- METRICS ----------------")


    print(
        f"Accuracy:  "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall:    "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1 Score:  "
        f"{metrics['f1']:.4f}"
    )


    print("\n================ COMPLETE ================\n")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_evaluation()