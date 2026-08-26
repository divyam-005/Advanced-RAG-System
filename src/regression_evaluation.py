import sys
from src.retrieval_evaluation import run_retrieval_evaluation


# ============================================================
# QUALITY GATES
# ============================================================

MIN_RECALL_AT_1 = 0.70
MIN_RECALL_AT_3 = 0.80
MIN_RECALL_AT_5 = 0.80
MIN_RECALL_AT_10 = 0.80


# ============================================================
# HELPER
# ============================================================

def print_gate_result(
    metric_name,
    actual_value,
    minimum_value
):

    passed = (
        actual_value >= minimum_value
    )

    print(
        f"{metric_name:<15} "
        f"Actual: {actual_value:.2%} | "
        f"Minimum: {minimum_value:.2%} | "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return passed


# ============================================================
# REGRESSION EVALUATION
# ============================================================

def run_regression_evaluation():

    print("\n")
    print("=" * 100)
    print("RAG REGRESSION EVALUATION")
    print("=" * 100)

    # --------------------------------------------------------
    # RUN EXISTING RETRIEVAL EVALUATION
    # --------------------------------------------------------

    results = run_retrieval_evaluation()

    total = len(results)

    if total == 0:

        print(
            "\nNo retrieval evaluation results found."
        )

        return False


    # ========================================================
    # CALCULATE RECALL METRICS
    # ========================================================

    recall_at_1 = (
        sum(
            1
            for result in results
            if result["recall_at_1"]
        )
        / total
    )

    recall_at_3 = (
        sum(
            1
            for result in results
            if result["recall_at_3"]
        )
        / total
    )

    recall_at_5 = (
        sum(
            1
            for result in results
            if result["recall_at_5"]
        )
        / total
    )

    recall_at_10 = (
        sum(
            1
            for result in results
            if result["recall_at_10"]
        )
        / total
    )


    # ========================================================
    # QUALITY GATES
    # ========================================================

    print("\n")
    print("=" * 100)
    print("QUALITY GATES")
    print("=" * 100)
    print()

    gate_1 = print_gate_result(
        "Recall@1",
        recall_at_1,
        MIN_RECALL_AT_1
    )

    gate_3 = print_gate_result(
        "Recall@3",
        recall_at_3,
        MIN_RECALL_AT_3
    )

    gate_5 = print_gate_result(
        "Recall@5",
        recall_at_5,
        MIN_RECALL_AT_5
    )

    gate_10 = print_gate_result(
        "Recall@10",
        recall_at_10,
        MIN_RECALL_AT_10
    )


    # ========================================================
    # OVERALL RESULT
    # ========================================================

    all_passed = all([
        gate_1,
        gate_3,
        gate_5,
        gate_10
    ])

    print("\n")
    print("=" * 100)

    if all_passed:

        print(
            "OVERALL REGRESSION RESULT: PASS"
        )

        print(
            "No retrieval quality regression detected."
        )

    else:

        print(
            "OVERALL REGRESSION RESULT: FAIL"
        )

        print(
            "Retrieval quality dropped below "
            "one or more minimum thresholds."
        )

    print("=" * 100)

    return all_passed


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":

    passed = run_regression_evaluation()

    if passed:
        sys.exit(0)
    else:
        sys.exit(1)