def calculate_metrics(results):
    tp = sum(
        1 for r in results
        if r["expected"] is True and r["predicted"] is True
    )

    tn = sum(
        1 for r in results
        if r["expected"] is False and r["predicted"] is False
    )

    fp = sum(
        1 for r in results
        if r["expected"] is False and r["predicted"] is True
    )

    fn = sum(
        1 for r in results
        if r["expected"] is True and r["predicted"] is False
    )

    total = len(results)

    accuracy = (tp + tn) / total if total else 0

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_queries():
    results = []

    print("\n" + "=" * 100)
    print("ANSWERABILITY EVALUATION")
    print("=" * 100)

    for item in EVALUATION_DATA:
        query = item["query"]
        expected = item["answerable"]

        result = retrieve(query)

        predicted = result["answerable"]

        reranked_results = result["results"]

        if reranked_results:
            scores = [
                score
                for _, score in reranked_results
            ]

            best_score = scores[0]

            avg_top3 = (
                sum(scores[:3]) /
                min(3, len(scores))
            )

            second_score = (
                scores[1]
                if len(scores) > 1
                else -999
            )

            score_gap = (
                best_score -
                second_score
            )
        else:
            best_score = None
            avg_top3 = None
            score_gap = None

        correct = predicted == expected

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
            "best_score": best_score,
            "avg_top3": avg_top3,
            "score_gap": score_gap
        })

        print("\n" + "-" * 100)
        print(f"Query: {query}")
        print(f"Expected:  {expected}")
        print(f"Predicted: {predicted}")
        print(f"Correct:   {correct}")

        if best_score is not None:
            print(f"Best score: {best_score:.4f}")
            print(f"Average top-3: {avg_top3:.4f}")
            print(f"Score gap: {score_gap:.4f}")


    # ========================================================
    # METRICS
    # ========================================================

    metrics = calculate_metrics(results)

    print("\n" + "=" * 100)
    print("EVALUATION RESULTS")
    print("=" * 100)

    print(f"Total queries: {len(results)}")
    print()

    print(f"True Positives:  {metrics['tp']}")
    print(f"True Negatives:  {metrics['tn']}")
    print(f"False Positives: {metrics['fp']}")
    print(f"False Negatives: {metrics['fn']}")

    print()

    print(
        f"Accuracy:  {metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision: {metrics['precision'] * 100:.2f}%"
    )

    print(
        f"Recall:    {metrics['recall'] * 100:.2f}%"
    )

    print(
        f"F1 Score:  {metrics['f1'] * 100:.2f}%"
    )


    # ========================================================
    # MISCLASSIFIED QUERIES
    # ========================================================

    incorrect = [
        result
        for result in results
        if not result["correct"]
    ]

    print("\n" + "=" * 100)
    print("MISCLASSIFIED QUERIES")
    print("=" * 100)

    if not incorrect:
        print("No misclassified queries.")
    else:
        for result in incorrect:
            print("\nQuery:", result["query"])
            print(
                f"Expected: {result['expected']}"
            )
            print(
                f"Predicted: {result['predicted']}"
            )
            print(
                f"Best score: {result['best_score']}"
            )
            print(
                f"Average top-3: {result['avg_top3']}"
            )
            print(
                f"Score gap: {result['score_gap']}"
            )


    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    evaluate_queries()