from contextlib import redirect_stdout
from io import StringIO
from src.retrieval import retrieve
from src.evaluation_queries import EVALUATION_DATA

THRESHOLDS = [-5.0, -5.5, -6.0, -6.5, -7.0, -7.5, -8.0, -8.5, -9.0]

def calculate_metrics(results):
    tp = tn = fp = fn = 0

    for expected, predicted in results:
        if expected and predicted:
            tp += 1
        elif not expected and not predicted:
            tn += 1
        elif not expected and predicted:
            fp += 1
        else:
            fn += 1

    accuracy = (tp + tn) / len(results)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    return tp, tn, fp, fn, accuracy, precision, recall, f1

print("\n" + "=" * 100)
print("THRESHOLD TUNING")
print("=" * 100)

for threshold in THRESHOLDS:
    results = []

    for item in EVALUATION_DATA:
        with redirect_stdout(StringIO()):
            result = retrieve(item["query"])

        best_score = result["results"][0][1]
        predicted = best_score >= threshold

        results.append((item["answerable"], predicted))

    tp, tn, fp, fn, accuracy, precision, recall, f1 = calculate_metrics(results)

    print(
        f"Threshold: {threshold:5.1f} | "
        f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn} | "
        f"Accuracy: {accuracy * 100:6.2f}% | "
        f"Precision: {precision * 100:6.2f}% | "
        f"Recall: {recall * 100:6.2f}% | "
        f"F1: {f1 * 100:6.2f}%"
    )