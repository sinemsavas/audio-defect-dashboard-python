import json

with open("dataset_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

best = None

for t_main in [2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1]:
    for t_extra in [5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4]:
        tp = tn = fp = fn = 0

        for r in results:
            true = r["label"]

            pred = "clean" if (
                r["event_density_main"] < t_main and
                r["event_density_extra"] < t_extra
            ) else "scratched"

            if pred == "scratched" and true == "scratched":
                tp += 1
            elif pred == "clean" and true == "clean":
                tn += 1
            elif pred == "scratched" and true == "clean":
                fp += 1
            elif pred == "clean" and true == "scratched":
                fn += 1

        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

        candidate = {
            "t_main": t_main,
            "t_extra": t_extra,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        if best is None or candidate["f1"] > best["f1"]:
            best = candidate

print("Best thresholds found:")
for k, v in best.items():
    print(f"{k}: {v}")