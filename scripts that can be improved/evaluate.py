import json
import os

with open("dataset_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

with open("labels.json", "r", encoding="utf-8") as f:
    labels_raw = json.load(f)

labels = {os.path.basename(item["file"]): item["label"] for item in labels_raw}

tp = tn = fp = fn = 0
total = 0

for r in results:
    fname = os.path.basename(r["path"])
    pred = r["prediction"]
    true = labels.get(fname)

    if true is None:
        print("No label found for:", fname)
        continue

    total += 1

    if pred == "scratched" and true == "scratched":
        tp += 1
    elif pred == "clean" and true == "clean":
        tn += 1
    elif pred == "scratched" and true == "clean":
        fp += 1
    elif pred == "clean" and true == "scratched":
        fn += 1

accuracy = (tp + tn) / total if total else 0
precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

print("Matched files:", total)
print("TP:", tp)
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)