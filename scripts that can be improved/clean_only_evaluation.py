import json
import os

with open("dataset_results.json", "r", encoding="utf-8") as f:
    results = json.load(f)

clean_results = [r for r in results if "clean" in r["path"].lower()]

total = len(clean_results)
pred_clean = sum(1 for r in clean_results if r["prediction"] == "clean")
pred_scratched = sum(1 for r in clean_results if r["prediction"] == "scratched")

fpr = pred_scratched / total if total > 0 else 0

print("Total clean files tested:", total)
print("Predicted clean:", pred_clean)
print("Predicted scratched:", pred_scratched)
print("False Positive Rate:", fpr)