"""Compare the methods on data/evaluation.csv (columns: text, reference)."""
import csv
import time
from pathlib import Path

from keyword_extraction_tfidf import DATA
from pipeline import run


def metrics(found, expected):
    found = {t.casefold() for t in found}
    expected = {t.casefold() for t in expected}
    tp = len(found & expected)
    precision = tp / len(found) if found else 0.0
    recall = tp / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return precision, recall, f1


def main():
    with open(DATA, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["text"] and r["reference"]]
    if not rows:
        print("Add texts and reference hashtags to data/evaluation.csv first.")
        return
    averages = {}
    for method in ("grammar", "tfidf"):
        totals = [0.0] * 4
        for row in rows:
            start = time.perf_counter()
            tags = run(row["text"], method, 5)["hashtags"]
            values = (*metrics(tags, row["reference"].split()), time.perf_counter() - start)
            totals = [a + b for a, b in zip(totals, values)]
        p, r, f1, seconds = (t / len(rows) for t in totals)
        averages[method] = [p, r, f1]
        print(f"{method}: precision {p:.2f}  recall {r:.2f}  F1 {f1:.2f}  time {seconds:.3f}s")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for offset, (method, values) in zip((-0.2, 0.2), averages.items()):
        plt.bar([i + offset for i in range(3)], values, 0.4, label=method)
    plt.xticks(range(3), ["Precision", "Recall", "F1"])
    plt.ylim(0, 1)
    plt.legend()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/performance_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
