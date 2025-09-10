import csv
import matplotlib.pyplot as plt

configs = [
    ("k=0.5, b=0.25", "accuracy_k0.5_b0.25.csv"),
    ("k=1.2, b=0.75", "accuracy_k1.2_b0.75.csv"),
    ("k=2.0, b=1.0",  "accuracy_k2.0_b1.0.csv"),
]

labels, means = [], []
for label, fname in configs:
    vals = []
    with open(fname, newline="") as f:
        for row in csv.DictReader(f):
            vals.append(float(row["OverallAccuracy"]))
    labels.append(label)
    means.append(sum(vals) / len(vals) if vals else 0.0)

plt.figure()
plt.plot(labels, means, marker="o")
plt.title("Q1: Overall accuracy (avg over 12 topics)")
plt.xlabel("(k, b)")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.tight_layout()
plt.savefig("q1_bm25_overall.png")
print("Saved q1_bm25_overall.png")
