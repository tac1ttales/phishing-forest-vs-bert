"""Turn saved predictions into the numbers in results/.

Run with:  python -m phish.score
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

# Which tests each training set is used for.
TESTS = {"mixed": ["mixed", "synthetic"], "unseen": ["unseen"]}
MODELS = {"random_forest": "Random Forest", "bert": "BERT"}
RESULTS = Path("results")


def save_predictions(model, test, emails, probability):
    """Save the phishing probability of each test email (no email text)."""
    out = emails[["source", "year", "label"]].assign(phishing_probability=np.round(probability, 5))
    out.to_csv(RESULTS / f"{test}_{model}.csv", index_label="email")
    print(model, test, measure(out.label, out.phishing_probability), flush=True)


def measure(label, probability, threshold=0.5):
    guess = np.asarray(probability) >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        label, guess, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(label, guess, labels=[0, 1]).ravel()
    return {"accuracy": round(float(np.mean(guess == np.asarray(label))), 4),
            "precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "roc_auc": round(float(roc_auc_score(label, probability)), 4),
            "caught": int(tp), "missed": int(fn), "false_alarms": int(fp), "cleared": int(tn)}


def compare(label, forest, bert, rounds=2000, seed=42):
    """95% interval for (BERT F1 - Random Forest F1), by resampling the test emails.

    If the interval contains 0, the test set is too small to name a winner.
    """
    rng = np.random.default_rng(seed)
    label, a, b = np.asarray(label) == 1, np.asarray(forest) >= 0.5, np.asarray(bert) >= 0.5

    def f1(y, g):
        return 2 * (y & g).sum() / max(y.sum() + g.sum(), 1)

    gaps = []
    for _ in range(rounds):
        i = rng.integers(0, len(label), len(label))
        gaps.append(f1(label[i], b[i]) - f1(label[i], a[i]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {"f1_gap": round(float(f1(label, b) - f1(label, a)), 4),
            "low": round(float(low), 4), "high": round(float(high), 4)}


def main():
    report = {}
    for test in ["mixed", "unseen", "synthetic"]:
        rows = {m: pd.read_csv(RESULTS / f"{test}_{m}.csv") for m in MODELS}
        label = rows["bert"].label
        assert (label == rows["random_forest"].label).all()
        report[test] = {"emails": len(label), "phishing": int(label.sum())}
        for m, frame in rows.items():
            report[test][m] = measure(label, frame.phishing_probability)
            caught = frame[frame.label == 1].groupby("source").phishing_probability
            report[test][m]["recall_by_source"] = {
                s: round(float((p >= 0.5).mean()), 4) for s, p in caught}
        report[test]["bert_minus_forest"] = compare(
            label, *(rows[m].phishing_probability for m in MODELS))
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for test, r in report.items():
        print(f"\n{test}: {r['emails']} emails, BERT minus forest F1 {r['bert_minus_forest']}")
        print(pd.DataFrame({MODELS[m]: r[m] for m in MODELS}).drop("recall_by_source").T.to_string())


if __name__ == "__main__":
    main()
