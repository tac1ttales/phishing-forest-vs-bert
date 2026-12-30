"""Try both models on one email.

Run with:  python -m phish.check email.txt     (after training both models)
"""
import sys
from pathlib import Path

import joblib
from transformers import AutoModelForSequenceClassification

from phish.bert import load_tokenizer, predict
from phish.data import clean

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    text = [clean(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))]
    forest = joblib.load("models/random_forest.joblib")
    folder = "models/bert_mixed"
    bert = predict(load_tokenizer(folder),
                   AutoModelForSequenceClassification.from_pretrained(folder), text)[0]
    print(f"Random Forest: {forest.predict_proba(text)[0, 1]:.0%} likely phishing")
    print(f"BERT:          {bert:.0%} likely phishing")
