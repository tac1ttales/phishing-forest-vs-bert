"""BERT: take a model that already learned English and teach it phishing.

Run with:  python -m phish.bert            (both experiments)
           python -m phish.bert mixed      (one of them)
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from phish.data import DATA, SEED
from phish.score import TESTS, save_predictions

NAME = "google-bert/bert-base-uncased"
MAX_TOKENS = 192   # BERT only reads this many word pieces; the rest is cut off
BATCH = 16
EPOCHS = 2
LEARNING_RATE = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    return torch.autocast(DEVICE, dtype=torch.bfloat16)  # smaller numbers, much faster


def batches(tokens, shuffle):
    """Put emails of similar length together, so little time goes to padding."""
    lengths = np.array([len(ids) for ids in tokens["input_ids"]])
    noise = np.random.uniform(0, 20, len(lengths)) if shuffle else 0
    order = np.argsort(lengths + noise, kind="stable")
    groups = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    if shuffle:
        np.random.shuffle(groups)
    return groups


def load_tokenizer(name=NAME):
    tokenizer = AutoTokenizer.from_pretrained(name)
    # If the vocabulary file is missing, every word silently becomes "unknown"
    # and BERT learns nothing, so stop here instead.
    if tokenizer.unk_token_id in tokenizer("please verify your account")["input_ids"]:
        raise RuntimeError("BERT's vocabulary did not load; check the download")
    return tokenizer


def train(texts, labels):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tokenizer = load_tokenizer()
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(DEVICE)
    tokens = tokenizer(list(texts), truncation=True, max_length=MAX_TOKENS)
    labels = torch.tensor(np.asarray(labels))
    steps = EPOCHS * len(batches(tokens, False))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    # Start gently, then slow down towards the end.
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / (0.1 * steps), (steps - s) / (0.9 * steps)))

    model.train()
    step, start = 0, time.time()
    for epoch in range(EPOCHS):
        for rows in batches(tokens, True):
            batch = tokenizer.pad({k: [tokens[k][i] for i in rows] for k in tokens},
                                  return_tensors="pt").to(DEVICE)
            with autocast():
                loss = model(**batch, labels=labels[rows].to(DEVICE)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 25 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f} "
                      f"{time.time() - start:.0f}s", flush=True)
    return tokenizer, model


@torch.inference_mode()
def predict(tokenizer, model, texts):
    model.eval()
    tokens = tokenizer(list(texts), truncation=True, max_length=MAX_TOKENS)
    result = np.zeros(len(tokens["input_ids"]))
    for rows in batches(tokens, False):
        batch = tokenizer.pad({k: [tokens[k][i] for i in rows] for k in tokens},
                              return_tensors="pt").to(DEVICE)
        with autocast():
            logits = model(**batch).logits
        result[rows] = logits.float().softmax(-1)[:, 1].cpu().numpy()
    return result


if __name__ == "__main__":
    for experiment in sys.argv[1:] or TESTS:
        emails = pd.read_csv(DATA / f"{experiment}_train.csv")
        tokenizer, model = train(emails.text, emails.label)
        model.save_pretrained(f"models/bert_{experiment}")
        tokenizer.save_pretrained(f"models/bert_{experiment}")
        for test in TESTS[experiment]:
            emails = pd.read_csv(DATA / f"{test}_test.csv")
            save_predictions("bert", test, emails, predict(tokenizer, model, emails.text))
