"""Random Forest: count the words, then let 500 decision trees vote.

Run with:  python -m phish.forest
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline

from phish.data import DATA, SEED
from phish.score import TESTS, save_predictions


def make_model(seed=SEED):
    return make_pipeline(
        # TF-IDF turns an email into numbers: how often each word or word pair
        # appears, scaled down when it is common in every email.
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20_000, sublinear_tf=True),
        RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
    )


if __name__ == "__main__":
    for experiment, tests in TESTS.items():
        train = pd.read_csv(DATA / f"{experiment}_train.csv")
        model = make_model().fit(train.text, train.label)
        for test in tests:
            emails = pd.read_csv(DATA / f"{test}_test.csv")
            save_predictions("random_forest", test, emails, model.predict_proba(emails.text)[:, 1])
        if experiment == "mixed":
            words, forest = model[0], model[1]
            top = pd.Series(forest.feature_importances_, words.get_feature_names_out())
            top.nlargest(30).rename("importance").round(4).to_csv(
                "results/forest_top_words.csv", index_label="word")
            joblib.dump(model, "models/random_forest.joblib")
