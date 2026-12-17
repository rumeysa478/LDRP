"""
Hyper-parameter search for the Random Forest (run once, offline).

* Uses ONLY the training split (the test set is never touched).
* 5-fold stratified cross-validation inside RandomizedSearchCV.
* Writes data/best_params.json and data/cv_results.csv, which app.py displays.

Usage: python tune_model.py [--n-iter 10] [--cv 5]
"""
import argparse
import json

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from common import (
    BEST_PARAMS_PATH,
    CV_RESULTS_PATH,
    RANDOM_STATE,
    build_pipeline,
    load_data,
    split_data,
)

PARAM_DISTRIBUTIONS = {
    "classifier__n_estimators": [100, 150],
    "classifier__max_depth": [8, 10, 12, 16, 20],
    "classifier__min_samples_leaf": [1, 2, 5, 10],
    "classifier__max_features": ["sqrt", 0.3],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=10)
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = split_data(load_data())

    search = RandomizedSearchCV(
        estimator=build_pipeline({"n_estimators": 100}),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=args.n_iter,
        cv=StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy",
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
        verbose=1,
    )
    search.fit(X_train, y_train)  # training set only

    results = pd.DataFrame(search.cv_results_)
    keep = [c for c in results.columns if c.startswith("param_")] + [
        "mean_test_score", "std_test_score", "rank_test_score",
    ]
    results = results[keep].sort_values("rank_test_score")
    results.columns = [c.replace("param_classifier__", "") for c in results.columns]
    results.to_csv(CV_RESULTS_PATH, index=False)

    best = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    info = {
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
        "cv_mean_accuracy": float(search.best_score_),
        "cv_folds": args.cv,
        "n_iter": args.n_iter,
        "searched_on": "training set only",
    }
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
