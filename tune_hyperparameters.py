"""5-fold cross-validation (grouped by vessel) of the HistGradientBoosting hyperparameters of vessel_classifier.py.

Same pipeline as the final model (49 features: compute_features + the 7 geo encoders), without bagging nor smoothing.
Compares the current hyperparameters with N_CANDIDATES random ones, on accuracy and Brier score.
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterSampler
from sklearn.pipeline import make_pipeline

from features import compute_features, load_data
from vessel_classifier import geo_encoders

N_FOLDS = 5
N_CANDIDATES = 24
N_JOBS = 4   # parallel fits; run with OMP_NUM_THREADS=2 so 4 x 2 threads fill the 8 cores
CURRENT = {"learning_rate": 0.065, "max_leaf_nodes": 47, "min_samples_leaf": 41, "l2_regularization": 0.36}
SPACE = {"learning_rate": loguniform(0.02, 0.2), "max_leaf_nodes": randint(15, 128),
         "min_samples_leaf": randint(10, 121), "l2_regularization": uniform(0, 2)}


def neg_brier(estimator, X, y):
    proba = estimator.predict_proba(X)
    truth = (np.asarray(y)[:, None] == estimator.classes_[None, :]).astype(float)
    return -((proba - truth) ** 2).sum(axis=1).mean()


if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    X = compute_features(train_tracks, train_static)
    labels = train_labels.loc[X.index]
    y, groups = labels["label"], labels["vessel_id"]
    all_tracks = pd.concat([train_tracks, test_tracks])

    step = "histgradientboostingclassifier__"
    candidates = [CURRENT] + list(ParameterSampler(SPACE, n_iter=N_CANDIDATES, random_state=0))
    grid = [{step + k: [v] for k, v in c.items()} for c in candidates]
    pipeline = make_pipeline(*geo_encoders(all_tracks, groups),
                             HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, random_state=0))
    search = GridSearchCV(pipeline, grid, cv=GroupKFold(N_FOLDS), scoring={"accuracy": "accuracy", "brier": neg_brier},
                          refit=False, n_jobs=N_JOBS, verbose=1)

    start = time.perf_counter()
    search.fit(X, y, groups=groups)
    print(f"Search done in {(time.perf_counter() - start) / 60:.1f} min ({len(candidates)} candidates x {N_FOLDS} folds)")

    r = search.cv_results_
    table = pd.DataFrame([{k: c[k] for k in CURRENT} for c in candidates])
    table["accuracy"], table["acc_std"] = r["mean_test_accuracy"], r["std_test_accuracy"]
    table["brier"], table["brier_std"] = -r["mean_test_brier"], r["std_test_brier"]
    table["fit_s"] = r["mean_fit_time"]
    table.insert(0, "candidate", ["CURRENT"] + [f"#{i}" for i in range(1, len(candidates))])
    pd.set_option("display.width", 200)
    print(table.sort_values("accuracy", ascending=False).round(4).to_string(index=False))
    table.to_csv("tuning_results.csv", index=False)
    print("Results saved to 'tuning_results.csv'")
