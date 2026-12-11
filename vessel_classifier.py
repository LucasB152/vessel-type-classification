import pandas as pd
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from features import compute_features, load_data
from geo_encoder import GeoClassShare, track_cells
from vessel_link import SameVesselLinker

VALIDATION_SIZE = 0.2
N_BAGS = 5              
BAG_SAMPLES = 0.8

def geo_encoders(tracks, vessel_ids):
    slow = tracks[tracks["sog"] < 3]
    specs = [(tracks, 0.05, None, "g05", ["Cargo", "Passenger", "Tanker"]),
             (tracks, 0.2, None, "g2", ["Cargo", "Service"]),
             (tracks, 0.5, None, "g5", ["Cargo", "Passenger"]),
             (slow, 0.05, None, "s05", ["Cargo", "Passenger", "Service", "Tanker"]),
             (slow, 0.2, None, "s2", ["Cargo", "Passenger"]),
             (tracks, 0.1, 4, "d1", ["Tanker"]),
             (tracks, 0.5, 4, "d5", ["Cargo", "Fishing", "Recreational", "Service", "Tanker"])]
    return [GeoClassShare(track_cells(t, deg, bins), vessel_ids, prefix=p, classes=c) for t, deg, bins, p, c in specs]


def fit_model(tracks, vessel_ids, X_fit, y_fit):
    classifier = HistGradientBoostingClassifier(
        max_iter=1000,
        early_stopping=True,
        random_state=0,
        learning_rate=0.065,
        max_leaf_nodes=47,
        min_samples_leaf=41,
        l2_regularization=0.36
    )
    if N_BAGS > 1:
        classifier = BaggingClassifier(estimator=classifier, n_estimators=N_BAGS, max_samples=BAG_SAMPLES,
                                       bootstrap=False, random_state=0)
    model = make_pipeline(*geo_encoders(tracks, vessel_ids), classifier)
    return model.fit(X_fit, y_fit)


def predict_proba(model, X):
    """Class probabilities as a DataFrame indexed like X."""
    return pd.DataFrame(model.predict_proba(X), index=X.index, columns=model.classes_)


def brier_score(proba, y):
    """Mean over tracks of sum over classes of (predicted probability - 1 if true class else 0)^2. 0 = perfect, 2 = worst."""
    truth = pd.get_dummies(y).reindex(columns=proba.columns, fill_value=False).astype(float)
    return ((proba.values - truth.values) ** 2).sum(axis=1).mean()


def write_submission(track_ids, predictions, probabilities, classes, estimated_score, path="submission.csv"):
    """Columns: Id, Predicted, then P_<class> per class. The second line holds the estimated test accuracy."""
    sub = pd.DataFrame({"Id": track_ids, "Predicted": predictions})
    for k, c in enumerate(classes):
        sub[f"P_{c}"] = probabilities[:, k]
    with open(path, "w") as f:
        f.write(",".join(sub.columns) + "\n")
        f.write(f"Estimated,{estimated_score}" + ",0" * len(classes) + "\n")
        sub.to_csv(f, index=False, header=False)
    print(f"Submission written to '{path}' ({len(sub)} tracks).")


if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()
    X_train = compute_features(train_tracks, train_static)
    X_test = compute_features(test_tracks, test_static)
    labels = train_labels.loc[X_train.index]
    y_train, groups_train = labels["label"], labels["vessel_id"]
    all_tracks = pd.concat([train_tracks, test_tracks])

    a, b = next(GroupShuffleSplit(n_splits=1, test_size=VALIDATION_SIZE, random_state=0).split(X_train, y_train, groups_train))
    Xa, Xb = X_train.iloc[a], X_train.iloc[b]

    model = fit_model(all_tracks, groups_train, Xa, y_train.iloc[a])
    linker = SameVesselLinker().fit(train_tracks, Xa, groups_train.iloc[a])
    proba = predict_proba(model, Xb)
    smoothed = linker.smooth(proba, train_tracks, Xb)
    raw_acc = (proba.idxmax(axis=1) == y_train.iloc[b]).mean()
    acc = (smoothed.idxmax(axis=1) == y_train.iloc[b]).mean()
    print(f"Validation accuracy: raw {raw_acc:.4f}  smoothed {acc:.4f}")
    print(f"Validation Brier:    raw {brier_score(proba, y_train.iloc[b]):.4f}  smoothed {brier_score(smoothed, y_train.iloc[b]):.4f}")

    model = fit_model(all_tracks, groups_train, X_train, y_train)
    linker = SameVesselLinker().fit(train_tracks, X_train, groups_train)
    proba_test = linker.smooth(predict_proba(model, X_test), test_tracks, X_test)
    write_submission(X_test.index, proba_test.idxmax(axis=1).values, proba_test.values,
                     classes=proba_test.columns, estimated_score=float(acc))
