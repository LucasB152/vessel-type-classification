import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import compute_features, load_data

if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()

    train_inputs = compute_features(train_tracks, train_static)
    train_labels = train_labels.loc[train_inputs.index]
    train_outputs = train_labels["label"]
    groups = train_labels["vessel_id"]

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(),
    )

    param_grid = {
        "kneighborsclassifier__n_neighbors": [7, 15, 20, 25],
    }

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    train_idx, test_idx = next(splitter.split(train_inputs, train_outputs, groups))

    X_train, y_train, g_train = (train_inputs.iloc[train_idx],
                                train_outputs.iloc[train_idx],
                                groups.iloc[train_idx])
    X_test, y_test = train_inputs.iloc[test_idx], train_outputs.iloc[test_idx]

    search = GridSearchCV(pipeline, param_grid, cv=GroupKFold(n_splits=5), scoring="accuracy")
    search.fit(X_train, y_train, groups=g_train)

    print("Best k:", search.best_params_)
    print(f"CV accuracy (on the 70 %): {search.best_score_:.3f}")

    test_accuracy = search.best_estimator_.score(X_test, y_test)
    print(f"Accuracy on the vessels put aside: {test_accuracy:.3f}")
