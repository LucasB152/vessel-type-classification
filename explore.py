import pandas as pd

from features import load_data


def prepare_dataset():
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()

    datasets = {
        "train_tracks": train_tracks,
        "train_static": train_static,
        "train_labels": train_labels,
        "test_tracks": test_tracks,
        "test_static": test_static,
    }
    for name, df in datasets.items():
        print(f"\n=== {name} — shape {df.shape} ===")
        print(df.head())

    print("\n=== Missing values ===")
    print(train_tracks.isna().sum())
    print(train_static.isna().sum())

    print("\n=== Statistics ===")
    print(train_static.describe())
    print(train_tracks[["sog", "cog", "heading"]].describe())

    print("\n=== Vessel Analysis ===")
    print(train_labels["label"].value_counts())
    print(train_labels.groupby("vessel_id").size().describe())

    SPEED_THRESHOLD = 50    # knots
    LENGTH_THRESHOLD = 3    # metres

    # implausibly fast positions
    too_fast = train_tracks["sog"] > SPEED_THRESHOLD
    print(f"Positions > {SPEED_THRESHOLD} knots: {too_fast.sum()} "
          f"({too_fast.mean() * 100:.2f} % of positions)")
    print(f"Tracks affected: {train_tracks.loc[too_fast, 'track_id'].nunique()}")

    # per class: label of each position through its track_id
    labels_per_position = train_tracks["track_id"].map(train_labels["label"])
    print(labels_per_position[too_fast].value_counts())

    # implausibly small ships
    too_small = train_static["length"] < LENGTH_THRESHOLD
    print(f"\nTracks with length < {LENGTH_THRESHOLD} m: {too_small.sum()}")

    # per class (train_static and train_labels are both indexed by track_id)
    print(train_labels.loc[too_small[too_small].index, "label"].value_counts())


if __name__ == "__main__":
    prepare_dataset()
