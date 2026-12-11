import os

import numpy as np
import pandas as pd

DATA_DIR = "data"


def load_data(data_dir=DATA_DIR):
    """Return the learning data and the test data (files of data.zip expected in data_dir)."""

    def read(name, **kw):
        return pd.read_csv(os.path.join(data_dir, name), **kw)

    train_tracks = read("train_tracks.csv")
    train_static = read("train_static.csv", index_col="track_id")
    train_labels = read("train_labels.csv", index_col="track_id")
    test_tracks = read("test_tracks.csv")
    test_static = read("test_static.csv", index_col="track_id")
    return train_tracks, train_static, train_labels, test_tracks, test_static

EARTH_RADIUS_KM = 6371
STOPPED_SPEED = 0.5
TURN_THRESHOLD = 10
BIG_TURN_THRESHOLD = 30


def distance_between_2_points_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (haversine formula), works element-wise on whole columns."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    hav = (np.sin((lat2 - lat1) / 2) ** 2
           + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(hav))


def wrap_angle(angle):
    """Bring an angle difference back into [-180, 180)."""
    return (angle + 180) % 360 - 180


def compute_features(tracks, static):
    points = tracks.sort_values(["track_id", "t"]).reset_index(drop=True)
    points_by_track = points.groupby("track_id")

    points["step_km"] = distance_between_2_points_km(points_by_track["lat"].shift(), points_by_track["lon"].shift(), points["lat"], points["lon"])
    points["delta_time"] = points_by_track["t"].diff()

    points["delta_speed"] = points_by_track["sog"].diff().abs()

    sog_q95 = points_by_track["sog"].quantile(0.95)
    point_sog_q95 = points["track_id"].map(sog_q95)

    points["stopped"] = points["sog"] <= STOPPED_SPEED
    points["slow"] = points["sog"] <= 0.3 * point_sog_q95
    points["fast"] = points["sog"] > 0.7 * point_sog_q95

    moving = points["sog"] > STOPPED_SPEED
    both_moving = moving & moving.groupby(points["track_id"]).shift(fill_value=False)
    turn = wrap_angle(points_by_track["cog"].diff()).where(both_moving)
    points["turn"] = turn
    points["abs_turn"] = turn.abs()
    points["is_turn"] = (points["abs_turn"] >= TURN_THRESHOLD)
    points["big_turn"] = (points["abs_turn"] >= BIG_TURN_THRESHOLD).astype(float).where(turn.notna())

    points["cog_missing"] = points["cog"].isna()
    points["heading_missing"] = points["heading"].isna()
    points["drift"] = wrap_angle(points["heading"] - points["cog"]).abs().where(moving)
    points["sog_moving"] = points["sog"].where(moving)

    points_by_track = points.groupby(points["track_id"])
    track_features = points_by_track.agg(
        mean_interval_seconds=("delta_time", "mean"),
        max_gap_seconds=("delta_time", "max"),
        start_latitude=("lat", "first"),
        end_latitude=("lat", "last"),
        latitude_min=("lat", "min"),
        latitude_max=("lat", "max"),
        longitude_min=("lon", "min"),
        longitude_max=("lon", "max"),
        mean_latitude=("lat", "mean"),
        speed_mean_kn=("sog", "mean"),
        speed_min_kn=("sog", "min"),
        cruise_speed_kn=("sog_moving", "median"),
        frac_stopped=("stopped", "mean"),
        frac_slow=("slow", "mean"),
        frac_fast=("fast", "mean"),
        speed_change_mean_kn=("delta_speed", "mean"),
        speed_change_max_kn=("delta_speed", "max"),
        n_turns=("is_turn", "sum"),
        turn_mean_deg=("abs_turn", "mean"),
        turn_max_deg=("abs_turn", "max"),
        frac_big_turns=("big_turn", "mean"),
        total_turn=("abs_turn", "sum"),
        frac_course_missing=("cog_missing", "mean"),
        frac_heading_missing=("heading_missing", "mean"),
        drift_median_deg=("drift", "median"),
    )

    track_features["speed_q10_kn"] = points_by_track["sog"].quantile(0.10)
    track_features["speed_q95_kn"] = sog_q95

    duration_s = points_by_track["t"].last() - points_by_track["t"].first()
    duration_h = (duration_s / 3600).where(duration_s > 0)
    track_features["turn_deg_per_hour"] = track_features["total_turn"] / duration_h
    track_features = track_features.drop(columns=["total_turn"])

    distance_km = points_by_track["step_km"].sum()
    straight = distance_between_2_points_km(track_features["start_latitude"], points_by_track["lon"].first(), track_features["end_latitude"], points_by_track["lon"].last())
    track_features["straightness"] = (straight / distance_km).where(distance_km > 0)

    lat_mid = (track_features["latitude_min"] + track_features["latitude_max"]) / 2
    track_features["bbox_height_km"] = distance_between_2_points_km(track_features["latitude_min"], track_features["longitude_min"], track_features["latitude_max"], track_features["longitude_min"])
    track_features["bbox_width_km"] = distance_between_2_points_km(lat_mid, track_features["longitude_min"], lat_mid, track_features["longitude_max"])
    track_features["bbox_diagonal_km"] = np.hypot(track_features["bbox_height_km"], track_features["bbox_width_km"])
    track_features = track_features.drop(columns=["latitude_min", "latitude_max", "longitude_min", "longitude_max"])

    track_features = track_features.join(static)
    track_features["length_width_ratio"] = track_features["length"] / track_features["width"]

    return track_features


if __name__ == "__main__":
    train_tracks, train_static, train_labels, test_tracks, test_static = load_data()

    features = compute_features(train_tracks, train_static)
    print(f"=== features — shape {features.shape} ===")
    print(features.head().T.to_string())

    train_labels = train_labels.loc[features.index]
    expected_outputs = train_labels["label"]
    groups = train_labels["vessel_id"]