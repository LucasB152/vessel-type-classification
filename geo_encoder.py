import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold


def track_cells(tracks, cell_deg=0.1, cog_bins=None):
    """One row per (track_id, grid cell visited).

    cog_bins: also split each cell by course (e.g. 4 -> N/E/S/W), so the two directions of a lane differ.
    Pass a filtered tracks table (e.g. tracks[tracks.sog < 3]) to encode only where vessels go slowly.
    """
    if cog_bins:
        tracks = tracks.dropna(subset=["cog"])
    cell = np.floor(tracks["lat"] / cell_deg).astype(int) * 100_000 + np.floor(tracks["lon"] / cell_deg).astype(int)
    if cog_bins:
        cell = cell * 10 + np.floor(tracks["cog"] / (360 / cog_bins)).astype(int) % cog_bins
    return pd.DataFrame({"track_id": tracks["track_id"].values, "cell": cell.values}).drop_duplicates()


def class_shares_per_cell(cells, labels, smoothing):
    """For each cell: share of each class among the labelled tracks crossing it.

    labels: Series track_id -> class. A cell crossed by few tracks stays close to the global share.
    """
    onehot = pd.get_dummies(labels).astype(float)
    visits = cells[cells["track_id"].isin(labels.index)]
    counts = onehot.loc[visits["track_id"]].groupby(visits["cell"].values).sum() 
    global_share = onehot.mean()
    shares = (counts + smoothing * global_share).div(counts.sum(axis=1) + smoothing, axis=0)
    return shares, global_share


def mean_share_per_track(cells, track_ids, shares, global_share, prefix, classes=None):
    """For each track: mean of the shares of the cells it crosses (unknown cell, or no cell at all -> global share)."""
    visits = cells[cells["track_id"].isin(track_ids)]
    per_visit = shares.reindex(visits["cell"]).fillna(global_share)
    per_visit.index = visits["track_id"].values
    out = per_visit.groupby(level=0).mean().reindex(track_ids).fillna(global_share)
    if classes is not None:
        out = out[list(classes)]
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    return out


class GeoClassShare(BaseEstimator, TransformerMixin):
    """Adds one column per class: share of that class among training tracks crossing the same cells.

    Uses the labels, so it must be fitted inside each CV fold (it is, as a pipeline step).
    X must be indexed by track_id.
    """

    def __init__(self, cells, vessel_ids, smoothing=10, n_splits=5, prefix="geo", classes=None):
        self.cells = cells
        self.vessel_ids = vessel_ids
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.prefix = prefix
        self.classes = classes

    def fit(self, X, y):
        """Learn the shares per cell from all training tracks (used later by transform)."""
        labels = pd.Series(np.asarray(y), index=X.index)
        self.shares_, self.global_share_ = class_shares_per_cell(self.cells, labels, self.smoothing)
        return self

    def transform(self, X):
        """Add the geographic columns to new tracks (validation, test)."""
        geo = mean_share_per_track(self.cells, X.index, self.shares_, self.global_share_, self.prefix, self.classes)
        return pd.concat([X, geo.set_axis(X.index)], axis=1)

    def fit_transform(self, X, y):
        """Add the geographic columns to the training tracks, without any track seeing its own label.

        Each group of vessels is encoded with shares learnt on the other groups only.
        """
        labels = pd.Series(np.asarray(y), index=X.index)
        parts = []
        for learn_rows, encode_rows in GroupKFold(self.n_splits).split(X, labels, self.vessel_ids.loc[X.index]):
            shares, global_share = class_shares_per_cell(self.cells, labels.iloc[learn_rows], self.smoothing)
            parts.append(mean_share_per_track(self.cells, X.index[encode_rows], shares, global_share, self.prefix, self.classes))
        geo = pd.concat(parts).reindex(X.index)
        self.fit(X, y)
        return pd.concat([X, geo], axis=1)
