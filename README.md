# Vessel Type Classification from AIS Data

Project 3 of the *Introduction to Machine Learning* course (ELEN0062, University of Liège, 2026).

## Task

Predict the type of a ship (**Cargo, Tanker, Passenger, Fishing, Recreational or Service**) from
1 to 3 hours of AIS positions (latitude, longitude, speed, course, heading) and its declared
length and width.

- Training set: 20 559 tracks from 6 114 vessels (classes roughly balanced, 15–17 % each)
- Test set: 8 811 tracks from 2 623 vessels never seen in training
- Metrics: accuracy, Brier score, and the accuracy of our own accuracy estimate

## Leaderboard

| Private accuracy | Private Brier score | Corrected private accuracy | Estimated accuracy | Public accuracy | Public Brier score |
|------------------|---------------------|----------------------------|--------------------|-----------------|--------------------|
| 0.8377 | 0.2501 | 0.8358 | 0.8395 | 0.8481 | 0.2286 |

Ranked **5th** on the final leaderboard (3rd on the public one). The corrected private accuracy is the private
accuracy minus the gap between our estimated accuracy and the private accuracy (0.8377 − 0.0019).

## Approach

```
AIS points ──► 1. track features ──► 2. geographic class shares ──► 3. gradient boosting ──► 4. same-vessel smoothing
               30 columns            + 19 columns                   5 bagged HGB models       tracks of one vessel vote
```

### 1. Track features ([features.py](features.py))
Each track (a variable number of points) is summarised into one row of 30 features: speed profile
(mean, cruise speed, quantiles, share of time stopped / slow / fast), turning behaviour,
straightness, extent of the area covered, missing AIS fields, and the ship's length, width and
length/width ratio.

### 2. Geographic class shares ([geo_encoder.py](geo_encoder.py))
The map is cut into grid cells. For each cell, we compute the share of each class among the training
tracks crossing it, and each track gets the mean share of the cells it crosses. This is spatial
target encoding: "which kind of ship usually goes where this track goes?".

- 7 grids: cells of 0.05°, 0.2° and 0.5° on all points; 0.05° and 0.2° on slow points only
  (< 3 kn: ports, anchorages, fishing grounds); 0.1° and 0.5° split by course into 4 directions,
  so that the two directions of a shipping lane differ.
- **No label leakage**: training tracks are encoded out-of-fold (5 folds grouped by vessel), so a
  track never sees its own label.
- **Smoothing**: a cell crossed by few tracks is pulled towards the global class share.

The maps below show what the encoders see. Red cells have more ships of the class than average,
blue cells fewer:

| Cargo: shipping lanes | Passenger: ferry routes | Fishing: fishing grounds |
|---|---|---|
| ![Cargo](images/map_g05_Cargo.png) | ![Passenger](images/map_g05_Passenger.png) | ![Fishing](images/map_g05_Fishing.png) |

### 3. Gradient boosting ([vessel_classifier.py](vessel_classifier.py))
A `HistGradientBoostingClassifier` with early stopping (learning rate 0.065, 47 leaves,
41 samples per leaf, L2 = 0.36), bagged 5 times on 80 % of the rows to reduce variance.

### 4. Same-vessel smoothing ([vessel_link.py](vessel_link.py))
A vessel has a single type, but test vessels are anonymous. A second model learns, from training
pairs, whether two tracks of the same ship size belong to the same vessel (one ends where the other
starts, similar speeds, matching speed and course at the junction…). Each test track then adds to its
own probabilities those of its probable twins, weighted by the link probability.

### Validation
Every split is **grouped by vessel**: all tracks of a vessel are on the same side, as in the test set.
The estimated accuracy written in the submission comes from an 80/20 vessel split. The final model is
then refit on 100 % of the training set.

## Results

### Ablation study
Each improvement was added in the order below and measured on the same validation vessels.
Each stage was trained 5 times, each time on a different random 80 % of the training vessels,
which gives both a mean and a bias/variance decomposition of the Brier score
(Brier = bias² + variance).

| Stage | Accuracy | Brier | bias² | variance | Training time |
|-------|----------|-------|-------|----------|---------------|
| Baseline HGB (39 track features) | 0.8025 | 0.3018 | 0.2773 | 0.0245 | 10.6 s |
| + geographic encoders (81 features) | 0.8092 | 0.2933 | 0.2662 | 0.0271 | 19.0 s |
| + same-vessel smoothing | 0.8256 | 0.2527 | 0.2353 | 0.0175 | 27.7 s |
| + bagging (5 models) | 0.8258 | 0.2484 | 0.2363 | 0.0121 | 78.2 s |
| + feature removal (49 features) | **0.8325** | **0.2438** | 0.2318 | 0.0120 | 59.8 s |

![Ablation](images/ablation.png)

- **Same-vessel smoothing** gives the largest gain (+1.6 points of accuracy).
- **Bagging** works as expected: it cuts the variance by a third. But variance is only ~5 % of the
  Brier score, so the gain is small (Brier −0.004, accuracy unchanged) for ~3× the training time.
  The model is limited by bias, i.e. by the information available in a 3-hour track, rather than by variance.
- The bias² term also contains the irreducible noise (two ships of the same size behaving the same
  way for 3 hours), so it is an upper bound of the true bias.

![Training time](images/training_time.png)

### Feature selection
The 32 features whose permutation importance on validation was ≤ 0 were removed. These are 9 track
features (e.g. longitudes, track duration, number of points) and 23 geographic class shares. Ship
size dominates; speed profile, AIS signal quality and the fine geographic grids come next.

![Feature importance](images/feature_importance_kept.png)

<details>
<summary>Removed features</summary>

![Removed features](images/feature_importance_removed.png)
</details>

The removal was checked on two other validation splits (not used to choose the features): the smoothed
accuracy improved on both (+0.14 and +0.38 points).

### Hyperparameter check
A 5-fold cross-validation grouped by vessel compared the current hyperparameters with 24 random ones
(learning rate 0.02–0.2, 15–127 leaves, 10–120 samples per leaf, L2 0–2), on the final 49 features
without bagging or smoothing:

- The current hyperparameters rank first in accuracy (0.8282 ± 0.0097) and are among the fastest.
- All 25 candidates fall within 0.55 points of accuracy, less than the fold-to-fold standard deviation.
- Slower configurations (learning rate ≈ 0.02, ~25 leaves) improve the Brier score by ~0.004,
  about the same as bagging.

### Other models
KNN and MLP were compared with gradient boosting on the 30 current track features, without geographic
encoding, bagging or smoothing. The protocol is the same as in the ablation study: same validation
vessels, 5 runs on a random 80 % of the training vessels.
Missing values are replaced by the median and features are standardised for KNN and MLP.

| Model | Hyperparameters tested (5-fold CV grouped by vessel) | Accuracy | Brier | bias² | variance | Training time |
|-------|------------------------------------------------------|----------|-------|-------|----------|---------------|
| KNN | k ∈ {7, 15, 20, 25} → **k = 7** | 0.6737 | 0.4520 | 0.4357 | 0.0163 | 0.09 s* |
| MLP | layers ∈ {(50, 20), (100), (100, 50), (100, 50, 20), (200, 100, 50), (200, 100, 50, 20)} → **(100, 50, 20)** | 0.7206 | 0.3929 | 0.3593 | 0.0337 | 8.1 s |
| HGB | current hyperparameters | **0.7920** | **0.3109** | **0.2879** | 0.0229 | 9.4 s |

\* KNN only stores the data when trained; its cost is at prediction time, which is not measured here.

- **Gradient boosting wins clearly**: +7 points of accuracy over the MLP, +12 over KNN.
- **KNN** has the highest bias. Its distance weights all features equally, while ship size matters
  far more than the rest. Its probabilities, multiples of 1/7, are also coarse, which hurts the Brier score.
- **MLP** has the highest variance (1.5× gradient boosting), but even with no variance at all its
  bias alone would stay above the total Brier score of gradient boosting.
- k = 7 is the lower edge of the grid, and the MLP was tested with the default L2 penalty only
  (`alpha` = 0.0001). Both could be explored further.

## Project structure

```
├── vessel_classifier.py     # Final model: training, validation and submission
├── features.py              # Data loading and per-track features
├── geo_encoder.py           # Geographic class-share encoders
├── vessel_link.py           # Same-vessel linking and smoothing
├── tune_hyperparameters.py  # 5-fold grouped CV of the gradient boosting hyperparameters
├── knn.py, mlp.py           # Other models compared with gradient boosting
├── explore.py               # Data exploration
└── images/                  # Figures of this README
```

## Usage

```bash
conda create -n iml_project3 python=3.8
conda activate iml_project3
pip install pandas scikit-learn matplotlib
# extract the course's data.zip into data/
python vessel_classifier.py   # prints the validation accuracy and writes submission.csv
```

## Acknowledgements

Data derived from public AIS data of the Danish Maritime Authority, provided by the course
team.
