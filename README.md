# Vessel Type Classification from AIS Data

Project 3 of the *Introduction to Machine Learning* course (ELEN0062, University of Liège, 2026).

## Task

Predict the type of a ship — **Cargo, Tanker, Passenger, Fishing, Recreational or Service** — from
1 to 3 hours of AIS positions (latitude, longitude, speed, course, heading) and its declared
length and width.

- Training set: 20 559 tracks from 6 114 vessels
- Test set: 8 811 tracks from 2 623 vessels never seen in training
- Metrics: accuracy, Brier score, and the accuracy of our own accuracy estimate

## Approach

_To be completed._

## Results

| Model | Features | CV accuracy (grouped by vessel) | Brier score |
|-------|----------|---------------------------------|-------------|
|       |          |                                 |             |

## Project structure

```
├── starter_code.py    # Provided by the course: data loading and submission writing
├── explore.py         # Data exploration
└── ...
```

## Usage

```bash
conda create -n iml_project3 python=3.8
conda activate iml_project3
pip install pandas scikit-learn matplotlib
python starter_code.py   # downloads the data into data/ and writes a baseline submission
```

## Acknowledgements

Data derived from public AIS data of the Danish Maritime Authority, provided by the course
team. Starter code provided by the course.
