# Predicting Movie Critic Ratings (MLDS 422 Final Project)

## Purpose
Build a model that predicts a movie's **critic rating before it is released**, so a studio can flag
likely high or low performers. The data comes from the `everything2026` Postgres database on the
NU MLDS server (tables `movies`, `genres`, `directors`, `movie_directors`, `ratings`).

The models are trained on movies released in theaters **before 2010** and tested on movies released
**in 2010 or later**. Only information known before release is used (post-release ratings and review
counts are excluded to avoid data leakage).

## Key results (test data, 2010 and later)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Baseline (training average) | 0.00 | 24.4 | 28.4 |
| Best model (linear regression, genres + runtime + kid-friendly + sequel flag) | 0.16 | 21.9 | 26.0 |
| Best model + director's earlier track record (extra credit) | 0.21 | 21.1 | 25.2 |

Genre is the strongest predictor; sequels score lower. See `notebooks/04_modeling.ipynb` (Q22) for the
executive summary and `notebooks/05_director_feature.ipynb` for the director feature, including why the
"leaky" version (R² 0.74) can't be trusted.

## What is in this repo
```
data/raw/          Tables pulled from the database (never edited)
data/processed/    Cleaned data, features and model results saved along the way
notebooks/         Jupyter notebooks with all analysis (run in order, outputs included)
src/               Reusable code (features.py) and a .py script version of each notebook
requirements.txt   Python packages (tested with Python 3.13)
.env.example       Template for the database credentials
.gitignore         Excludes .env, .DS_Store, .ipynb_checkpoints, .venv, etc.
```

| Notebook | Covers |
|---|---|
| `01_scope_and_data.ipynb` | Q1-2: scoping, pulling the five tables, saving them to `data/raw/` |
| `02_cleaning_and_eda.ipynb` | Q3-9: erroneous dates, cleaning each table, joining to one row per movie, EDA |
| `03_feature_engineering.ipynb` | Q10-13: train/test split, data leakage, base and new features |
| `04_modeling.ipynb` | Q14-22: baseline and 6 linear regression models, comparison, executive summary |
| `05_director_feature.ipynb` | Extra credit 1: point-in-time vs leaky director track record |

`src/features.py` holds the shared functions (split, leakage columns, feature building, director features).
`src/0X_*.py` are script versions of the notebooks and can be run from anywhere, for example
`python src/04_modeling.py`.

## How to recreate the environment and run the code
1. Clone the repo and move into it.
2. Create and activate a virtual environment, then install the requirements:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Database access is only needed to re-pull the raw data.** The tables are already saved as CSV files in
   `data/raw/`, so everything runs without database access. To re-pull them, copy `.env.example` to `.env`,
   fill in your Postgres credentials (never commit `.env`), and run notebook 01 with `refresh=True` in
   `load_table`, or delete the CSVs in `data/raw/`.
4. Open the notebooks in `notebooks/` with the `.venv` kernel and run them in order (01 to 05). Each notebook
   reads the files saved by the previous one from `data/processed/`.

## Data issues found and fixed (details in notebook 02)
- 1,530 theater dates in 2027-2069 (a two-digit-year error); fixed by subtracting 100 years
- inconsistent MPAA and genre labels, 25 duplicate movies, 16 duplicate director links,
  30 ratings with no matching movie, impossible runtimes and audience ratings above 100
