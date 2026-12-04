# Predicting Movie Critic Ratings (MLDS 422 Final Project)

## Purpose
Build a model that predicts a movie's `critic_rating` **before** it is released,
using data from the `everything2026` Postgres database (NU MLDS server).

## Repo contents
```
data/raw/        Tables pulled from the database (never edited)
data/processed/  Cleaned data saved along the way
notebooks/       Jupyter notebooks with all analysis code
src/             (optional) reusable Python code
requirements.txt Python dependencies
.env.example     Template for database credentials
```

## Setup
1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your Postgres credentials
   (only needed to re-pull data; the raw CSVs in `data/raw/` let the code run without database access).
3. Run the notebooks in `notebooks/` in order.

## Peer Review (extra credit)
_To be added._
