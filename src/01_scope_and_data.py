"""Phase 1 - Scope the project and gather data (Q1-Q2)

Run from anywhere: python src/01_scope_and_data.py
Generated from notebooks/01_scope_and_data.ipynb; keep the two in sync.
"""

# # 01 – Scope the Project & Gather Data
#
# ## Q1. Scoping the problem
# **Goal:** predict a movie's `critic_rating` *before* it is released.
#
# - **Who would use it & how?** A studio executive / greenlight or marketing team, to decide budget, release timing and marketing spend, or to flag films likely to be poorly reviewed.
# - **When is the prediction made?** After the movie is fully planned or finished (runtime, genre, MPAA rating, directors known) but **before any critic or audience review is posted**.
# - **What information is available then?** Runtime, genres, directors, MPAA rating and (planned) release date. **Not** available: critic/audience ratings or review counts, which only exist after release.

# ## Imports & configuration

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]  # project root
import pandas as pd
import psycopg
from dotenv import load_dotenv

pd.set_option("display.max_columns", 50)

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TABLES = ["movies", "genres", "directors", "movie_directors", "ratings"]

# ## Q2. Load the five tables

def pull_table(name: str) -> pd.DataFrame:
    """Read one table from the everything2026 database (public schema)."""
    load_dotenv(ROOT / ".env")
    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ.get("DB_PORT", "5432"),
        dbname=os.environ.get("DB_NAME", "everything2026"),
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    ) as conn:
        return pd.read_sql(f"SELECT * FROM public.{name}", conn)


def load_table(name: str, refresh: bool = False) -> pd.DataFrame:
    """Use the saved raw CSV if present; otherwise pull from the DB and save it (raw files are never edited)."""
    path = RAW_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = pull_table(name)
    df.to_csv(path, index=False)
    return df


movies = load_table("movies")
genres = load_table("genres")
directors = load_table("directors")
movie_directors = load_table("movie_directors")
ratings = load_table("ratings")

dfs = {"movies": movies, "genres": genres, "directors": directors,
       "movie_directors": movie_directors, "ratings": ratings}
print(pd.Series({k: len(v) for k, v in dfs.items()}, name="n_rows").to_frame())

# ## Inspect each table

for name, df in dfs.items():
    print(f"=== {name}: {df.shape[0]:,} rows x {df.shape[1]} columns ===")
    print(df.head(3))
    print(df.dtypes.to_string())
    print("Nulls:\n" + df.isna().sum().to_string(), "\n")

# Which columns look like keys? Check uniqueness and overlap between tables.
for name, df in dfs.items():
    for col in df.columns:
        if col.endswith("id"):
            print(f"{name}.{col}: {df[col].nunique():,} unique of {len(df):,} rows")

# ### What one row represents, and row counts
#
# | Table | One row represents | Rows |
# |---|---|---|
# | movies | One movie | 16,663 |
# | genres | One genre associated with a movie | 37,210 |
# | directors | One director | 9,003 |
# | movie_directors | One movie-director association | 18,856 |
# | ratings | One snapshot of rations for a movie | 16,693 |
#
#
# ### How the tables connect
# movies → genres: One-to-many, linked by movie_id. One movie can have multiple genres.
#
# movies → directors: Many-to-many, linked through movie_directors using movie_id and director_id.
#
# movies → ratings: One-to-one, linked by movie_id. One row per movie contains its critic and audience ratings.
#
# directors → movie_directors: One-to-many, linked by director_id. One director can be associated with multiple movies.
#
# movies → movie_directors: One-to-many, linked by movie_id. One movie can have multiple director associations.
