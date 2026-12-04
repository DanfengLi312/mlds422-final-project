"""Reusable helpers for the train/test split and feature engineering.

Used by notebook 03 (Q10-13, training data) and notebook 04 (Q14, applying the
same transformations to the test data).
"""
import re

import pandas as pd

SPLIT_YEAR = 2010          # train: released in theaters before 2010; test: 2010 and later
TARGET = "critic_rating"

# Columns that only exist AFTER a movie is released (or that describe the target itself).
# They cannot be used to build features for a "before release" prediction.
LEAKY_COLUMNS = [
    "critic_count",      # number of critic reviews: only known once reviews are posted
    "audience_rating",   # audience score: posted after release
    "audience_count",    # number of audience reviews: posted after release
    "snapshot_date",     # date the ratings were captured
    "on_streaming_date", # streaming release comes after the theatrical release
]

# Titles ending in a roman numeral, containing a digit 2-9 as a word, or "Part N": likely sequels
SEQUEL_PATTERN = r"(?:\s(?:II|III|IV|V|VI|VII|VIII|IX)\b|\b[2-9]\b|\bPart\s+(?:\d|[IVX]+|Two|Three)\b)"


def split_train_test(movies: pd.DataFrame):
    """Split by theater release year. Movies without a theater date are excluded from both sets."""
    dated = movies.dropna(subset=["in_theaters_date"])
    year = dated["in_theaters_date"].dt.year
    return dated[year < SPLIT_YEAR].copy(), dated[year >= SPLIT_YEAR].copy()


def drop_leaky_columns(movies: pd.DataFrame) -> pd.DataFrame:
    """Remove post-release columns. The target (critic_rating) is kept only to be used as y."""
    return movies.drop(columns=LEAKY_COLUMNS)


def genre_column_name(genre: str) -> str:
    """'Action & Adventure' -> 'genre_action_adventure'"""
    return "genre_" + re.sub(r"[^a-z0-9]+", "_", genre.lower()).strip("_")


def build_base_features(movies: pd.DataFrame, genres: pd.DataFrame, genre_cols=None):
    """Features for Q12: ids, runtime, kid_friendly and one 0/1 dummy column per genre.

    genre_cols: pass the genre columns learned from the TRAINING data when transforming
    the test data, so both sets get exactly the same columns (unseen genres are dropped,
    missing ones are filled with 0).
    Returns (features, genre_cols).
    """
    feats = movies[["movie_id", "movie_title"]].copy()
    feats["runtime_in_minutes"] = movies["runtime_in_minutes"]
    # 1 if G or PG; 0 for every other rating (including a missing rating)
    feats["kid_friendly"] = movies["rating"].isin(["G", "PG"]).astype(int)

    dummies = pd.get_dummies(genres.set_index("movie_id")["genre"]).groupby(level=0).max().astype(int)
    dummies.columns = [genre_column_name(c) for c in dummies.columns]
    if genre_cols is None:
        genre_cols = sorted(dummies.columns)
    dummies = dummies.reindex(index=movies["movie_id"], columns=genre_cols, fill_value=0).fillna(0).astype(int)
    dummies.index = movies.index          # line rows up with `movies`
    return pd.concat([feats, dummies], axis=1), genre_cols


def add_engineered_features(features: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """Q13: three new features, all known before release."""
    out = features.copy()
    out["is_sequel_like"] = movies["movie_title"].str.contains(SEQUEL_PATTERN, regex=True).astype(int)
    out["is_mature"] = movies["rating"].isin(["R", "NC-17"]).astype(int)
    out["is_long_movie"] = (movies["runtime_in_minutes"] >= 150).astype(int)  # missing runtime -> 0
    return out
