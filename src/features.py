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


# ---------------------------------------------------------------------------
# Extra credit #1: director track record
# ---------------------------------------------------------------------------
def make_train_test(movies: pd.DataFrame, genres: pd.DataFrame):
    """Run the full Q14-Q15 pipeline: split, drop leaky columns, build features, impute runtime.

    Returns X_train, X_test, y_train, y_test (all indexed by movie_id, numeric, no missing values).
    """
    train, test = split_train_test(movies)
    train, test = drop_leaky_columns(train), drop_leaky_columns(test)
    X_train, genre_cols = build_base_features(train, genres)
    X_test, _ = build_base_features(test, genres, genre_cols=genre_cols)
    X_train, X_test = add_engineered_features(X_train, train), add_engineered_features(X_test, test)
    X_train = X_train.set_index("movie_id").drop(columns="movie_title")
    X_test = X_test.set_index("movie_id").drop(columns="movie_title")
    median = X_train["runtime_in_minutes"].median()          # training median, reused for the test data
    X_train["runtime_in_minutes"] = X_train["runtime_in_minutes"].fillna(median)
    X_test["runtime_in_minutes"] = X_test["runtime_in_minutes"].fillna(median)
    return X_train, X_test, train.set_index("movie_id")[TARGET], test.set_index("movie_id")[TARGET]


def backward_eliminate(X, y, cols, alpha=0.05):
    """Drop the feature with the largest p-value (fit on the given data) until all are <= alpha."""
    import statsmodels.api as sm
    cols = list(cols)
    while True:
        pvals = sm.OLS(y, sm.add_constant(X[cols])).fit().pvalues.drop("const")
        worst = pvals.idxmax()
        if pvals[worst] <= alpha:
            return cols
        cols.remove(worst)


def director_prior_average(movies: pd.DataFrame, movie_directors: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time director feature (correct version).

    For each movie: the average critic_rating of all movies made by its director(s) that were
    released in theaters STRICTLY BEFORE this movie. Several directors are pooled (a prior movie
    shared by two directors counts once). Movies with no earlier movie get NaN.
    Returns a frame indexed by movie_id with director_prior_avg and director_prior_count.
    """
    current = movie_directors.merge(movies[["movie_id", "in_theaters_date"]], on="movie_id")
    earlier = (movie_directors.merge(movies.dropna(subset=["in_theaters_date"])
                                     [["movie_id", "in_theaters_date", TARGET]], on="movie_id")
               .rename(columns={"movie_id": "prior_id", "in_theaters_date": "prior_date", TARGET: "prior_rating"}))
    pairs = current.merge(earlier, on="director_id")
    pairs = pairs[pairs["prior_date"] < pairs["in_theaters_date"]]      # strictly earlier (missing dates never qualify)
    pairs = pairs.drop_duplicates(["movie_id", "prior_id"])
    out = pairs.groupby("movie_id").agg(director_prior_avg=("prior_rating", "mean"),
                                        director_prior_count=("prior_id", "size"))
    return out.reindex(movies["movie_id"])


def director_leaky_average(movies: pd.DataFrame, movie_directors: pd.DataFrame) -> pd.Series:
    """The classmate's LEAKY version: each director's average over ALL their movies,
    including the movie itself and every later movie."""
    others = (movie_directors.merge(movies[["movie_id", TARGET]], on="movie_id")
              .rename(columns={"movie_id": "other_id", TARGET: "other_rating"}))
    pairs = movie_directors.merge(others, on="director_id").drop_duplicates(["movie_id", "other_id"])
    return pairs.groupby("movie_id")["other_rating"].mean().rename("director_leaky_avg").reindex(movies["movie_id"])
