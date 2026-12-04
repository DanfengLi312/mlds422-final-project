"""Phase 3 - Train/test split, leakage and feature engineering (Q10-Q13)

Run from anywhere: python src/03_feature_engineering.py
Generated from notebooks/03_feature_engineering.ipynb; keep the two in sync.
"""

# # 03 – Feature Engineering (Q10–Q13)
# MLDS 422 Final Project. Reusable code lives in `src/features.py` so the exact same transformations can be applied to the test data in the next notebook.
#
# ## Q10. Train / test split
# - **Train:** movies released in theaters **before 2010**
# - **Test:** movies released in theaters **in 2010 or later**
#
# Splitting by time (not randomly) mimics the real task: train on the past, predict future movies.

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root
import pandas as pd

sys.path.insert(0, str(Path("../src").resolve()))   # make src/features.py importable
import features as ft

PROCESSED_DIR = ROOT / "data" / "processed"

movies = pd.read_csv(PROCESSED_DIR / "movies_clean.csv", parse_dates=["in_theaters_date"])
genres = pd.read_csv(PROCESSED_DIR / "genres_clean.csv")
print("Full cleaned data:", movies.shape)

train, test = ft.split_train_test(movies)
n_undated = movies["in_theaters_date"].isna().sum()

print(f"Train (before {ft.SPLIT_YEAR}): {len(train):,} movies, years {train.in_theaters_date.dt.year.min()}-{train.in_theaters_date.dt.year.max()}")
print(f"Test  ({ft.SPLIT_YEAR} and later): {len(test):,} movies, years {test.in_theaters_date.dt.year.min()}-{test.in_theaters_date.dt.year.max()}")
print(f"No theater date (excluded from both): {n_undated:,}")
assert len(train) + len(test) + n_undated == len(movies)

# **Movies with no theater date.** There are 815 of them. I cannot tell whether they belong before or after 2010, so putting them in either set could place a future movie in the training data (leaking information from the future) or contaminate the test set. I **exclude them from both sets**. This is a small share of the data (about 5%), and the model is meant for movies with a planned theater release anyway.

# ## Q11. Data leakage
# **Goal:** predict `critic_rating` *before* the first critic or audience rating is posted.
#
# **Columns we must NOT use to create features** (they only exist after release, or are the target itself):
#
# | Column | Why it leaks |
# |---|---|
# | `critic_rating` | This is the target. It is kept only as `y`. |
# | `critic_count` | The number of critic reviews is only known after critics have reviewed the movie. |
# | `audience_rating`, `audience_count` | Audience scores and review counts are posted after release. |
# | `snapshot_date` | Describes when the ratings were captured; part of the ratings table. |
# | `on_streaming_date` | The streaming release happens after the theatrical release, so it is unknown at prediction time. |
#
# Columns known before release can be used: `runtime_in_minutes`, `rating` (MPAA), genres, directors, the planned theater date and the title/description.

train = ft.drop_leaky_columns(train)
test = ft.drop_leaky_columns(test)

print("Columns now in train/test (critic_rating stays only as the target):")
print(list(train.columns))

# ### The classmate's director feature
# A feature that gives every movie its director's **average critic rating across all of that director's movies** leaks the answer:
#
# 1. The average **includes the movie we are trying to predict**, so the feature contains part of the target.
# 2. It also uses ratings of **later movies**, which will not exist yet when we make a real prediction.
#
# The model would look more accurate than it really is, and that would disappear in production.
#
# **Correct way:** a *point-in-time* feature. For each movie, average the critic ratings of that director's movies released **strictly before** that movie. Directors with no earlier movie get a missing value (to be imputed with a training-set value and flagged), and for movies with several directors the earlier ratings of all directors can be pooled or averaged. The demo below shows the difference for one director.

movie_directors = pd.read_csv(PROCESSED_DIR / "movie_directors_clean.csv")
directors = pd.read_csv(PROCESSED_DIR / "directors_clean.csv")

credits = movie_directors.merge(train[["movie_id", "movie_title", "in_theaters_date", "critic_rating"]], on="movie_id")
n_movies = credits.groupby("director_id").size()
example_id = n_movies[n_movies == 6].index[0]          # a director with 6 training movies

example = credits[credits["director_id"] == example_id].sort_values("in_theaters_date").copy()
example["leaky_avg (all movies)"] = example["critic_rating"].mean().round(1)
example["correct_avg (earlier movies only)"] = example["critic_rating"].shift().expanding().mean().round(1)
print("Director:", directors.loc[directors.director_id == example_id, "director_name"].iloc[0])
print(example[["movie_title", "in_theaters_date", "critic_rating", "leaky_avg (all movies)", "correct_avg (earlier movies only)"]].reset_index(drop=True))

# ## Q12. Base features (training data only)
# Features: `runtime_in_minutes`, `kid_friendly` (1 if rated G or PG, else 0; movies with no MPAA rating count as 0) and one 0/1 dummy column per genre from the genres table. A movie can have several genres, so several dummy columns can be 1. The genre columns are **learned from the training data only**.

X_train_base, genre_cols = ft.build_base_features(train, genres)
print("Genre columns learned from training data:", len(genre_cols))
print("Shape:", X_train_base.shape)
print(X_train_base.head())

# ## Q13. Three new features
# All three use only information available before release:
#
# 1. **`is_sequel_like`**: 1 if the title looks like a sequel or franchise entry (ends in a roman numeral, contains a digit 2–9, or "Part N"). Sequels tend to be reviewed less favorably than originals. The text pattern is rough (it will miss some sequels and flag a few non-sequels).
# 2. **`is_mature`**: 1 if the MPAA rating is R or NC-17. `kid_friendly` only separates G/PG, so this adds information about the other end of the scale; mature-rated movies scored lower in the EDA.
# 3. **`is_long_movie`**: 1 if the runtime is 150 minutes or more. The EDA showed ratings rising with runtime, with a jump for very long movies, which a straight line in `runtime_in_minutes` can only partly capture. A missing runtime counts as 0.

X_train = ft.add_engineered_features(X_train_base, train)
y_train = train.set_index("movie_id")[ft.TARGET]

new_features = ["is_sequel_like", "is_mature", "is_long_movie"]
check = X_train[new_features].join(train[ft.TARGET])
summary = pd.concat({f: check.groupby(f)[ft.TARGET].agg(["mean", "count"]).round(1) for f in new_features})
print("Average critic_rating (training data) by feature value:")
print(summary)
print(X_train.head())

# **Reading the table:** *(fill in after running)* compare the average `critic_rating` when each feature is 0 versus 1. Sequel-like and mature-rated movies should score lower, long movies higher, supporting the choices above. These are only simple group averages; the models in the next notebook test whether the features really help.

# Save the training features for the modeling notebook
X_train.to_csv(PROCESSED_DIR / "X_train_features.csv", index=False)
y_train.to_csv(PROCESSED_DIR / "y_train.csv")
print("Saved:", X_train.shape, y_train.shape)
