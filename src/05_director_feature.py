"""Extra credit 1 - Director track record (point-in-time vs leaky)

Run from anywhere: python src/05_director_feature.py
Generated from notebooks/05_director_feature.ipynb; keep the two in sync.
"""

# # 05 – Extra Credit #1: Director Track Record
# MLDS 422 Final Project. Implements the director feature from Q11 correctly (point-in-time), adds it to the best model, and compares it with the leaky version.
#
# **Correct feature (`director_prior_avg`):** for each movie, the average `critic_rating` of the movies its director(s) released in theaters **strictly before** that movie.
# - *Several directors:* the earlier movies of all of the movie's directors are pooled; a prior movie shared by two of them counts once.
# - *No earlier movies:* the feature is missing. I fill it with the **training-data average critic rating** and add a 0/1 flag, `director_has_history`, so the model can tell a real average from a filled-in one.
# - *Test movies:* their earlier movies can include earlier test-period movies. That is legitimate, because those ratings already exist when a later movie is predicted.
#
# **Leaky feature (`director_leaky_avg`):** the classmate's version, each director's average over **all** their movies (including the movie itself and later ones).

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path("../src").resolve()))   # make src/features.py importable
import features as ft

PROCESSED_DIR = ROOT / "data" / "processed"
movies = pd.read_csv(PROCESSED_DIR / "movies_clean.csv", parse_dates=["in_theaters_date"])
genres = pd.read_csv(PROCESSED_DIR / "genres_clean.csv")
movie_directors = pd.read_csv(PROCESSED_DIR / "movie_directors_clean.csv")

# Same train/test data and transformations as notebook 04 (Q14-Q15)
X_train, X_test, y_train, y_test = ft.make_train_test(movies, genres)

def score_model(y_true, y_pred):
    return {"R2": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))}

# ## Recreate the best model from notebook 04 (Model 6)
# Same procedure: start from all features and remove the ones that are not significant in the training data.

genre_features = [c for c in X_train.columns if c.startswith("genre_")]
model5_cols = ["runtime_in_minutes", "kid_friendly"] + genre_features + ["is_sequel_like", "is_mature", "is_long_movie"]
best_cols = ft.backward_eliminate(X_train, y_train, model5_cols)
print(f"Best model uses {len(best_cols)} features")

# ## Build the two director features

prior = ft.director_prior_average(movies, movie_directors)     # correct, point-in-time
leaky = ft.director_leaky_average(movies, movie_directors)     # classmate's version
fill_value = y_train.mean()                                    # training average, used for movies with no history

def with_director_features(X):
    out = X.copy()
    out["director_prior_avg"] = prior["director_prior_avg"].reindex(X.index).fillna(fill_value)
    out["director_has_history"] = prior["director_prior_count"].reindex(X.index).notna().astype(int)
    out["director_leaky_avg"] = leaky.reindex(X.index).fillna(fill_value)
    return out

X_train_dir = with_director_features(X_train)
X_test_dir = with_director_features(X_test)

print(f"Movies with at least one earlier movie by their director: "
      f"train {X_train_dir['director_has_history'].mean():.1%}, test {X_test_dir['director_has_history'].mean():.1%}")
print(f"On average those directors have {prior['director_prior_count'].mean():.1f} earlier movies")
print(X_test_dir[["director_prior_avg", "director_has_history", "director_leaky_avg"]].head())

# ## Compare the three models on the test data

variants = {
    "Best model (Model 6)": best_cols,
    "+ point-in-time director feature": best_cols + ["director_prior_avg", "director_has_history"],
    "+ leaky director feature": best_cols + ["director_leaky_avg"],
}
rows = {}
for name, cols in variants.items():
    model = LinearRegression().fit(X_train_dir[cols], y_train)
    scores = score_model(y_test, model.predict(X_test_dir[cols]))
    scores["train_R2"] = model.score(X_train_dir[cols], y_train)
    rows[name] = scores
comparison = pd.DataFrame(rows).T
print(comparison.round(3))

# Is the correct feature statistically useful? (training data)
cols = variants["+ point-in-time director feature"]
ols = sm.OLS(y_train, sm.add_constant(X_train_dir[cols])).fit()
print(pd.DataFrame({"coef": ols.params, "p_value": ols.pvalues}).loc[["director_prior_avg", "director_has_history"]].round(4))

# ### Result for the correct (point-in-time) feature
# Adding the director's earlier track record **improves** the model on the test data: R² rises from about 0.158 to about 0.214, RMSE falls from about 26.0 to about 25.2 and MAE from about 21.9 to about 21.1. The coefficient on `director_prior_avg` is about 0.43 (each extra point of a director's earlier average adds about 0.4 points to the prediction) and is highly significant. Movies whose director has no earlier movie are predicted about 2 points lower, on average, once the other features are held fixed. The gain is real but moderate, because only about half of the movies have a director with earlier movies, and the information is only as good as that history.

# ## Why the leaky version can't be trusted
# The leaky version looks dramatically better. The cell below shows why.

same = np.isclose(leaky.reindex(X_test.index), y_test)
print(f"Test movies whose leaky 'director average' equals their OWN critic rating exactly: {same.mean():.1%}")

has_hist = X_test_dir["director_has_history"] == 1
print("Correlation with the true critic rating on the test movies:")
print(f"  point-in-time feature (movies with history): {X_test_dir.loc[has_hist, 'director_prior_avg'].corr(y_test[has_hist]):.2f}")
print(f"  leaky feature (all movies):                  {X_test_dir['director_leaky_avg'].corr(y_test):.2f}")

# **In my own words (draft; edit):** the leaky feature is computed from the very ratings we are trying to predict. For a movie, the director's "average across all their movies" **includes that movie's own critic rating**. For directors with only one movie (about 38% of the test movies), the feature is exactly the answer, and for the rest it is partly the answer. The model is simply being handed the target, which is why R² jumps from about 0.16 to about 0.74 and the error drops by nearly half. It also uses ratings of movies released *after* the one being predicted, which do not exist yet when a real prediction is made.
#
# In real use, before a new movie is released, its own rating and the ratings of the director's future movies are unknown. The leaky feature would then be built from the director's past movies only, and the model's accuracy would fall back to the honest point-in-time level (R² of about 0.21), far below the 0.74 the leaky version reports. So the leaky version's results are not a measure of how well the model predicts unseen movies, and cannot be trusted. Only the point-in-time numbers are valid.

print(comparison.round(3).to_csv(PROCESSED_DIR / "director_feature_results.csv"))
