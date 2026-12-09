"""Phase 4 - Baseline and linear regression models (Q14-Q22)

Run from anywhere: python src/04_modeling.py
Generated from notebooks/04_modeling.ipynb; keep the two in sync.
"""

# # 04 – Modeling (Q14–Q21)

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # project root
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path("../src").resolve()))   # make src/features.py importable
import features as ft

PROCESSED_DIR = ROOT / "data" / "processed"

# ## Q14. Apply the same transformations to the test data
# Steps, identical to the training data (Q10–Q13):
# 1. Split by theater year (train before 2010, test 2010 and later).
# 2. Drop the leaky post-release columns.
# 3. Build `runtime_in_minutes`, `kid_friendly` and the genre dummies, using the **genre columns learned from the training data**.
# 4. Add the three engineered features.

movies = pd.read_csv(PROCESSED_DIR / "movies_clean.csv", parse_dates=["in_theaters_date"])
genres = pd.read_csv(PROCESSED_DIR / "genres_clean.csv")

train, test = ft.split_train_test(movies)
train, test = ft.drop_leaky_columns(train), ft.drop_leaky_columns(test)

X_train, genre_cols = ft.build_base_features(train, genres)                  # genre columns learned here
X_test, _ = ft.build_base_features(test, genres, genre_cols=genre_cols)      # reused as is for the test data
X_train = ft.add_engineered_features(X_train, train)
X_test = ft.add_engineered_features(X_test, test)

y_train = train.set_index("movie_id")[ft.TARGET]
y_test = test.set_index("movie_id")[ft.TARGET]

# Keep movie_id as the row label (and drop the title) so every column left is a feature
X_train = X_train.set_index("movie_id").drop(columns="movie_title")
X_test = X_test.set_index("movie_id").drop(columns="movie_title")

assert list(X_train.columns) == list(X_test.columns)
print("X_train:", X_train.shape, "| X_test:", X_test.shape)
print("y_train mean:", y_train.mean().round(1), "| y_test mean:", y_test.mean().round(1))

# ## Q15. Only numeric, non-null columns

print("Non-numeric columns:", list(X_train.select_dtypes(exclude="number").columns))
print("Missing values in X_train:", X_train.isna().sum()[lambda s: s > 0].to_dict())
print("Missing values in X_test: ", X_test.isna().sum()[lambda s: s > 0].to_dict())
print("Missing values in y:", y_train.isna().sum(), y_test.isna().sum())

# Fill missing runtimes with the TRAINING median (computed on training data only, then reused for the test data)
runtime_median = X_train["runtime_in_minutes"].median()
X_train["runtime_in_minutes"] = X_train["runtime_in_minutes"].fillna(runtime_median)
X_test["runtime_in_minutes"] = X_test["runtime_in_minutes"].fillna(runtime_median)

assert X_train.notna().all().all() and X_test.notna().all().all()
assert all(pd.api.types.is_numeric_dtype(t) for t in X_train.dtypes)
print(f"Filled missing runtimes with the training median ({runtime_median:.0f} minutes).")

# **How I handled data issues**
# - **Identifiers and text:** `movie_id` becomes the row label and `movie_title` is dropped, since they are not predictive features. Only numeric columns remain.
# - **Missing runtime:** a handful of movies have no runtime. Because runtime is the only numeric predictor of the first models, I fill it with the **median of the training data** (robust to the very long movies). Using the training median for the test set too avoids leaking test information. The share of missing values is tiny, so this changes little; dropping those rows would also have been reasonable.
# - **Missing MPAA rating:** already handled when the features were built (`kid_friendly` and `is_mature` are 0 when the rating is missing).
# - **Missing genres:** movies with no genre simply have 0 in every genre dummy column.
# - **Target:** `critic_rating` has no missing values.

# ## Q16. Baseline and Models 1–3
# - **Model 0 (baseline):** predict the training-data average `critic_rating` for every movie.
# - **Model 1:** `runtime_in_minutes`
# - **Model 2:** `runtime_in_minutes` + `kid_friendly`
# - **Model 3:** `runtime_in_minutes` + `kid_friendly` + genre dummies

genre_features = [c for c in X_train.columns if c.startswith("genre_")]
feature_sets = {
    "Model 1": ["runtime_in_minutes"],
    "Model 2": ["runtime_in_minutes", "kid_friendly"],
    "Model 3": ["runtime_in_minutes", "kid_friendly"] + genre_features,
}

fitted, predictions = {}, {}

# Model 0: the training mean for every movie
baseline_value = y_train.mean()
predictions["Model 0 (baseline)"] = pd.Series(baseline_value, index=y_test.index)

for name, cols in feature_sets.items():
    model = LinearRegression().fit(X_train[cols], y_train)
    fitted[name] = (model, cols)
    predictions[name] = pd.Series(model.predict(X_test[cols]), index=y_test.index)

print(f"Baseline prediction for every movie: {baseline_value:.1f}")
print("Fitted:", list(fitted))

# ## Q17. Scoring function

def score_model(y_true, y_pred):
    """Return R-squared, mean absolute error and root mean squared error."""
    return {"R2": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))}

# ## Q17 (continued). Score the four models on the test data

results = pd.DataFrame({name: score_model(y_test, pred) for name, pred in predictions.items()}).T
print(results.round(3))

# ## Q18. Which model is best so far? Which features matter?
# We use `statsmodels` on the **training data** to get p-values for Model 3 (more features = more to check).

cols = feature_sets["Model 3"]
ols3 = sm.OLS(y_train, sm.add_constant(X_train[cols])).fit()
coef3 = pd.DataFrame({"coef": ols3.params, "p_value": ols3.pvalues}).round(4)
print(coef3.sort_values("p_value"))
print(f"Training R-squared: {ols3.rsquared:.3f}")

# **Takeaways so far (draft; verify against the tables above and edit in your own words):**
# - **Best model so far:** Model 3 (runtime + `kid_friendly` + genres). It is the only one that beats the baseline on the test data: R² of about 0.16 against about 0, and RMSE of about 26.1 against 28.4 rating points (MAE about 22.0 against 24.4).
# - **Models 1 and 2 do not beat the baseline.** Runtime and `kid_friendly` alone have R² at or just below zero on the test data. They are statistically significant in the training fit, but their effect is too small to improve predictions.
# - **Features that matter:** genre does most of the work. Classics, Documentary, Animation and Art House & International are associated with much higher critic ratings; Action & Adventure, Comedy, Horror and Faith & Spirituality with lower ones. Runtime (longer is higher) and `kid_friendly` are also significant. Several rare genres (Anime & Manga, Cult Movies, Gay & Lesbian, Sports & Fitness) have large p-values, so their coefficients are not reliable.
# - **Caution:** p-values describe the training data (movies before 2010); only the test scores show how the model generalizes to 2010 and later.

# ## Q19. Three more models with the engineered features
# The choices below are justified using the **training data only** (p-values and group averages from Q13), never the test scores.
#
# - **Model 4 = Model 3 + `is_sequel_like`.** Sequels average about 19 points lower than other movies in the training data, and the feature is highly significant when added to Model 3 (p < 0.001). It brings new information (the title), unlike the other two engineered features.
# - **Model 5 = Model 4 + `is_mature` + `is_long_movie`.** I add the other two engineered features to test whether they help. Both are expected to be weak: `is_mature` overlaps with `kid_friendly` and the genres, and `is_long_movie` is largely captured by `runtime_in_minutes` (they are correlated at about 0.6).
# - **Model 6 = Model 5 with the non-significant features removed (backward elimination).** Repeatedly drop the feature with the highest training p-value until all remaining features have p ≤ 0.05. A simpler model has less noise and fewer unstable coefficients (rare genres, overlapping features), and often generalizes as well or better.

engineered = ["is_sequel_like", "is_mature", "is_long_movie"]
model3_cols = feature_sets["Model 3"]

def backward_eliminate(X, y, cols, alpha=0.05):
    """Drop the feature with the largest p-value (training data) until all are <= alpha."""
    cols, dropped = list(cols), []
    while True:
        fit = sm.OLS(y, sm.add_constant(X[cols])).fit()
        pvals = fit.pvalues.drop("const")
        worst = pvals.idxmax()
        if pvals[worst] <= alpha:
            return cols, dropped
        cols.remove(worst)
        dropped.append(worst)

feature_sets["Model 4"] = model3_cols + ["is_sequel_like"]
feature_sets["Model 5"] = model3_cols + engineered
feature_sets["Model 6"], dropped = backward_eliminate(X_train, y_train, feature_sets["Model 5"])

print("Model 6 removed:", dropped)
print("Model 6 keeps", len(feature_sets["Model 6"]), "of", len(feature_sets["Model 5"]), "features")

for name in ["Model 4", "Model 5", "Model 6"]:
    cols = feature_sets[name]
    model = LinearRegression().fit(X_train[cols], y_train)
    fitted[name] = (model, cols)
    predictions[name] = pd.Series(model.predict(X_test[cols]), index=y_test.index)

results = pd.DataFrame({name: score_model(y_test, pred) for name, pred in predictions.items()}).T
results["n_features"] = [0] + [len(feature_sets[m]) for m in results.index[1:]]
print(results.round(3))

# **Why each decision (draft; edit):** see the bullets above. Check the table: if a model's metrics do not improve on the previous one, that is expected for Model 5 (its extra features are not significant) and the point of Model 6 is to get similar accuracy with fewer, more reliable features.

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
results["RMSE"].plot(kind="barh", ax=axes[0], color="tab:blue", title="Test RMSE (lower is better)")
axes[0].axvline(results.loc["Model 0 (baseline)", "RMSE"], color="red", linestyle="--")
results["R2"].plot(kind="barh", ax=axes[1], color="tab:green", title="Test R-squared (higher is better)")
axes[0].invert_yaxis(); axes[1].invert_yaxis()
plt.tight_layout()
plt.show()

# ## Q20. Best of the seven models

best = results.drop("Model 0 (baseline)")["RMSE"].idxmin()
base = results.loc["Model 0 (baseline)"]
print("Best model by test RMSE:", best)
print(f"  R2   {results.loc[best, 'R2']:.3f}  (baseline {base['R2']:.3f})")
print(f"  MAE  {results.loc[best, 'MAE']:.2f}  (baseline {base['MAE']:.2f})  -> {1 - results.loc[best, 'MAE'] / base['MAE']:.1%} lower")
print(f"  RMSE {results.loc[best, 'RMSE']:.2f}  (baseline {base['RMSE']:.2f})  -> {1 - results.loc[best, 'RMSE'] / base['RMSE']:.1%} lower")

best_fit = sm.OLS(y_train, sm.add_constant(X_train[feature_sets[best]])).fit()
best_table = pd.DataFrame({"coef": best_fit.params, "p_value": best_fit.pvalues}).drop("const")
print(best_table.sort_values("coef").round(3))

# **Answer (draft; confirm against the output):** the best model (Models 4–6 are nearly tied, differing by only about 0.03 RMSE points; Model 6 is marginally best and uses the fewest features of the three) explains about 16% of the variation in critic ratings on the 2010+ test movies and cuts the error by roughly 8% against the baseline (RMSE about 26.1 versus 28.4; MAE about 22 versus 24.4). That is a real but modest improvement: a typical prediction is still off by about 22 rating points. The features doing the work are the **genres** (Classics, Documentary, Animation and Art House & International up; Action & Adventure, Comedy, Horror down), **`is_sequel_like`** (about 9 points lower), **runtime** (longer is higher) and **`kid_friendly`**. `is_mature` and `is_long_movie` add nothing once the other features are in the model.

# ## Q21. Three other things to improve the model
# 1. **Add the point-in-time director track record** (Extra Credit 1): the average critic rating of the director's earlier movies. Directors are known before release and are likely a strong predictor.
# 2. **Use the movie description text** (`movie_info`): TF-IDF word features or text embeddings can capture tone and subject beyond the broad genre labels.
# 3. **Try non-linear models and tune them** (for example gradient boosting or random forests with cross-validation). The relationships are probably non-linear and involve interactions (e.g., genre × runtime, documentary × year), and a more flexible model plus regularization would handle the many overlapping genre columns better than plain linear regression.

# Save the results table for the write-up
print(results.round(3).to_csv(PROCESSED_DIR / "model_results.csv"))

# ---
# ## Q22. Summary for a movie studio executive
# *(Draft: edit in your own words.)*
#
# **What predicts critic ratings?** Mostly **genre**. Before release, movies in Classics, Documentary, Animation and Art House & International tend to earn much higher critic scores (roughly 12 to 22 points above average), while Action & Adventure, Comedy and Horror tend to score lower (4 to 5 points). **Sequels** score about 9 points lower than other movies, and longer movies and family-friendly (G/PG) movies score slightly higher. MPAA "mature" ratings and very long runtimes add nothing once these are accounted for.
#
# **How well does the model perform?** Trained on movies released before 2010 and tested on movies from 2010 on, the best model (Model 6, a linear regression with 18 pre-release features) explains about **16%** of the variation in critic ratings. It cuts the average error from 24.4 to **21.9** rating points (about 10% better) and the root-mean-squared error from 28.4 to **26.0** (about 8% better) compared with simply guessing the average rating (60) for every movie. Runtime and kid-friendliness alone do no better than that guess.
#
# **Limitations.** The improvement is real but modest: a typical prediction is still about 22 points off, so this should be used to flag likely high or low performers, not to forecast an exact score. The model uses only basic public information (genre, runtime, rating, title) and ignores who made the movie, the cast, budget, marketing and the story. It is a straight-line model trained on older movies and tested on newer ones, so changes over time can hurt it. About 5% of movies with no theater date were left out, and the sequel flag is a rough title-based guess.
#
# **Next steps.** (1) Add each director's track record, using only their earlier movies. (2) Use the movie description text. (3) Try non-linear models such as gradient boosting with cross-validation. These should capture the director and story effects that genre alone cannot.
