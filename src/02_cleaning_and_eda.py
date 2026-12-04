"""Phase 2 - Data cleaning and exploratory data analysis (Q3-Q9)

Run from anywhere: python src/02_cleaning_and_eda.py
Generated from notebooks/02_cleaning_and_eda.ipynb; keep the two in sync.
"""

# # 02 – Data Cleaning & Exploratory Data Analysis
#
# ## Q3. Movies released in theaters each year

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]  # project root
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

movies_raw = pd.read_csv(RAW_DIR / "movies.csv")
movies_raw["in_theaters_date"] = pd.to_datetime(movies_raw["in_theaters_date"], errors="coerce")
movies_raw["on_streaming_date"] = pd.to_datetime(movies_raw["on_streaming_date"], errors="coerce")
movies_raw["theater_year"] = movies_raw["in_theaters_date"].dt.year

print("Missing theater dates:", movies_raw["in_theaters_date"].isna().sum())
print(movies_raw["theater_year"].describe())

# Movies per year, using the raw dates (before any fixes)
counts_raw = movies_raw["theater_year"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(counts_raw.index, counts_raw.values, width=0.9)
ax.axvline(2026.5, color="red", linestyle="--", label="After today (2026)")
ax.set(title="Movies released in theaters per year (raw data)", xlabel="Year", ylabel="Number of movies")
ax.legend()
plt.show()

print("Latest years in the data:")
print(counts_raw.tail(5))

# How many dates fall in the future, and what do they look like?
today = pd.Timestamp("2026-12-04")
future = movies_raw[movies_raw["in_theaters_date"] > today]
print(f"{len(future):,} movies have a theater date after today; years {int(future.theater_year.min())}-{int(future.theater_year.max())}")

# Hypothesis: a two-digit-year bug turned e.g. 1969 into 2069.
# Test it: subtract 100 years and see whether the theater date now comes before the streaming date.
shifted = future["in_theaters_date"] - pd.DateOffset(years=100)
ok = (shifted <= future["on_streaming_date"]).mean()
orig_ok = (future["in_theaters_date"] <= future["on_streaming_date"]).mean()
print(f"Theater date <= streaming date: {orig_ok:.1%} as given vs {ok:.1%} after subtracting 100 years")

# Same check for the rest of the data as a baseline
normal = movies_raw[movies_raw["in_theaters_date"] <= today]
print(f"Baseline for normal rows: {(normal['in_theaters_date'] <= normal['on_streaming_date']).mean():.1%}")

# Apply the fix: shift any future date back by 100 years
movies_fix = movies_raw.copy()
is_future = movies_fix["in_theaters_date"] > today
movies_fix.loc[is_future, "in_theaters_date"] -= pd.DateOffset(years=100)
movies_fix["theater_year"] = movies_fix["in_theaters_date"].dt.year

counts_fix = movies_fix["theater_year"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(counts_fix.index, counts_fix.values, width=0.9, color="tab:green")
ax.set(title="Movies released in theaters per year (after fixing future dates)", xlabel="Year", ylabel="Number of movies")
plt.show()

print("Summary of yearly movie counts:")
print(counts_fix.describe().to_frame("value"))
print("Yearly movie counts:")
print(counts_fix.rename_axis("theater_year").to_frame("movie_count"))

# ### What I see and my assumptions
#
# - **Raw data:** 1,530 theater dates fall after the analysis cutoff (2026-12-04), with recorded years extending to 2069. Those dates are implausible for this released-movie dataset.
# - **Likely error and check:** a century/parsing error may have shifted 19xx dates into 20xx. For these 1,530 rows, none have the theater date before or on the streaming date as recorded; after shifting the theater dates back 100 years, all do. The comparison rate for rows not after the cutoff is 98.5%. This strongly supports the correction, though it does not prove how the source error occurred.
# - **Fix and assumption:** shift theater dates after the cutoff back by 100 years, then derive the year counts from the corrected dates. This assumes those future dates are errors rather than legitimate scheduled releases; I retain the rows and original movie records.
# - **After the fix:** Counts generally rise over time, accelerating from the 1980s onward and peaking at 745 movies in 2014. They decline through 2018, then drop sharply from 2019 onward; the very low recent counts may reflect incomplete data coverage, so I would not interpret them as a real release trend. The table above gives the exact count for each year.
# - **Missing dates:** the 815 movies with no theater date stay in the dataset but cannot be assigned to a release year, so they are excluded from this year-based chart/count and handled separately in the train/test split (Q10).

# ---
# ## Q4. Clean each table, then combine into one row per movie
# Works from `data/raw/` (never edited). Every issue found is recorded in the issue log at the end of this section.

TODAY = pd.Timestamp("2026-12-04")   # no real movie can be released in theaters after this

movies = pd.read_csv(RAW_DIR / "movies.csv", parse_dates=["in_theaters_date", "on_streaming_date"])
genres = pd.read_csv(RAW_DIR / "genres.csv")
directors = pd.read_csv(RAW_DIR / "directors.csv")
movie_directors = pd.read_csv(RAW_DIR / "movie_directors.csv")
ratings = pd.read_csv(RAW_DIR / "ratings.csv", parse_dates=["snapshot_date"])

raw_movie_ids = set(movies["movie_id"])

issues = []
def log(table, issue, n_rows, fix):
    """Record one data issue so everything is documented in one table at the end."""
    issues.append({"table": table, "issue": issue, "rows_affected": int(n_rows), "fix": fix})

# ## 1. Clean `movies`

# Titles: stray whitespace
n = (movies["movie_title"] != movies["movie_title"].str.strip()).sum()
movies["movie_title"] = movies["movie_title"].str.strip()
log("movies", "title with leading/trailing whitespace", n, "stripped whitespace")

# MPAA rating: inconsistent labels for the same rating
rating_map = {"PG13": "PG-13", "pg-13": "PG-13", "NC17": "NC-17", "Not Rated": "NR"}
n = movies["rating"].isin(rating_map).sum()
movies["rating"] = movies["rating"].replace(rating_map)
log("movies", "inconsistent MPAA labels (PG13, pg-13, NC17, Not Rated)", n, "mapped to PG-13, NC-17, NR")
log("movies", "missing MPAA rating", movies["rating"].isna().sum(), "left as NaN; handled at modeling time")
print(movies["rating"].value_counts(dropna=False))

# Theater dates: dates after today are a two-digit-year bug (e.g. 1969 stored as 2069), see notebook 02
future = movies["in_theaters_date"] > TODAY
movies.loc[future, "in_theaters_date"] = movies.loc[future, "in_theaters_date"] - pd.DateOffset(years=100)
log("movies", "theater date in the future (years 2027-2069)", future.sum(), "subtracted 100 years")
log("movies", "missing theater date", movies["in_theaters_date"].isna().sum(), "kept; handled in train/test split (Q10)")

# Runtime: impossible values
bad_runtime = (movies["runtime_in_minutes"] < 20) | (movies["runtime_in_minutes"] > 600)
print(movies.loc[bad_runtime, ["movie_title", "runtime_in_minutes"]].to_string())
movies.loc[bad_runtime, "runtime_in_minutes"] = float("nan")
log("movies", "runtime under 20 or over 600 minutes (e.g. 1 minute, 2000 minutes)", bad_runtime.sum(), "set to NaN")
print(log("movies", "missing runtime", movies["runtime_in_minutes"].isna().sum() - bad_runtime.sum(), "left as NaN; handled at modeling time"))

# ### Duplicate movies
# Some movies appear twice under different `movie_id`s with identical content. Only movies that match on title, date, runtime, description, MPAA rating **and** all their ratings are treated as duplicates, so different movies that share a title (e.g. *American Son*) are kept.

check = movies.merge(ratings[["movie_id", "critic_rating", "critic_count", "audience_rating", "audience_count"]],
                     on="movie_id", how="left").sort_values("movie_id")
dup_cols = ["movie_title", "in_theaters_date", "runtime_in_minutes", "movie_info", "rating",
            "critic_rating", "critic_count", "audience_rating", "audience_count"]
is_dup = check.duplicated(dup_cols, keep="first")
dup_ids = set(check.loc[is_dup, "movie_id"])
print(f"{len(dup_ids)} duplicate movie rows; example ids:", sorted(dup_ids)[:8])

movies = movies[~movies["movie_id"].isin(dup_ids)].reset_index(drop=True)
log("movies", "exact duplicate movies under a second movie_id", len(dup_ids), "kept the lowest movie_id")
print("movies rows after cleaning:", len(movies), "| unique movie_id:", movies["movie_id"].is_unique)

# ## 2. Clean `genres`

# Same genre spelled differently
genre_map = {"Mystery and Suspense": "Mystery & Suspense",
             "Sci-Fi & Fantasy": "Science Fiction & Fantasy",
             "kids & family": "Kids & Family"}
cleaned = genres["genre"].str.strip().replace(genre_map)
n = (cleaned != genres["genre"]).sum()
genres["genre"] = cleaned
log("genres", "inconsistent genre names (spacing, case, synonyms)", n, "stripped and mapped to one name")

n = genres.duplicated().sum()
genres = genres.drop_duplicates()
log("genres", "duplicate (movie, genre) pairs after standardizing", n, "dropped")

n = (~genres["movie_id"].isin(movies["movie_id"])).sum()
genres = genres[genres["movie_id"].isin(movies["movie_id"])].reset_index(drop=True)
log("genres", "rows belonging to removed duplicate movies", n, "dropped")
print(sorted(genres["genre"].unique()))

# ## 3. Clean `directors` and `movie_directors`

n = movie_directors.duplicated().sum()
movie_directors = movie_directors.drop_duplicates()
log("movie_directors", "duplicate (movie, director) rows", n, "dropped")

n = (~movie_directors["movie_id"].isin(movies["movie_id"])).sum()
movie_directors = movie_directors[movie_directors["movie_id"].isin(movies["movie_id"])].reset_index(drop=True)
log("movie_directors", "rows belonging to removed duplicate movies", n, "dropped")

assert directors["director_id"].is_unique
assert movie_directors["director_id"].isin(directors["director_id"]).all()
print("directors per movie:", movie_directors.groupby("movie_id").size().describe()[["min", "max"]].to_dict())

# ## 4. Clean `ratings`

# Ratings that belong to no movie
orphan = ~ratings["movie_id"].isin(raw_movie_ids)
log("ratings", "ratings whose movie_id is not in movies", orphan.sum(), "dropped")
ratings = ratings[~orphan]

n = (~ratings["movie_id"].isin(movies["movie_id"])).sum()
ratings = ratings[ratings["movie_id"].isin(movies["movie_id"])]
log("ratings", "rows belonging to removed duplicate movies", n, "dropped")

# Audience ratings are percentages, so values over 100 are invalid
bad = ratings["audience_rating"] > 100
ratings = ratings.copy()
ratings.loc[bad, "audience_rating"] = float("nan")
log("ratings", "audience_rating above 100 (all equal 200)", bad.sum(), "set to NaN")
log("ratings", "missing audience_rating", ratings["audience_rating"].isna().sum() - bad.sum(), "left as NaN; handled later")
log("ratings", "missing audience_count", ratings["audience_count"].isna().sum(), "left as NaN; handled later")

assert ratings["movie_id"].is_unique and ratings["critic_rating"].between(0, 100).all()
print("ratings rows:", len(ratings))

# ## 5. Combine into one row per movie
# `genres` and `movie_directors` have many rows per movie, so joining them directly would **multiply** movie rows. First show the problem, then collapse each to one row per movie *before* joining.

naive = movies.merge(genres, on="movie_id").merge(movie_directors, on="movie_id")
print(f"Naive join of movies + genres + movie_directors: {len(naive):,} rows (movies has {len(movies):,})")

# One row per movie: genres and directors as pipe-separated strings plus counts
genre_agg = (genres.sort_values(["movie_id", "genre"]).groupby("movie_id")
             .agg(genres=("genre", "|".join), n_genres=("genre", "size")).reset_index())

director_agg = (movie_directors.merge(directors, on="director_id", how="left")
                .sort_values(["movie_id", "director_id"]).groupby("movie_id")
                .agg(director_ids=("director_id", lambda s: "|".join(map(str, s))),
                     director_names=("director_name", "|".join),
                     n_directors=("director_id", "size")).reset_index())
print("genre_agg rows:", len(genre_agg), "| director_agg rows:", len(director_agg))

def join_step(left, right, name, validate):
    """Left-join onto movies and print the row counts before and after."""
    out = left.merge(right, on="movie_id", how="left", validate=validate)
    print(f"{name:<20} rows before: {len(left):>6,}  after: {len(out):>6,}  new columns: {[c for c in right.columns if c != 'movie_id']}")
    return out

movies_clean = movies.copy()
movies_clean = join_step(movies_clean, ratings, "+ ratings", "one_to_one")
movies_clean = join_step(movies_clean, director_agg, "+ directors", "one_to_one")
movies_clean = join_step(movies_clean, genre_agg, "+ genres", "one_to_one")

movies_clean[["n_genres", "n_directors"]] = movies_clean[["n_genres", "n_directors"]].fillna(0).astype(int)
print("movies with no genre:", (movies_clean["n_genres"] == 0).sum(), "| no director:", (movies_clean["n_directors"] == 0).sum())

# **Why the row counts behave this way**
# - **+ ratings:** `ratings` has exactly one row per movie after removing orphans and duplicates, so a left join keeps every movie and the count does not change.
# - **+ directors / + genres:** each is collapsed to one row per movie first, so the left join cannot add rows. Movies without any director or genre get missing values (counts set to 0) instead of being dropped.
# - Joining the raw many-row tables directly would have produced the much larger "naive" row count shown above.

assert movies_clean["movie_id"].is_unique
print(movies_clean.shape)
print(movies_clean.isna().sum()[lambda s: s > 0])
print(movies_clean.head())

# ## 6. Save cleaned data

movies_clean.to_csv(PROCESSED_DIR / "movies_clean.csv", index=False)
# Cleaned long-format tables are kept too: needed for genre dummies and the director-history features
genres.to_csv(PROCESSED_DIR / "genres_clean.csv", index=False)
movie_directors.to_csv(PROCESSED_DIR / "movie_directors_clean.csv", index=False)
directors.to_csv(PROCESSED_DIR / "directors_clean.csv", index=False)
print(sorted(p.name for p in PROCESSED_DIR.glob("*.csv")))

# ## Issue log: every problem found and how it was resolved

pd.set_option("display.max_colwidth", 80)
print(pd.DataFrame(issues))

# ---
# ## Q5. Movies released before 2010: top 5 by critics and by audience
# Movies with no theater date cannot be placed before or after 2010, so they are excluded here. Ties (many movies have a perfect 100) are broken by the number of reviews.

import numpy as np
import seaborn as sns

movies_clean = pd.read_csv(PROCESSED_DIR / "movies_clean.csv", parse_dates=["in_theaters_date"])
movies_clean["theater_year"] = movies_clean["in_theaters_date"].dt.year

pre2010 = movies_clean[movies_clean["theater_year"] < 2010].copy()
print(f"{len(pre2010):,} movies released in theaters before 2010")
print(f"{(pre2010['critic_rating'] == 100).sum()} of them have a critic rating of 100, so tie-breaking matters")

def top5(df, rating_col, count_col):
    """Top 5 by rating; ties broken by the number of reviews."""
    cols = ["movie_title", "theater_year", rating_col, count_col]
    return df.sort_values([rating_col, count_col], ascending=False).head(5)[cols].reset_index(drop=True)

print("Top 5 by critics (before 2010):")
print(top5(pre2010, "critic_rating", "critic_count"))
print("Top 5 by audience (before 2010):")
print(top5(pre2010, "audience_rating", "audience_count"))

# **Takeaway (draft; edit in your own words):** the critics' list is plausible, but the audience list is full of obscure titles with a perfect 100 from only a few dozen voters (e.g. 24 or 37 audience reviews). A rating based on very few reviews is unreliable, which motivates filtering on popularity next.

# ## Q6. "Popular" movies released before 2010
# Popular = more audience reviews than the average number of audience reviews across all movies before 2010 (movies with no audience count are skipped in the average and excluded from the popular set).

mean_audience_count = pre2010["audience_count"].mean()
popular = pre2010[pre2010["audience_count"] > mean_audience_count].copy()
print(f"Average audience reviews (pre-2010 movies): {mean_audience_count:,.0f}")
print(f"{len(popular):,} popular movies ({len(popular) / len(pre2010):.1%} of pre-2010 movies)")

print("Top 5 by critics (popular, before 2010):")
print(top5(popular, "critic_rating", "critic_count"))
print("Top 5 by audience (popular, before 2010):")
print(top5(popular, "audience_rating", "audience_count"))

# **Takeaway (draft):** now the lists are well-known films (*Toy Story*, *The Godfather*, *The Shawshank Redemption*, *Star Wars: Episode V*). Requiring many reviews filters out obscure titles whose ratings come from a handful of people.

# ## Q7. MPAA rating (popular, pre-2010 movies)

pct = (popular["rating"].value_counts(dropna=False, normalize=True) * 100).round(1)
print(pct.rename("percent_of_movies").to_frame())

order = ["G", "PG", "PG-13", "R"]
avg = popular.groupby("rating")[["critic_rating", "audience_rating"]].mean().reindex(order)
print(avg.round(1))

ax = avg.plot(kind="bar", figsize=(8, 4.5), width=0.75, rot=0, color=["tab:blue", "tab:orange"])
ax.set(title="Average critic vs audience rating by MPAA rating (popular, pre-2010)",
       xlabel="MPAA rating", ylabel="Average rating (0-100)")
ax.legend(["Critics", "Audience"])
plt.show()

# **Takeaways (draft; edit after viewing):**
# - *Summary table:* PG-13 (about 42%) and R (about 32%) make up roughly three quarters of the popular movies; PG is about 20% and G about 6%. NC-17 and unrated movies essentially do not appear among popular films.
# - *Visualization:* audiences rate every category higher than critics do, except G (critics 78 vs audience 73). The gap is largest for PG-13 (critics about 49 vs audience about 61), so critics are noticeably harsher on mainstream PG-13 films. G-rated movies score highest with critics.

# ## Q8. Pair plot of the numeric columns (popular, pre-2010)
# `audience_count` is extremely skewed (a few blockbusters have tens of millions of reviews), so it is plotted on a log10 scale to make the plot readable.

pair_df = popular[["runtime_in_minutes", "critic_rating", "critic_count", "audience_rating", "audience_count"]].copy()
pair_df["audience_count"] = np.log10(pair_df["audience_count"])
pair_df = pair_df.rename(columns={"audience_count": "log10_audience_count"})

sns.pairplot(pair_df, plot_kws={"alpha": 0.4, "s": 15})
plt.show()
print(pair_df.corr().round(2))

# **Three insights (draft; confirm against the plot):**
# 1. Critic and audience ratings are positively related (movies critics like, audiences tend to like), but the relationship is loose, with a lot of spread.
# 2. Runtime is positively related to both ratings: longer movies tend to be rated higher, though runtime clusters around 90 to 120 minutes with a few very long outliers.
# 3. The number of reviews (`critic_count`, `audience_count`) is only weakly related to ratings; popularity does not guarantee quality. Review counts are right-skewed, with a long tail of blockbusters.

# ## Q9. Three more insights

# Insight 1: ratings by decade (popular, pre-2010 movies)
popular["decade"] = (popular["theater_year"] // 10 * 10).astype(int)
by_decade = popular.groupby("decade").agg(movies=("movie_id", "size"),
                                          critic=("critic_rating", "mean"),
                                          audience=("audience_rating", "mean")).round(1)
print(by_decade)
ax = by_decade[["critic", "audience"]].plot(marker="o", figsize=(8, 4), title="Average rating by decade (popular movies)")
ax.set(xlabel="Decade", ylabel="Average rating")
plt.show()

# **Insight 1 (draft):** average ratings fall steadily by decade (critics: about 95 in the 1930s to about 52 in the 2000s). Only a handful of old movies are "popular" enough to pass the filter, and they are mostly acclaimed classics, so this partly reflects survivorship rather than movies getting worse. 2000s movies dominate the sample (700 of about 1,000).

# Insight 2: do critics and audiences disagree more in some genres? (uses the cleaned genres table)
genres_clean = pd.read_csv(PROCESSED_DIR / "genres_clean.csv")
by_genre = (genres_clean.merge(popular[["movie_id", "critic_rating", "audience_rating"]], on="movie_id")
            .groupby("genre").agg(movies=("movie_id", "size"), critic=("critic_rating", "mean"),
                                  audience=("audience_rating", "mean")).round(1))
by_genre["critic_minus_audience"] = (by_genre["critic"] - by_genre["audience"]).round(1)
by_genre = by_genre[by_genre["movies"] >= 20].sort_values("critic_minus_audience")
print(by_genre)

ax = by_genre["critic_minus_audience"].plot(kind="barh", figsize=(8, 5), color="tab:purple",
                                            title="Critic rating minus audience rating, by genre")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Average critic rating minus average audience rating")
plt.show()

# **Insight 2 (draft):** critics are much harsher than audiences for Romance (about 12 points lower), Drama, Comedy, Mystery & Suspense and Horror. They are about even for Kids & Family and Science Fiction & Fantasy, and rate Animation and Classics higher than audiences do. Genre is useful for predicting critic scores.

# Insight 3: longer movies get higher ratings
bins = [0, 90, 120, 150, 600]
labels = ["up to 90", "91-120", "121-150", "over 150"]
popular["runtime_group"] = pd.cut(popular["runtime_in_minutes"], bins=bins, labels=labels)
by_runtime = popular.groupby("runtime_group", observed=True).agg(movies=("movie_id", "size"),
                                                                critic=("critic_rating", "mean"),
                                                                audience=("audience_rating", "mean")).round(1)
print(by_runtime)
ax = by_runtime[["critic", "audience"]].plot(kind="bar", rot=0, figsize=(7, 4), title="Average rating by runtime (minutes)")
ax.set(xlabel="Runtime group", ylabel="Average rating")
plt.show()

# **Insight 3 (draft):** ratings rise with runtime: movies over 150 minutes average about 77 with critics versus about 52 for movies of 90 minutes or less. Runtime is available before release, so it is a promising feature for the model.
