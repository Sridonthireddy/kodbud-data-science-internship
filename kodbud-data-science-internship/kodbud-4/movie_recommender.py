"""
Movie Recommendation System – Content-Based Filtering
======================================================
Dataset : MovieLens (movies.csv + ratings.csv)
Method  : TF-IDF on genres + Cosine Similarity (scikit-learn)

Requirements:
    pip install pandas scikit-learn matplotlib seaborn

Put movies.csv and ratings.csv in the SAME folder as this script, then run:
    python movie_recommender.py

Seven charts are saved as PNG files in the same folder.
You can also call get_recommendations("Movie Title") at the bottom.
"""

import os, sys
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── folder setup ──────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        sys.exit(f"❌  {filename} not found!\n    Put it in: {SCRIPT_DIR}")
    return pd.read_csv(path)

# ── colour palette ────────────────────────────────────────────────────
BG, GRID = "#F8FAFC", "#E2E8F0"
BLUE, RED, GREEN, ORANGE, PURPLE = "#2563EB", "#DC2626", "#16A34A", "#EA580C", "#7C3AED"
sns.set_theme(style="whitegrid")
matplotlib.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG})

# ════════════════════════════════════════════════════════════════════
# STEP 1 – Load Data
# ════════════════════════════════════════════════════════════════════
print("Loading data …")
movies  = load("movies.csv")
ratings = load("ratings.csv")
print(f"  ✔  movies.csv   → {len(movies):,} movies")
print(f"  ✔  ratings.csv  → {len(ratings):,} ratings from {ratings['userId'].nunique():,} users")

# ════════════════════════════════════════════════════════════════════
# STEP 2 – Clean & Feature Engineering
# ════════════════════════════════════════════════════════════════════
movies["genres_clean"] = movies["genres"].str.replace("|", " ", regex=False)
movies["year"]         = movies["title"].str.extract(r'\((\d{4})\)').astype(float)
movies["title_clean"]  = movies["title"].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.strip()

# ════════════════════════════════════════════════════════════════════
# STEP 3 – Build TF-IDF Matrix & Cosine Similarity
# ════════════════════════════════════════════════════════════════════
print("\nBuilding TF-IDF matrix …")
tfidf        = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres_clean"])
cosine_sim   = cosine_similarity(tfidf_matrix, tfidf_matrix)
print(f"  ✔  TF-IDF matrix shape : {tfidf_matrix.shape}")
print(f"  ✔  Cosine sim matrix   : {cosine_sim.shape}")

# Build title → index lookup
idx_map = {}
for i, t in enumerate(movies["title_clean"].str.lower()):
    if t not in idx_map:
        idx_map[t] = i

# ════════════════════════════════════════════════════════════════════
# STEP 4 – Recommendation Function
# ════════════════════════════════════════════════════════════════════
def get_recommendations(title, n=10):
    """Return top-n similar movies for a given title (partial match ok)."""
    title = title.lower().strip()
    key   = next((k for k in idx_map if title in k), None)
    if key is None:
        print(f"  ⚠  '{title}' not found in dataset.")
        return pd.DataFrame()
    idx    = idx_map[key]
    scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)[1:n+1]
    result = movies.iloc[[s[0] for s in scores]][["title", "genres"]].copy()
    result["similarity"] = [round(s[1], 4) for s in scores]
    return result.reset_index(drop=True)

# ════════════════════════════════════════════════════════════════════
# STEP 5 – Print sample recommendations
# ════════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════════════════")
print("  SAMPLE RECOMMENDATIONS")
print("══════════════════════════════════════════════════════")
for test_movie in ["Toy Story", "The Dark Knight", "Forrest Gump", "Titanic"]:
    recs = get_recommendations(test_movie, 5)
    if not recs.empty:
        print(f"\n🎬  If you liked '{test_movie}', try:")
        for _, row in recs.iterrows():
            print(f"    {row['title']:<50} (similarity: {row['similarity']:.3f})")

# ════════════════════════════════════════════════════════════════════
# STEP 6 – Rating stats
# ════════════════════════════════════════════════════════════════════
avg_ratings   = ratings.groupby("movieId")["rating"].agg(["mean","count"]).reset_index()
avg_ratings.columns = ["movieId","avg_rating","num_ratings"]
movies_rated  = movies.merge(avg_ratings, on="movieId", how="left").dropna(subset=["avg_rating"])
top_rated     = movies_rated[movies_rated["num_ratings"] >= 50].nlargest(10, "avg_rating")

print("\n══════════════════════════════════════════════════════")
print("  TOP 10 HIGHEST-RATED MOVIES (min 50 ratings)")
print("══════════════════════════════════════════════════════")
for _, row in top_rated.iterrows():
    print(f"  {row['title_clean']:<45} {row['avg_rating']:.2f}/5  ({int(row['num_ratings'])} ratings)")

# ── helper ────────────────────────────────────────────────────────────
def savefig(name):
    path = os.path.join(SCRIPT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✔  Saved {name}")

print("\nGenerating charts …")

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 – Genre Distribution
# ════════════════════════════════════════════════════════════════════
genre_counts = Counter()
for g in movies["genres"]:
    for gg in g.split("|"):
        if gg != "(no genres listed)":
            genre_counts[gg] += 1
gdf    = pd.DataFrame(genre_counts.most_common(15), columns=["Genre","Count"])
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(gdf)))[::-1]

fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.barh(gdf["Genre"][::-1], gdf["Count"][::-1], color=colors, edgecolor="white")
for bar, val in zip(bars, gdf["Count"][::-1]):
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
            f"{val:,}", va="center", fontsize=9, fontweight="bold")
ax.set_title("Movie Genre Distribution – MovieLens Dataset", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Movies")
ax.grid(True, axis="x", color=GRID)
savefig("rec_fig1_genre_dist.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 – Rating Distribution
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG)
ax.set_facecolor(BG)
rc = ratings["rating"].value_counts().sort_index()
ax.bar(rc.index, rc.values, width=0.4, color=ORANGE, alpha=0.85, edgecolor="white")
ax.set_title("Rating Distribution – All Users", fontsize=14, fontweight="bold")
ax.set_xlabel("Rating (0.5 – 5.0)")
ax.set_ylabel("Number of Ratings")
ax.grid(True, axis="y", color=GRID)
savefig("rec_fig2_rating_dist.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 – Top 10 Highest Rated Movies
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
ax.set_facecolor(BG)
tr   = top_rated.sort_values("avg_rating")
bars = ax.barh(tr["title_clean"], tr["avg_rating"], color=GREEN, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, tr["avg_rating"]):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", va="center", fontsize=9, fontweight="bold")
ax.set_xlim(3.5, 5.1)
ax.set_title("Top 10 Highest-Rated Movies (min 50 ratings)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Rating")
ax.grid(True, axis="x", color=GRID)
savefig("rec_fig3_top_rated.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 – Cosine Similarity Heatmap (sample movies)
# ════════════════════════════════════════════════════════════════════
sample_titles = ["Toy Story","The Dark Knight","Titanic","Schindler's List",
                 "Pulp Fiction","Forrest Gump","The Matrix","Inception",
                 "Interstellar","The Godfather"]
sample_idx, sample_labels = [], []
for t in sample_titles:
    key = next((k for k in idx_map if t.lower() in k), None)
    if key:
        sample_idx.append(idx_map[key])
        sample_labels.append(t)

sim_sub = cosine_sim[np.ix_(sample_idx, sample_idx)]
fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
sns.heatmap(sim_sub, xticklabels=sample_labels, yticklabels=sample_labels,
            cmap="YlOrRd", ax=ax, annot=True, fmt=".2f", linewidths=0.5,
            cbar_kws={"label": "Cosine Similarity"})
ax.set_title("Cosine Similarity Between Sample Movies\n(genre-based TF-IDF)",
             fontsize=13, fontweight="bold")
ax.tick_params(axis="x", rotation=30)
ax.tick_params(axis="y", rotation=0)
savefig("rec_fig4_cosine_heatmap.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 – Recommendation bars for 3 movies
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor=BG)
fig.suptitle("Content-Based Recommendations (Cosine Similarity)", fontsize=14, fontweight="bold")

for ax, movie, color in zip(axes, ["Toy Story","The Dark Knight","Forrest Gump"],
                                   [BLUE, RED, GREEN]):
    recs = get_recommendations(movie, 8)
    if recs.empty:
        ax.text(0.5, 0.5, "No data", ha="center")
        continue
    recs["short"] = recs["title"].str.replace(r'\s*\(\d{4}\)', '', regex=True).str[:25]
    ax.set_facecolor(BG)
    bars = ax.barh(recs["short"][::-1], recs["similarity"][::-1],
                   color=color, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, recs["similarity"][::-1]):
        ax.text(bar.get_width() - 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", ha="right", fontsize=8,
                color="white", fontweight="bold")
    ax.set_title(f'If you liked\n"{movie}"', fontweight="bold", fontsize=10)
    ax.set_xlabel("Similarity Score")
    ax.set_xlim(0, 1.1)
    ax.grid(True, axis="x", color=GRID)

savefig("rec_fig5_recommendations.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 6 – Most Active Users vs Avg Rating
# ════════════════════════════════════════════════════════════════════
user_stats = ratings.groupby("userId").agg(
    num_ratings=("rating", "count"),
    avg_rating=("rating", "mean")
).reset_index()
top_users = user_stats.nlargest(200, "num_ratings")

fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
ax.set_facecolor(BG)
sc = ax.scatter(top_users["num_ratings"], top_users["avg_rating"],
                c=top_users["avg_rating"], cmap="RdYlGn",
                alpha=0.7, s=50, edgecolors="grey", linewidths=0.4)
plt.colorbar(sc, ax=ax, label="Avg Rating")
ax.set_title("Most Active Users – Ratings Count vs Avg Rating Given",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Ratings Given")
ax.set_ylabel("Average Rating")
ax.grid(True, color=GRID)
savefig("rec_fig6_user_activity.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 7 – Movies per Release Year
# ════════════════════════════════════════════════════════════════════
year_counts = movies["year"].dropna().astype(int).value_counts().sort_index()
year_counts = year_counts[year_counts.index >= 1950]

fig, ax = plt.subplots(figsize=(13, 5), facecolor=BG)
ax.set_facecolor(BG)
ax.fill_between(year_counts.index, year_counts.values, alpha=0.3, color=PURPLE)
ax.plot(year_counts.index, year_counts.values, color=PURPLE, linewidth=2)
ax.set_title("Number of Movies per Release Year", fontsize=13, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Movies")
ax.grid(True, color=GRID)
savefig("rec_fig7_movies_per_year.png")

print(f"\n✅  All 7 charts saved in: {SCRIPT_DIR}")

# ════════════════════════════════════════════════════════════════════
# TRY YOUR OWN RECOMMENDATIONS HERE
# ════════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("  TRY YOUR OWN — edit the movie title below:")
print("="*55)
my_movie = "The Silence of the Lambs"
recs = get_recommendations(my_movie, 10)
if not recs.empty:
    print(f"\nTop 10 recommendations for '{my_movie}':")
    print(recs.to_string(index=False))
