"""
IPL Exploratory Data Analysis (2008–2023)
==========================================
Requirements:
    pip install pandas matplotlib seaborn

Place matches.csv and deliveries.csv in the SAME folder as this script, then run:
    python ipl_analysis.py

Eight charts will be saved as PNG files in the same folder.
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── folder setup ─────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        sys.exit(f"❌  {filename} not found in {SCRIPT_DIR}\n"
                 f"    Put matches.csv and deliveries.csv in the same folder as this script.")
    return pd.read_csv(path)

# ── colour palette ────────────────────────────────────────────────────
BG, GRID = "#F8FAFC", "#E2E8F0"
BLUE, RED, GREEN, ORANGE, PURPLE = "#2563EB", "#DC2626", "#16A34A", "#EA580C", "#7C3AED"

TEAM_COLORS = {
    "Mumbai Indians":               "#004BA0",
    "Chennai Super Kings":          "#F9CD05",
    "Kolkata Knight Riders":        "#3B2160",
    "Royal Challengers Bangalore":  "#EC1C24",
    "Delhi Capitals":               "#00509E",
    "Sunrisers Hyderabad":          "#F7A721",
    "Rajasthan Royals":             "#EA1A85",
    "Punjab Kings":                 "#DC143C",
    "Gujarat Titans":               "#1C4E80",
    "Lucknow Super Giants":         "#A0C4FF",
}

sns.set_theme(style="whitegrid")
matplotlib.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG})

# ── load data ─────────────────────────────────────────────────────────
print("Loading data …")
m = load("matches.csv")
d = load("deliveries.csv")
print(f"  ✔  matches.csv   → {m.shape[0]:,} rows")
print(f"  ✔  deliveries.csv → {d.shape[0]:,} rows")

# ── summary ───────────────────────────────────────────────────────────
print("\n══════════════════════════════════════")
print("  IPL DATASET SUMMARY")
print("══════════════════════════════════════")
print(f"  Seasons   : {m['season'].min()} – {m['season'].max()}")
print(f"  Matches   : {len(m):,}")
print(f"  Deliveries: {len(d):,}")
print(f"  Teams     : {m['winner'].nunique()}")
print(f"  Venues    : {m['venue'].nunique()}")
print("══════════════════════════════════════\n")

# ── helper ────────────────────────────────────────────────────────────
def savefig(name):
    path = os.path.join(SCRIPT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✔  Saved {name}")

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 – Most Winning Teams (all-time)
# ════════════════════════════════════════════════════════════════════
wins   = m["winner"].value_counts().head(10)
colors = [TEAM_COLORS.get(t, BLUE) for t in wins.index]

fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.barh(wins.index[::-1], wins.values[::-1],
               color=colors[::-1], alpha=0.9, edgecolor="white")
for bar, val in zip(bars, wins.values[::-1]):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", fontsize=10, fontweight="bold")
ax.set_title("Most Winning Teams – IPL 2008–2023", fontsize=14, fontweight="bold")
ax.set_xlabel("Total Wins")
ax.grid(True, axis="x", color=GRID)
savefig("ipl_fig1_most_wins.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 – Season-wise Wins for Top 5 Teams
# ════════════════════════════════════════════════════════════════════
top5 = wins.head(5).index.tolist()
season_wins = (
    m[m["winner"].isin(top5)]
    .groupby(["season", "winner"])
    .size()
    .unstack(fill_value=0)
)

fig, ax = plt.subplots(figsize=(13, 6), facecolor=BG)
ax.set_facecolor(BG)
for team in top5:
    if team in season_wins.columns:
        ax.plot(season_wins.index, season_wins[team],
                marker="o", linewidth=2, markersize=5,
                color=TEAM_COLORS.get(team, BLUE), label=team)
ax.set_title("Season-wise Wins – Top 5 Teams", fontsize=14, fontweight="bold")
ax.set_xlabel("Season")
ax.set_ylabel("Wins")
ax.set_xticks(season_wins.index)
ax.tick_params(axis="x", rotation=45)
ax.legend(fontsize=9)
ax.grid(True, color=GRID)
savefig("ipl_fig2_season_wins.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 – Top 10 Run Scorers
# ════════════════════════════════════════════════════════════════════
top_scorers = d.groupby("batsman")["batsman_runs"].sum().nlargest(10)

fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.barh(top_scorers.index[::-1], top_scorers.values[::-1],
               color=ORANGE, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, top_scorers.values[::-1]):
    ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height() / 2,
            f"{val:,}", va="center", fontsize=9, fontweight="bold")
ax.set_title("Top 10 Run Scorers – IPL All Time", fontsize=14, fontweight="bold")
ax.set_xlabel("Total Runs")
ax.grid(True, axis="x", color=GRID)
savefig("ipl_fig3_top_scorers.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 – Stadiums – Most Matches Hosted
# ════════════════════════════════════════════════════════════════════
venue_counts = m["venue"].value_counts().head(10)

fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.barh(venue_counts.index[::-1], venue_counts.values[::-1],
               color=PURPLE, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, venue_counts.values[::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            str(val), va="center", fontsize=9, fontweight="bold")
ax.set_title("Top Stadiums – Most Matches Hosted", fontsize=14, fontweight="bold")
ax.set_xlabel("Matches Hosted")
ax.grid(True, axis="x", color=GRID)
savefig("ipl_fig4_stadiums.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 – Toss Decision vs Win Rate
# ════════════════════════════════════════════════════════════════════
toss = m.copy()
toss["toss_win_match_win"] = toss["toss_winner"] == toss["winner"]
toss_stats = toss.groupby("toss_decision")["toss_win_match_win"].agg(["sum", "count"])
toss_stats["win_rate"] = toss_stats["sum"] / toss_stats["count"] * 100

fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
ax.set_facecolor(BG)
labels = [k for k in ["bat", "field"] if k in toss_stats.index]
values = toss_stats.loc[labels, "win_rate"].values
display_labels = ["Chose to Bat" if l == "bat" else "Chose to Field" for l in labels]
bars = ax.bar(display_labels, values, color=[BLUE, GREEN], alpha=0.85,
              edgecolor="white", width=0.45)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontsize=12, fontweight="bold")
ax.set_ylim(0, 70)
ax.set_ylabel("Win Rate (%) after winning toss")
ax.set_title("Toss Decision vs Match Win Rate", fontsize=13, fontweight="bold")
ax.grid(True, axis="y", color=GRID)
savefig("ipl_fig5_toss.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 6 – Average Runs per Over (Powerplay / Middle / Death)
# ════════════════════════════════════════════════════════════════════
over_runs = d.groupby("over")["total_runs"].mean().reset_index()
over_runs = over_runs[over_runs["over"] < 20]

phase_colors = [GREEN if o < 6 else (ORANGE if o < 15 else RED)
                for o in over_runs["over"]]

fig, ax = plt.subplots(figsize=(13, 5), facecolor=BG)
ax.set_facecolor(BG)
ax.bar(over_runs["over"], over_runs["total_runs"],
       color=phase_colors, alpha=0.85, edgecolor="white")
ax.set_title("Average Runs per Over – All IPL Matches", fontsize=13, fontweight="bold")
ax.set_xlabel("Over Number")
ax.set_ylabel("Avg Runs per Ball")
ax.set_xticks(range(20))
legend_handles = [
    mpatches.Patch(color=GREEN,  label="Powerplay (0–5)"),
    mpatches.Patch(color=ORANGE, label="Middle (6–14)"),
    mpatches.Patch(color=RED,    label="Death (15–19)"),
]
ax.legend(handles=legend_handles, fontsize=9)
ax.grid(True, axis="y", color=GRID)
savefig("ipl_fig6_over_runs.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 7 – Player of the Match Awards (top 10)
# ════════════════════════════════════════════════════════════════════
potm = m["player_of_match"].value_counts().head(10)

fig, ax = plt.subplots(figsize=(12, 5), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.bar(potm.index, potm.values, color=BLUE, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, potm.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
            str(val), ha="center", fontsize=9, fontweight="bold")
ax.set_title("Top 10 – Player of the Match Awards", fontsize=13, fontweight="bold")
ax.set_ylabel("Awards")
ax.tick_params(axis="x", rotation=30)
ax.grid(True, axis="y", color=GRID)
savefig("ipl_fig7_potm.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 8 – Win Margin Distribution (Runs vs Wickets)
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
fig.suptitle("Win Margin Distribution", fontsize=14, fontweight="bold")

run_wins = m[m["win_by_runs"] > 0]["win_by_runs"]
wkt_wins = m[m["win_by_wickets"] > 0]["win_by_wickets"]

axes[0].hist(run_wins, bins=20, color=RED, alpha=0.8, edgecolor="white")
axes[0].set_title("Won by Runs", fontweight="bold")
axes[0].set_xlabel("Runs"); axes[0].set_ylabel("Matches")
axes[0].set_facecolor(BG); axes[0].grid(True, color=GRID)

axes[1].hist(wkt_wins, bins=9, color=GREEN, alpha=0.8, edgecolor="white")
axes[1].set_title("Won by Wickets", fontweight="bold")
axes[1].set_xlabel("Wickets"); axes[1].set_xticks(range(1, 10))
axes[1].set_facecolor(BG); axes[1].grid(True, color=GRID)

savefig("ipl_fig8_win_margins.png")

print(f"\n✅  All 8 charts saved in: {SCRIPT_DIR}")
print("    Click any .png in VS Code explorer to preview.")