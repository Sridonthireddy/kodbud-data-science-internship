"""
COVID-19 Data Analysis
======================
Requirements:  pip install pandas matplotlib seaborn

Place all CSV files in the SAME folder as this script, then run:
    python covid_analysis.py

Six charts will be saved as PNG files in the same folder.
"""

import os
import sys
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── make sure we can find the CSVs next to this script ───────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        sys.exit(f"❌  File not found: {path}\n"
                 f"    Put all CSV files in the same folder as this script.")
    return pd.read_csv(path)

# ── colour palette ────────────────────────────────────────────────────
BLUE   = "#2563EB"
RED    = "#DC2626"
GREEN  = "#16A34A"
ORANGE = "#EA580C"
BG     = "#F8FAFC"
GRID   = "#E2E8F0"

sns.set_theme(style="whitegrid", palette="muted")
matplotlib.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG})

# ── load datasets ─────────────────────────────────────────────────────
print("Loading data …")
day  = load("day_wise.csv")
wld  = load("worldometer_data.csv")

day["Date"] = pd.to_datetime(day["Date"])
day = day.sort_values("Date").reset_index(drop=True)

# ── quick summary ─────────────────────────────────────────────────────
print("\n══════════════════════════════════════")
print("  COVID-19 GLOBAL SUMMARY")
print("══════════════════════════════════════")
print(f"  Period  : {day['Date'].iloc[0].date()}  →  {day['Date'].iloc[-1].date()}")
print(f"  Confirmed : {day['Confirmed'].iloc[-1]:>15,.0f}")
print(f"  Deaths    : {day['Deaths'].iloc[-1]:>15,.0f}")
print(f"  Recovered : {day['Recovered'].iloc[-1]:>15,.0f}")

cfr = day["Deaths"].iloc[-1] / day["Confirmed"].iloc[-1] * 100
rec = day["Recovered"].iloc[-1] / day["Confirmed"].iloc[-1] * 100
peak_idx = day["New cases"].idxmax()
print(f"  Global CFR      : {cfr:.2f}%")
print(f"  Recovery rate   : {rec:.2f}%")
print(f"  Peak day (cases): {day.loc[peak_idx, 'Date'].date()}  —  {day.loc[peak_idx, 'New cases']:,.0f} new cases")
print("══════════════════════════════════════\n")

# ── helper ────────────────────────────────────────────────────────────
def savefig(name):
    out = os.path.join(SCRIPT_DIR, name)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✔  Saved {name}")

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 – Daily New Cases, Deaths & Recoveries (with 7-day avg)
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
fig.suptitle("COVID-19 Daily Trends (Global)", fontsize=16, fontweight="bold", y=1.01)

datasets = [
    ("New cases",     BLUE,  "Daily New Cases"),
    ("New deaths",    RED,   "Daily New Deaths"),
    ("New recovered", GREEN, "Daily New Recoveries"),
]
for ax, (col, color, title) in zip(axes, datasets):
    rolling = day[col].rolling(7, center=True).mean()
    ax.fill_between(day["Date"], day[col], alpha=0.25, color=color)
    ax.plot(day["Date"], rolling, color=color, linewidth=2.2, label="7-day avg")
    ax.set_title(title, fontweight="bold", loc="left", fontsize=11)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{int(x):,}")
    )
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(fontsize=9)

axes[-1].set_xlabel("Date")
plt.subplots_adjust(hspace=0.35)
savefig("fig1_daily_trends.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 – Cumulative Confirmed / Deaths / Recovered / Active
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(day["Date"], day["Confirmed"] / 1e6, color=BLUE,  linewidth=2.2, label="Confirmed")
ax.plot(day["Date"], day["Recovered"] / 1e6, color=GREEN, linewidth=2.2, label="Recovered")
ax.plot(day["Date"], day["Deaths"]    / 1e6, color=RED,   linewidth=2.2, label="Deaths")
ax.fill_between(day["Date"], day["Active"] / 1e6, alpha=0.15, color=ORANGE, label="Active")
ax.set_title("Cumulative COVID-19 Cases (Global)", fontsize=14, fontweight="bold")
ax.set_ylabel("Cases (Millions)")
ax.set_xlabel("Date")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}M"))
ax.grid(True, color=GRID)
ax.legend(fontsize=10)
savefig("fig2_cumulative.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 – Top 15 Countries by Total Cases
# ════════════════════════════════════════════════════════════════════
top15 = (
    wld.nlargest(15, "TotalCases")
       [["Country/Region", "TotalCases", "TotalDeaths", "TotalRecovered"]]
       .sort_values("TotalCases")
)

fig, ax = plt.subplots(figsize=(12, 7))
ax.barh(top15["Country/Region"], top15["TotalCases"]    / 1e6, color=BLUE,  alpha=0.85, label="Cases")
ax.barh(top15["Country/Region"], top15["TotalDeaths"]   / 1e6, color=RED,   alpha=0.85, label="Deaths")
ax.barh(top15["Country/Region"], top15["TotalRecovered"]/ 1e6, color=GREEN, alpha=0.6,  label="Recovered")
ax.set_title("Top 15 Countries – Total Cases, Deaths & Recoveries", fontsize=13, fontweight="bold")
ax.set_xlabel("Cases (Millions)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}M"))
ax.grid(True, axis="x", color=GRID)
ax.legend(fontsize=9, loc="lower right")
savefig("fig3_top15_countries.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 – Case Fatality Rate (CFR) by Continent
# ════════════════════════════════════════════════════════════════════
cont_grp = (
    wld.dropna(subset=["Continent"])
       .groupby("Continent")[["TotalCases", "TotalDeaths"]]
       .sum()
)
cont_grp["CFR"] = (cont_grp["TotalDeaths"] / cont_grp["TotalCases"] * 100).round(2)
cont_grp = cont_grp.sort_values("CFR", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
median_cfr = cont_grp["CFR"].median()
colors = [RED if v > median_cfr else BLUE for v in cont_grp["CFR"]]
bars = ax.bar(cont_grp.index, cont_grp["CFR"], color=colors, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, cont_grp["CFR"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_title("Case Fatality Rate (CFR) by Continent", fontsize=13, fontweight="bold")
ax.set_ylabel("CFR (%)")
ax.grid(True, axis="y", color=GRID)
savefig("fig4_cfr_continent.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 – Recovery Rate vs CFR Scatter (top 40 countries)
# ════════════════════════════════════════════════════════════════════
top40 = wld.nlargest(40, "TotalCases").copy()
top40["RecoveryRate"] = (top40["TotalRecovered"] / top40["TotalCases"] * 100).round(2)
top40["CFR2"]         = (top40["TotalDeaths"]    / top40["TotalCases"] * 100).round(2)

fig, ax = plt.subplots(figsize=(11, 7))
sc = ax.scatter(
    top40["RecoveryRate"], top40["CFR2"],
    s=top40["TotalCases"] / 15_000,
    c=top40["TotalCases"], cmap="Blues",
    alpha=0.8, edgecolors="grey", linewidths=0.5,
)
plt.colorbar(sc, ax=ax, label="Total Cases")
for _, row in top40.iterrows():
    ax.annotate(row["Country/Region"], (row["RecoveryRate"], row["CFR2"]),
                fontsize=7, ha="left", alpha=0.85)
ax.set_title(
    "Recovery Rate vs Case Fatality Rate\n(Top 40 Countries; bubble size = case volume)",
    fontsize=12, fontweight="bold",
)
ax.set_xlabel("Recovery Rate (%)")
ax.set_ylabel("Case Fatality Rate (%)")
ax.grid(True, color=GRID)
savefig("fig5_recovery_vs_cfr.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 6 – Monthly Deaths per 100 Cases Heatmap
# ════════════════════════════════════════════════════════════════════
day["Month"] = day["Date"].dt.strftime("%b %Y")
month_order  = day.drop_duplicates("Month")["Month"].tolist()
pivot = day.pivot_table(index="Month", values="Deaths / 100 Cases", aggfunc="mean")
pivot = pivot.reindex(month_order)

fig, ax = plt.subplots(figsize=(4, 9))
sns.heatmap(pivot, ax=ax, cmap="Reds", linewidths=0.4,
            annot=True, fmt=".2f", cbar_kws={"label": "Deaths / 100 Cases"})
ax.set_title("Deaths per 100 Cases\nby Month", fontsize=12, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("")
savefig("fig6_monthly_heatmap.png")

print("\n✅  All 6 charts saved in:", SCRIPT_DIR)
print("    Open them in VS Code's image preview or any image viewer.")