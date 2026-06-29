"""
Salary Prediction Model – Linear Regression
============================================
Dataset : Salary_Data.csv (Age, Gender, Education, Job Title, Experience, Salary)
Method  : Linear Regression with feature engineering (scikit-learn)
Metrics : R², RMSE, MAE, 5-Fold Cross-Validation

Requirements:
    pip install pandas scikit-learn matplotlib seaborn

Put Salary_Data.csv in the SAME folder as this script, then run:
    python salary_prediction.py

Eight charts are saved as PNG files in the same folder.
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── folder setup ──────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        sys.exit(f"ERROR: {filename} not found!\n   Put it in: {SCRIPT_DIR}")
    return pd.read_csv(path)

# ── colour palette ────────────────────────────────────────────────────
BG, GRID = "#F8FAFC", "#E2E8F0"
BLUE, RED, GREEN, ORANGE, PURPLE = "#2563EB", "#DC2626", "#16A34A", "#EA580C", "#7C3AED"
sns.set_theme(style="whitegrid")
matplotlib.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG})

# ════════════════════════════════════════════════════════════════════
# STEP 1 – Load & Clean
# ════════════════════════════════════════════════════════════════════
print("Loading data ...")
df = load("Salary_Data.csv")
df.columns = [c.strip() for c in df.columns]
df = df.dropna()
df = df[df["Salary"] > 1000]   # remove bad outlier rows
print(f"  Clean dataset: {len(df)} rows, {df.shape[1]} columns")

# ════════════════════════════════════════════════════════════════════
# STEP 2 – Feature Engineering
# ════════════════════════════════════════════════════════════════════
# Encode Education Level as ordinal (Bachelor=1, Master=2, PhD=3)
edu_order = {"Bachelor's": 1, "Master's": 2, "PhD": 3}
df["Education_enc"] = df["Education Level"].map(edu_order)

# Encode Gender
df["Gender_enc"] = LabelEncoder().fit_transform(df["Gender"])

# Extract seniority level from Job Title
def seniority(title):
    t = str(title).lower()
    if any(w in t for w in ["senior","director","vp","chief","head","lead"]): return 3
    if any(w in t for w in ["junior","intern","entry","associate"]):           return 1
    return 2

df["Seniority"] = df["Job Title"].apply(seniority)

FEATURES = ["Age", "Gender_enc", "Education_enc", "Years of Experience", "Seniority"]
X = df[FEATURES]
y = df["Salary"]

print(f"\n  Features used: {FEATURES}")
print(f"  Target       : Salary  (range: ${y.min():,.0f} - ${y.max():,.0f})")

# ════════════════════════════════════════════════════════════════════
# STEP 3 – Train / Test Split + Scaling
# ════════════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ════════════════════════════════════════════════════════════════════
# STEP 4 – Train Linear Regression Model
# ════════════════════════════════════════════════════════════════════
model  = LinearRegression()
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
mae    = mean_absolute_error(y_test, y_pred)
r2     = r2_score(y_test, y_pred)
cv     = cross_val_score(model, scaler.fit_transform(X), y, cv=5, scoring="r2")

print("\n" + "="*45)
print("  MODEL RESULTS – Linear Regression")
print("="*45)
print(f"  R2 Score   : {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"  RMSE       : ${rmse:,.0f}")
print(f"  MAE        : ${mae:,.0f}")
print(f"  CV R2 Mean : {cv.mean():.4f} +/- {cv.std():.4f}")

# Feature coefficients
coef_df = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": model.coef_
}).sort_values("Coefficient")

print("\n  Feature Coefficients (impact on salary):")
for _, row in coef_df.iterrows():
    direction = "+" if row["Coefficient"] > 0 else ""
    print(f"    {row['Feature']:<25} {direction}${row['Coefficient']:,.0f}")

# ── helper ────────────────────────────────────────────────────────────
def savefig(name):
    path = os.path.join(SCRIPT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved {name}")

print("\nGenerating charts ...")

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 – EDA: Education, Gender, Experience vs Salary
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG)
fig.suptitle("Salary EDA – Key Feature Relationships", fontsize=14, fontweight="bold")

# 1a – Education
edu_sal = df.groupby("Education Level")["Salary"].median().reindex(
    ["Bachelor's", "Master's", "PhD"])
axes[0].bar(edu_sal.index, edu_sal.values / 1000,
            color=[BLUE, GREEN, PURPLE], alpha=0.85, edgecolor="white")
for i, v in enumerate(edu_sal.values):
    axes[0].text(i, v/1000+1, f"${v/1000:.0f}K", ha="center", fontweight="bold", fontsize=9)
axes[0].set_title("Median Salary by Education", fontweight="bold")
axes[0].set_ylabel("Salary ($K)")
axes[0].set_facecolor(BG); axes[0].grid(True, axis="y", color=GRID)

# 1b – Gender
gen_sal = df.groupby("Gender")["Salary"].median()
axes[1].bar(gen_sal.index, gen_sal.values / 1000,
            color=[ORANGE, RED], alpha=0.85, edgecolor="white", width=0.4)
for i, v in enumerate(gen_sal.values):
    axes[1].text(i, v/1000+1, f"${v/1000:.0f}K", ha="center", fontweight="bold", fontsize=9)
axes[1].set_title("Median Salary by Gender", fontweight="bold")
axes[1].set_ylabel("Salary ($K)")
axes[1].set_facecolor(BG); axes[1].grid(True, axis="y", color=GRID)

# 1c – Experience scatter
axes[2].scatter(df["Years of Experience"], df["Salary"] / 1000,
                alpha=0.5, color=BLUE, s=25, edgecolors="white", linewidths=0.3)
m, b = np.polyfit(df["Years of Experience"], df["Salary"] / 1000, 1)
xline = np.linspace(0, 25, 100)
axes[2].plot(xline, m * xline + b, color=RED, linewidth=2, label="Trend")
axes[2].set_title("Experience vs Salary", fontweight="bold")
axes[2].set_xlabel("Years of Experience")
axes[2].set_ylabel("Salary ($K)")
axes[2].legend(fontsize=9)
axes[2].set_facecolor(BG); axes[2].grid(True, color=GRID)

plt.subplots_adjust(wspace=0.35)
savefig("sal_fig1_eda.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 – Salary Distribution (Histogram + Boxplot)
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
fig.suptitle("Salary Distribution", fontsize=14, fontweight="bold")

axes[0].hist(df["Salary"] / 1000, bins=30, color=BLUE, alpha=0.8, edgecolor="white")
axes[0].axvline(df["Salary"].median() / 1000, color=RED, linewidth=2, linestyle="--",
                label=f"Median: ${df['Salary'].median()/1000:.0f}K")
axes[0].set_title("Histogram", fontweight="bold")
axes[0].set_xlabel("Salary ($K)"); axes[0].set_ylabel("Count")
axes[0].legend(fontsize=9)
axes[0].set_facecolor(BG); axes[0].grid(True, color=GRID)

edu_order_list = ["Bachelor's", "Master's", "PhD"]
df_edu = df[df["Education Level"].isin(edu_order_list)]
for edu, color in zip(edu_order_list, [BLUE, GREEN, PURPLE]):
    vals = df_edu[df_edu["Education Level"]==edu]["Salary"]/1000
    axes[1].boxplot(vals, positions=[edu_order_list.index(edu)],
                    patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.6),
                    medianprops=dict(color="black", linewidth=2),
                    widths=0.5)
axes[1].set_xticks([0,1,2]); axes[1].set_xticklabels(edu_order_list)
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"${x:.0f}K"))
axes[1].set_title("Salary Box Plot by Education", fontweight="bold")
axes[1].set_facecolor(BG); axes[1].grid(True, axis="y", color=GRID)
savefig("sal_fig2_distribution.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 – Correlation Heatmap
# ════════════════════════════════════════════════════════════════════
corr_df = df[["Age", "Gender_enc", "Education_enc",
              "Years of Experience", "Seniority", "Salary"]].corr()
fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(corr_df, mask=mask, ax=ax, cmap="RdYlGn", center=0,
            annot=True, fmt=".2f", linewidths=0.5)
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
savefig("sal_fig3_correlation.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 – Actual vs Predicted
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
ax.set_facecolor(BG)
ax.scatter(y_test / 1000, y_pred / 1000, alpha=0.6, color=BLUE,
           s=40, edgecolors="white", linewidths=0.4, label="Predictions")
mn = min(y_test.min(), y_pred.min()) / 1000
mx = max(y_test.max(), y_pred.max()) / 1000
ax.plot([mn, mx], [mn, mx], color=RED, linewidth=2, linestyle="--",
        label="Perfect Prediction")
ax.set_title(f"Actual vs Predicted Salary\nR2={r2:.3f}  |  RMSE=${rmse:,.0f}  |  MAE=${mae:,.0f}",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Actual Salary")
ax.set_ylabel("Predicted Salary")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}K"))
ax.legend(fontsize=10); ax.grid(True, color=GRID)
savefig("sal_fig4_actual_vs_predicted.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 – Residuals Analysis
# ════════════════════════════════════════════════════════════════════
residuals = y_test - y_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
fig.suptitle("Residual Analysis", fontsize=14, fontweight="bold")

axes[0].scatter(y_pred / 1000, residuals / 1000, alpha=0.6, color=ORANGE,
                s=35, edgecolors="white", linewidths=0.3)
axes[0].axhline(0, color=RED, linewidth=1.5, linestyle="--")
axes[0].set_title("Residuals vs Predicted", fontweight="bold")
axes[0].set_xlabel("Predicted ($K)"); axes[0].set_ylabel("Residual ($K)")
axes[0].set_facecolor(BG); axes[0].grid(True, color=GRID)

axes[1].hist(residuals / 1000, bins=25, color=PURPLE, alpha=0.8, edgecolor="white")
axes[1].axvline(0, color=RED, linewidth=2, linestyle="--")
axes[1].set_title("Residual Distribution (should be ~normal)", fontweight="bold")
axes[1].set_xlabel("Residual ($K)"); axes[1].set_ylabel("Count")
axes[1].set_facecolor(BG); axes[1].grid(True, color=GRID)
savefig("sal_fig5_residuals.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 6 – Feature Coefficients
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
ax.set_facecolor(BG)
bar_colors = [GREEN if c > 0 else RED for c in coef_df["Coefficient"]]
bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"] / 1000,
               color=bar_colors, alpha=0.85, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
for bar, val in zip(bars, coef_df["Coefficient"] / 1000):
    ax.text(val + (0.3 if val >= 0 else -0.3),
            bar.get_y() + bar.get_height() / 2,
            f"${val:.1f}K", va="center",
            ha="left" if val >= 0 else "right", fontsize=9)
ax.set_title("Feature Coefficients – Impact on Salary\n(green = increases salary, red = decreases)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Coefficient Value ($K)")
ax.grid(True, axis="x", color=GRID)
savefig("sal_fig6_coefficients.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 7 – Top 15 Job Titles by Avg Salary
# ════════════════════════════════════════════════════════════════════
job_sal = df.groupby("Job Title")["Salary"].agg(["mean","count"])
job_sal = job_sal[job_sal["count"] >= 3].nlargest(15, "mean").sort_values("mean")

fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG)
ax.set_facecolor(BG)
bars = ax.barh(job_sal.index, job_sal["mean"] / 1000,
               color=BLUE, alpha=0.85, edgecolor="white")
for bar, val in zip(bars, job_sal["mean"] / 1000):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"${val:.0f}K", va="center", fontsize=8, fontweight="bold")
ax.set_title("Top 15 Job Titles by Average Salary (min 3 entries)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Average Salary ($K)")
ax.grid(True, axis="x", color=GRID)
savefig("sal_fig7_job_salaries.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 8 – 5-Fold Cross-Validation R2 Scores
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4), facecolor=BG)
ax.set_facecolor(BG)
folds = [f"Fold {i+1}" for i in range(len(cv))]
bars  = ax.bar(folds, cv, color=BLUE, alpha=0.8, edgecolor="white", width=0.5)
ax.axhline(cv.mean(), color=ORANGE, linewidth=2, linestyle="--",
           label=f"Mean R2 = {cv.mean():.3f}")
for bar, val in zip(bars, cv):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
ax.set_ylim(0, 1)
ax.set_title("5-Fold Cross-Validation R2 Scores", fontsize=13, fontweight="bold")
ax.set_ylabel("R2 Score")
ax.legend(fontsize=10); ax.grid(True, axis="y", color=GRID)
savefig("sal_fig8_crossval.png")

print(f"\nAll 8 charts saved in: {SCRIPT_DIR}")

# ════════════════════════════════════════════════════════════════════
# PREDICT A CUSTOM SALARY — edit the values below
# ════════════════════════════════════════════════════════════════════
print("\n" + "="*45)
print("  CUSTOM SALARY PREDICTION")
print("="*45)

custom = {
    "Age": 35,
    "Gender_enc": 1,        # 0=Female, 1=Male
    "Education_enc": 2,     # 1=Bachelor, 2=Master, 3=PhD
    "Years of Experience": 8,
    "Seniority": 2          # 1=Junior, 2=Mid, 3=Senior
}
custom_df = pd.DataFrame([custom])[FEATURES]
custom_s  = scaler.transform(custom_df)
predicted = model.predict(custom_s)[0]
print(f"  Input : Age=35, Master's, 8 yrs exp, Mid-level")
print(f"  Predicted Salary: ${predicted:,.0f}")
