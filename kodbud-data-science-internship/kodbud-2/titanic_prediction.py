import os, sys
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_curve, auc)
from sklearn.preprocessing import StandardScaler

# ── output folder = same folder as this script ───────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── colour palette ────────────────────────────────────────────────────
BG, GRID   = "#F8FAFC", "#E2E8F0"
BLUE, RED, GREEN, ORANGE = "#2563EB", "#DC2626", "#16A34A", "#EA580C"
sns.set_theme(style="whitegrid")
matplotlib.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG})

# ════════════════════════════════════════════════════════════════════
# STEP 1 – Download dataset
# ════════════════════════════════════════════════════════════════════
DATA_URL  = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DATA_PATH = os.path.join(SCRIPT_DIR, "titanic.csv")

if not os.path.exists(DATA_PATH):
    print("Downloading Titanic dataset …")
    try:
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print("  ✔  titanic.csv downloaded")
    except Exception as e:
        sys.exit(f"❌  Download failed: {e}\n"
                 "    Check your internet connection and try again.")
else:
    print("  ✔  titanic.csv already present")

# ════════════════════════════════════════════════════════════════════
# STEP 2 – Load & clean
# ════════════════════════════════════════════════════════════════════
df = pd.read_csv(DATA_PATH)
print(f"\nRaw data shape : {df.shape}")
print("Missing values :\n", df.isnull().sum()[df.isnull().sum() > 0])

# Fill missing values
df["Age"]      = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop columns with too many nulls or not useful for modelling
df = df.drop(columns=["Cabin", "Ticket", "Name", "PassengerId"])

# Encode categoricals
df["Sex"]      = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# Engineer features
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)

df = df.dropna()
print(f"\nClean data shape: {df.shape}")

# ════════════════════════════════════════════════════════════════════
# STEP 3 – Feature selection & split
# ════════════════════════════════════════════════════════════════════
FEATURES = ["Pclass", "Sex", "Age", "Fare", "Embarked", "FamilySize", "IsAlone"]
X, y = df[FEATURES], df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (important for logistic regression)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ════════════════════════════════════════════════════════════════════
# STEP 4 – Train Logistic Regression
# ════════════════════════════════════════════════════════════════════
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
y_prob = model.predict_proba(X_test_s)[:, 1]
cv     = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
acc    = accuracy_score(y_test, y_pred)

print("\n══════════════════════════════════════")
print("  MODEL RESULTS")
print("══════════════════════════════════════")
print(f"  Test Accuracy   : {acc:.4f}  ({acc:.2%})")
print(f"  CV Accuracy     : {cv.mean():.4f} ± {cv.std():.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

# ════════════════════════════════════════════════════════════════════
# Helper
# ════════════════════════════════════════════════════════════════════
def savefig(name):
    path = os.path.join(SCRIPT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  ✔  Saved {name}")

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 – EDA: Survival by key features (2×2)
# ════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=BG)
fig.suptitle("Titanic – Exploratory Data Analysis", fontsize=15, fontweight="bold")

# 1a – Overall survival count
ax = axes[0, 0]
vals = df["Survived"].value_counts()
ax.bar(["Did Not Survive", "Survived"], vals.values,
       color=[RED, GREEN], alpha=0.85, edgecolor="white")
for i, v in enumerate(vals.values):
    ax.text(i, v + 5, str(v), ha="center", fontweight="bold")
ax.set_title("Overall Survival Count", fontweight="bold")
ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID)

# 1b – Survival by Sex
ax = axes[0, 1]
sex_surv = df.groupby(["Sex", "Survived"]).size().unstack()
sex_surv.index = ["Male", "Female"]
sex_surv.plot(kind="bar", ax=ax, color=[RED, GREEN], alpha=0.85,
              edgecolor="white", rot=0)
ax.set_title("Survival by Sex", fontweight="bold")
ax.legend(["Did Not Survive", "Survived"], fontsize=8)
ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID)

# 1c – Survival by Passenger Class
ax = axes[1, 0]
pc = df.groupby(["Pclass", "Survived"]).size().unstack()
pc.index = ["1st Class", "2nd Class", "3rd Class"]
pc.plot(kind="bar", ax=ax, color=[RED, GREEN], alpha=0.85,
        edgecolor="white", rot=0)
ax.set_title("Survival by Passenger Class", fontweight="bold")
ax.legend(["Did Not Survive", "Survived"], fontsize=8)
ax.set_facecolor(BG); ax.grid(True, axis="y", color=GRID)

# 1d – Age distribution by survival
ax = axes[1, 1]
df[df["Survived"] == 0]["Age"].plot.hist(ax=ax, bins=25, alpha=0.6,
                                          color=RED, label="Did Not Survive")
df[df["Survived"] == 1]["Age"].plot.hist(ax=ax, bins=25, alpha=0.6,
                                          color=GREEN, label="Survived")
ax.set_title("Age Distribution by Survival", fontweight="bold")
ax.set_xlabel("Age"); ax.legend(fontsize=8)
ax.set_facecolor(BG); ax.grid(True, color=GRID)

plt.subplots_adjust(hspace=0.35, wspace=0.3)
savefig("t_fig1_eda.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 – Correlation Heatmap
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap="RdYlGn", center=0,
            annot=True, fmt=".2f", linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
savefig("t_fig2_correlation.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 3 – Confusion Matrix
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 5), facecolor=BG)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Did Not Survive", "Survived"],
            yticklabels=["Did Not Survive", "Survived"],
            linewidths=1, cbar=False)
ax.set_xlabel("Predicted", fontweight="bold")
ax.set_ylabel("Actual", fontweight="bold")
ax.set_title(f"Confusion Matrix  (Accuracy: {acc:.2%})",
             fontsize=13, fontweight="bold")
savefig("t_fig3_confusion.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 4 – ROC Curve
# ════════════════════════════════════════════════════════════════════
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc     = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(7, 6), facecolor=BG)
ax.set_facecolor(BG)
ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
        label=f"Logistic Regression (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1.2,
        label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.1, color=BLUE)
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curve – Titanic Survival Prediction",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10); ax.grid(True, color=GRID)
savefig("t_fig4_roc.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 5 – Feature Coefficients
# ════════════════════════════════════════════════════════════════════
coef_df = pd.DataFrame({
    "Feature": FEATURES,
    "Coefficient": model.coef_[0]
}).sort_values("Coefficient")

fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
ax.set_facecolor(BG)
colors = [GREEN if c > 0 else RED for c in coef_df["Coefficient"]]
bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"],
               color=colors, alpha=0.85, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
for bar, val in zip(bars, coef_df["Coefficient"]):
    ax.text(val + (0.02 if val >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center",
            ha="left" if val >= 0 else "right", fontsize=9)
ax.set_title("Feature Coefficients\n(green = increases survival probability)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Coefficient Value")
ax.grid(True, axis="x", color=GRID)
savefig("t_fig5_coefficients.png")

# ════════════════════════════════════════════════════════════════════
# FIGURE 6 – Cross-Validation Scores
# ════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
ax.set_facecolor(BG)
folds = [f"Fold {i+1}" for i in range(len(cv))]
bars  = ax.bar(folds, cv, color=BLUE, alpha=0.8, edgecolor="white", width=0.5)
ax.axhline(cv.mean(), color=ORANGE, linewidth=2, linestyle="--",
           label=f"Mean = {cv.mean():.3f}")
for bar, val in zip(bars, cv):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
ax.set_ylim(0.7, 1.0)
ax.set_title("5-Fold Cross-Validation Accuracy", fontsize=13, fontweight="bold")
ax.set_ylabel("Accuracy")
ax.legend(fontsize=10); ax.grid(True, axis="y", color=GRID)
savefig("t_fig6_crossval.png")

print(f"\n✅  All 6 charts saved in: {SCRIPT_DIR}")
print("    Open any .png in VS Code to preview it.")