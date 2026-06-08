import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42

# 1. Load data
df = pd.read_csv("heart.csv")
pd.set_option('display.max_columns', None)
print(f"Shape: {df.shape}")
print(df.head())

# 2. Basic info and summary statistics
print(df.info())
print(df.describe(include="all").T)

# 3. Missing values and anomalous zero check
missing_summary = pd.DataFrame({
    "null_count": df.isnull().sum(),
    "zero_count": (df.select_dtypes(include=np.number) == 0).sum(),
})
print(missing_summary)

# 4. Class balance
class_counts = df["HeartDisease"].value_counts(normalize=True).rename(
    {0: "No disease", 1: "Disease"}
)
print(class_counts)

plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="HeartDisease")
plt.title("Class balance of HeartDisease target")
plt.xticks([0, 1], ["No disease", "Disease"])
plt.tight_layout()
plt.savefig("fig2_class_balance.png", dpi=150)
plt.show()

# 5. Univariate distributions (numeric)
numeric_cols = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, col in zip(axes.flat, numeric_cols):
    sns.histplot(data=df, x=col, hue="HeartDisease", kde=True,
                 element="step", ax=ax)
    ax.set_title(col)
axes.flat[-1].axis("off")
plt.tight_layout()
plt.savefig("fig3_numeric_distributions.png", dpi=150)
plt.show()

# 6. Univariate distributions (categorical)
cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flat, cat_cols):
    sns.countplot(data=df, x=col, hue="HeartDisease", ax=ax)
    ax.set_title(col)
axes.flat[-1].axis("off")
plt.tight_layout()
plt.savefig("fig3b_categorical_distributions.png", dpi=150)
plt.show()

# 7. Correlation heatmap (numeric + encoded categoricals for inspection)
df_corr = df.copy()
for col in ["Sex", "ExerciseAngina"]:
    df_corr[col] = df_corr[col].map({"M": 1, "F": 0, "Y": 1, "N": 0})

plt.figure(figsize=(8, 6))
sns.heatmap(df_corr.select_dtypes(include=np.number).corr(),
            annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation heatmap of numeric and binary features")
plt.tight_layout()
plt.savefig("fig4_correlation_heatmap.png", dpi=150)
plt.show()
