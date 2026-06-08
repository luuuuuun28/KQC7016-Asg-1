import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

sns.set_theme(style="whitegrid")
pd.set_option('display.max_columns', None)
# 1. Load RAW data (we need interpretable bins, not scaled values)
df = pd.read_csv("heart.csv")

# 2. Discretize continuous variables into clinical bins
def bin_age(a):
    return ("Age_<40" if a < 40 else "Age_40-54" if a < 55
            else "Age_55-64" if a < 65 else "Age_>=65")
def bin_bp(b):
    return ("BP_normal" if b < 120 else "BP_elevated" if b < 140 else "BP_high")
def bin_chol(c):
    if c == 0: return "Chol_missing"
    return ("Chol_normal" if c < 200 else "Chol_borderline"
            if c < 240 else "Chol_high")
def bin_hr(h):
    return ("MaxHR_low" if h < 100 else "MaxHR_mid" if h < 140 else "MaxHR_high")
def bin_oldpeak(o):
    return ("Oldpeak_none" if o <= 0 else "Oldpeak_mild"
            if o < 2 else "Oldpeak_marked")

df_cat = pd.DataFrame({
    "Age":            df["Age"].apply(bin_age),
    "Sex":            "Sex_" + df["Sex"],
    "ChestPain":      "CP_"  + df["ChestPainType"],
    "RestingBP":      df["RestingBP"].apply(bin_bp),
    "Cholesterol":    df["Cholesterol"].apply(bin_chol),
    "FastingBS":      np.where(df["FastingBS"] == 1, "FBS_high", "FBS_normal"),
    "RestingECG":     "ECG_" + df["RestingECG"],
    "MaxHR":          df["MaxHR"].apply(bin_hr),
    "ExerciseAngina": np.where(df["ExerciseAngina"] == "Y", "Angina_yes",
                               "Angina_no"),
    "Oldpeak":        df["Oldpeak"].apply(bin_oldpeak),
    "ST_Slope":       "ST_" + df["ST_Slope"],
    "HeartDisease":   np.where(df["HeartDisease"] == 1, "Disease_yes",
                               "Disease_no"),
})

# 3. Convert to one-hot transaction matrix
transactions = pd.get_dummies(df_cat, prefix="", prefix_sep="").astype(bool)
print(f"Transaction matrix: {transactions.shape}")

# 4. Mine frequent itemsets
MIN_SUPPORT = 0.10
frequent = apriori(transactions, min_support=MIN_SUPPORT,
                   use_colnames=True, max_len=4)
print(f"Frequent itemsets found: {len(frequent)}")

# 5. Generate rules and filter to those that predict the target
rules = association_rules(frequent, metric="confidence", min_threshold=0.70)
rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(x))
rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(x))

target_rules = rules[
    rules["consequents_str"].isin(["Disease_yes", "Disease_no"])
    & (rules["lift"] >= 1.5)
].sort_values("lift", ascending=False)

top_yes = target_rules.query("consequents_str == 'Disease_yes'").head(15)
top_no  = target_rules.query("consequents_str == 'Disease_no'").head(15)
print("\nTop rules predicting heart disease:")
print(top_yes[["antecedents_str", "support", "confidence", "lift"]].round(3))
print("\nTop rules predicting absence of disease:")
print(top_no[["antecedents_str", "support", "confidence", "lift"]].round(3))

target_rules[["antecedents_str", "consequents_str",
              "support", "confidence", "lift"]].to_csv(
    "association_rules.csv", index=False
)

# 6. Scatter plot of rule quality
plt.figure(figsize=(8, 6))
sc = plt.scatter(target_rules["support"], target_rules["confidence"],
                 c=target_rules["lift"], cmap="viridis", s=60, alpha=0.8)
plt.colorbar(sc, label="Lift")
plt.xlabel("Support"); plt.ylabel("Confidence")
plt.title("Association Rules Quality: Support, Confidence, and Lift")
plt.tight_layout()
plt.savefig("fig13_rules_scatter.png", dpi=150); plt.show()

# 7. Top 10 disease-positive rules by lift
top_plot = top_yes.head(10).copy()
top_plot["rule"] = top_plot["antecedents_str"].str.slice(0, 50) + " => Disease"
plt.figure(figsize=(9, 6))
sns.barplot(data=top_plot, x="lift", y="rule", palette="rocket_r")
plt.xlabel("Lift"); plt.ylabel("")
plt.title("Top 10 Rules Predicting Heart Disease (by Lift)")
plt.tight_layout()
plt.savefig("fig14_top_rules.png", dpi=150); plt.show()
