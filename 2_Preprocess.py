import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import joblib

RANDOM_STATE = 42

# 1. Load
df = pd.read_csv("heart.csv")

# 2. Anomalous-value correction: replace biologically implausible zeros with NaN
df.loc[df["Cholesterol"] == 0, "Cholesterol"] = np.nan
df.loc[df["RestingBP"] == 0, "RestingBP"] = np.nan
print(f"Cholesterol missing after correction: {df['Cholesterol'].isnull().sum()}")
print(f"RestingBP missing after correction:   {df['RestingBP'].isnull().sum()}")

# 3. Feature and target separation
X = df.drop(columns=["HeartDisease"])
y = df["HeartDisease"]

numeric_features = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
categorical_features = ["Sex", "ChestPainType", "RestingECG",
                        "ExerciseAngina", "ST_Slope"]
binary_features = ["FastingBS"]

# 4. Preprocessing pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", pd.get_dummies),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", "passthrough", categorical_features),
    ("bin", "passthrough", binary_features),
])

# 5. Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"Train class balance:\n{y_train.value_counts(normalize=True)}")

# 6. Apply preprocessing (manual sequence to control encoding order)
X_train_num = X_train[numeric_features].copy()
X_test_num = X_test[numeric_features].copy()

imputer = SimpleImputer(strategy="median")
X_train_num = pd.DataFrame(
    imputer.fit_transform(X_train_num),
    columns=numeric_features, index=X_train.index
)
X_test_num = pd.DataFrame(
    imputer.transform(X_test_num),
    columns=numeric_features, index=X_test.index
)

scaler = StandardScaler()
X_train_num = pd.DataFrame(
    scaler.fit_transform(X_train_num),
    columns=numeric_features, index=X_train.index
)
X_test_num = pd.DataFrame(
    scaler.transform(X_test_num),
    columns=numeric_features, index=X_test.index
)

X_train_cat = pd.get_dummies(X_train[categorical_features], drop_first=True)
X_test_cat = pd.get_dummies(X_test[categorical_features], drop_first=True)
X_test_cat = X_test_cat.reindex(columns=X_train_cat.columns, fill_value=0)

X_train_final = pd.concat(
    [X_train_num, X_train_cat, X_train[binary_features]], axis=1
)
X_test_final = pd.concat(
    [X_test_num, X_test_cat, X_test[binary_features]], axis=1
)
print(f"Final training feature matrix: {X_train_final.shape}")

# 7. SMOTE oversampling (sensitivity analysis only, applied to training set)
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train_final, y_train)
print(f"After SMOTE: {X_train_smote.shape}, "
      f"class balance:\n{y_train_smote.value_counts(normalize=True)}")

# 8. Persist artifacts for downstream notebooks
joblib.dump({
    "X_train": X_train_final,
    "X_test": X_test_final,
    "y_train": y_train,
    "y_test": y_test,
    "X_train_smote": X_train_smote,
    "y_train_smote": y_train_smote,
    "scaler": scaler,
    "imputer": imputer,
}, "preprocessed_artifacts.joblib")
print("Artifacts saved to preprocessed_artifacts.joblib")
