"""Training and evaluation pipeline for the obesity level classifier.

IQRClipper is imported from shared.py so joblib-serialised artefacts can be
unpickled by the FastAPI server without a module lookup error.
"""

import warnings
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from shared import IQRClipper
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, OrdinalEncoder, OneHotEncoder, LabelEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, f1_score
)

warnings.filterwarnings("ignore")

DATA_PATH   = "ObesityDataSet_raw_and_data_sinthetic.csv"
TARGET_COL  = "NObeyesdad"
MODELS_DIR  = "models"
RANDOM_SEED = 42
TEST_SIZE   = 0.15
VAL_SIZE    = 0.15

os.makedirs(MODELS_DIR, exist_ok=True)

BINARY_COLS = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]

ORDINAL_COLS = {
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
}

NOMINAL_COLS = ["Gender", "MTRANS"]

NUMERIC_COLS = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]

print("=" * 70)
print("STEP 1 — Loading data")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.apply(lambda s: s.str.strip() if s.dtype == "object" else s)

print(f"Dataset shape : {df.shape}")
print(f"\nTarget distribution:\n{df[TARGET_COL].value_counts()}\n")
missing = df.isnull().sum()
print("Missing values per column:")
print(missing[missing > 0] if missing.sum() > 0 else "  None detected.")


print("\n" + "=" * 70)
print("STEP 2 — Encoding target label")
print("=" * 70)

label_enc = LabelEncoder()
y = label_enc.fit_transform(df[TARGET_COL])
X = df.drop(columns=[TARGET_COL])
class_names = label_enc.classes_

print(f"Classes ({len(class_names)}):\n  {list(class_names)}")
joblib.dump(label_enc, os.path.join(MODELS_DIR, "label_encoder.joblib"))
print("Saved  -> models/label_encoder.joblib")


print("\n" + "=" * 70)
print("STEP 3 — Train / Validation / Test split")
print("=" * 70)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_SEED,
)

val_frac = VAL_SIZE / (1.0 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=val_frac,
    stratify=y_temp,
    random_state=RANDOM_SEED,
)

print(f"Train : {len(X_train):>5} samples  ({len(X_train)/len(X)*100:.1f}%)")
print(f"Val   : {len(X_val):>5} samples  ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test  : {len(X_test):>5} samples  ({len(X_test)/len(X)*100:.1f}%)")


print("\n" + "=" * 70)
print("STEP 4 — Building & fitting preprocessing pipeline")
print("=" * 70)

clipper = IQRClipper(cols=NUMERIC_COLS)
X_train = clipper.fit_transform(X_train)
X_val   = clipper.transform(X_val)
X_test  = clipper.transform(X_test)

BINARY_MAP = {"yes": 1, "no": 0}
for col in BINARY_COLS:
    X_train[col] = X_train[col].map(BINARY_MAP)
    X_val[col]   = X_val[col].map(BINARY_MAP)
    X_test[col]  = X_test[col].map(BINARY_MAP)

ordinal_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[ORDINAL_COLS["CAEC"], ORDINAL_COLS["CALC"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )),
])

nominal_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("ordinal", ordinal_pipe,  list(ORDINAL_COLS.keys())),
        ("nominal", nominal_pipe,  NOMINAL_COLS),
        ("numeric", numeric_pipe,  NUMERIC_COLS + BINARY_COLS),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
)

X_train_pp = preprocessor.fit_transform(X_train)
X_val_pp   = preprocessor.transform(X_val)
X_test_pp  = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()
print(f"Total features after encoding: {len(feature_names)}")

joblib.dump(clipper,      os.path.join(MODELS_DIR, "iqr_clipper.joblib"))
joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
print("Saved  -> models/iqr_clipper.joblib")
print("Saved  -> models/preprocessor.joblib")


print("\n" + "=" * 70)
print("STEP 5 — Model training & 5-fold stratified cross-validation")
print("=" * 70)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

gb = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    min_samples_leaf=4,
    subsample=0.8,
    random_state=RANDOM_SEED,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
X_trainval_pp = np.vstack([X_train_pp, X_val_pp])
y_trainval    = np.concatenate([y_train, y_val])

cv_results = {}
for name, model in [("RandomForest", rf), ("GradientBoosting", gb)]:
    scores = cross_val_score(
        model, X_trainval_pp, y_trainval,
        cv=cv, scoring="f1_weighted", n_jobs=-1,
    )
    cv_results[name] = scores
    print(f"  {name:<22}  CV F1 (weighted): {scores.mean():.4f} +/- {scores.std():.4f}")

best_name  = max(cv_results, key=lambda k: cv_results[k].mean())
best_model = rf if best_name == "RandomForest" else gb
print(f"\n  => Selected model: {best_name}")

best_model.fit(X_trainval_pp, y_trainval)


print("\n" + "=" * 70)
print("STEP 6 — Final evaluation on test set")
print("=" * 70)

y_pred = best_model.predict(X_test_pp)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average="weighted")

print(f"\n  Test Accuracy      : {acc:.4f}")
print(f"  Test F1 (weighted) : {f1:.4f}")
print(f"\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

cm   = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(11, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=45)
ax.set_title(f"Confusion Matrix — {best_name} (Test Set)", fontsize=14, pad=14)
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("Saved  -> models/confusion_matrix.png")


print("\n" + "=" * 70)
print("STEP 7 — Feature importance")
print("=" * 70)

importances = best_model.feature_importances_
fi_df = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(20)
    .reset_index(drop=True)
)

fig, ax = plt.subplots(figsize=(10, 7))
sns.barplot(data=fi_df, y="feature", x="importance", palette="viridis", ax=ax)
ax.set_title(f"Top-20 Feature Importances — {best_name}", fontsize=13)
ax.set_xlabel("Importance")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(MODELS_DIR, "feature_importance.png"), dpi=150)
plt.close()
print("Saved  -> models/feature_importance.png")
print(fi_df.to_string(index=False))


print("\n" + "=" * 70)
print("STEP 8 — Saving model artefacts")
print("=" * 70)

model_path = os.path.join(MODELS_DIR, f"{best_name.lower()}_model.joblib")
joblib.dump(best_model, model_path)
print(f"Saved  -> {model_path}")

metadata = {
    "model_name":    best_name,
    "classes":       list(class_names),
    "feature_names": list(feature_names),
    "binary_cols":   BINARY_COLS,
    "binary_map":    BINARY_MAP,
    "numeric_cols":  NUMERIC_COLS,
    "ordinal_cols":  list(ORDINAL_COLS.keys()),
    "nominal_cols":  NOMINAL_COLS,
    "test_accuracy": round(acc, 4),
    "test_f1":       round(f1, 4),
}
joblib.dump(metadata, os.path.join(MODELS_DIR, "metadata.joblib"))
print("Saved  -> models/metadata.joblib")

print("\n" + "=" * 70)
print("PIPELINE COMPLETE")
print(f"  Model    : {best_name}")
print(f"  Accuracy : {acc:.4f}")
print(f"  F1 Score : {f1:.4f}")
print("=" * 70)
print("""
Artefacts saved to ./models/:
  label_encoder.joblib    — LabelEncoder for NObeyesdad classes
  iqr_clipper.joblib      — Outlier capper (fitted on train only)
  preprocessor.joblib     — ColumnTransformer (ordinal + OHE + scaler)
  <model>_model.joblib    — Final trained classifier
  metadata.joblib         — Column names, class list, eval metrics
  confusion_matrix.png    — Confusion matrix heatmap
  feature_importance.png  — Top-20 feature importances
""")
