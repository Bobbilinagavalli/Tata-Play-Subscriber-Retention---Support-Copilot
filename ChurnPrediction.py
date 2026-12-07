import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sqlite3
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table


with sqlite3.connect(Path("data") / "tataplay.db") as connection:
    feature_table = build_feature_table(connection)

model_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
missing_features = set(model_features) - set(feature_table.columns)
if missing_features:
    raise ValueError(
        f"Subscriber data is missing model features: {sorted(missing_features)}"
    )
if "churned" not in feature_table.columns:
    raise ValueError("Subscriber data is missing target column 'churned'")

X = feature_table[model_features]
y = feature_table["churned"]

LEAKAGE_NUMERIC_FEATURES = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
LEAKAGE_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + ["closure_request_logged"]
LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]
missing_leakage_columns = set(LEAKAGE_COLUMNS) - set(feature_table.columns)
if missing_leakage_columns:
    raise ValueError(
        f"Subscriber data is missing leakage columns: {sorted(missing_leakage_columns)}"
    )

all_indices = np.arange(len(y))
train_validation_indices, test_indices = train_test_split(
    all_indices,
    test_size=0.2,
    stratify=y,
    random_state=42,
)
train_indices, validation_indices = train_test_split(
    train_validation_indices,
    test_size=0.25,
    stratify=y.iloc[train_validation_indices],
    random_state=42,
)

X_train = X.iloc[train_indices]
y_train = y.iloc[train_indices]
X_validation = X.iloc[validation_indices]
y_validation = y.iloc[validation_indices]
X_test = X.iloc[test_indices]
y_test = y.iloc[test_indices]
test_subscriber_ids = feature_table["subscriber_id"].iloc[test_indices]

print("Split rows:", len(train_indices), len(validation_indices), len(test_indices))
print(
    "Train/validation churners:",
    int(y_train.sum()),
    int(y_validation.sum()),
)

numeric_preprocessing = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)
categorical_preprocessing = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_preprocessing, NUMERIC_FEATURES),
        ("cat", categorical_preprocessing, CATEGORICAL_FEATURES),
    ],
    sparse_threshold=0.0,
)

X_train_transformed = preprocessor.fit_transform(X_train)
if not isinstance(X_train_transformed, np.ndarray):
    raise TypeError("The configured preprocessor should produce a dense array")
transformed_values_are_finite = bool(np.isfinite(X_train_transformed).all())
if not transformed_values_are_finite:
    raise ValueError("Transformed training features contain missing or infinite values")

feature_names = preprocessor.get_feature_names_out()
learned_numeric_imputer = preprocessor.named_transformers_["num"].named_steps[
    "imputer"
]
learned_numeric_scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
age_median = learned_numeric_imputer.statistics_[NUMERIC_FEATURES.index("age")]
tenure_scaler_mean = learned_numeric_scaler.mean_[
    NUMERIC_FEATURES.index("tenure_months")
]
full_data_tenure_mean = X["tenure_months"].mean()
print("Preprocessed output columns:", len(feature_names))
print("Training median age:", age_median)
print(
    "Tenure means (training scaler, full data):",
    round(float(tenure_scaler_mean), 2),
    round(float(full_data_tenure_mean), 2),
)
print("All transformed training values are finite:", transformed_values_are_finite)

baseline_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)
baseline_pipeline.fit(X_train, y_train)

leakage_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            LEAKAGE_NUMERIC_FEATURES,
        ),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            LEAKAGE_CATEGORICAL_FEATURES,
        ),
    ]
)
X_with_leakage = feature_table[
    model_features + ["closure_request_logged", "next_cycle_recharge_inr"]
]
X_leakage_train = X_with_leakage.iloc[train_indices]
X_leakage_validation = X_with_leakage.iloc[validation_indices]
leakage_pipeline = Pipeline(
    steps=[
        ("preprocessor", leakage_preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)
leakage_pipeline.fit(X_leakage_train, y_train)
leakage_validation_predictions = leakage_pipeline.predict(X_leakage_validation)
leakage_accuracy = accuracy_score(y_validation, leakage_validation_predictions)
leakage_f1 = f1_score(y_validation, leakage_validation_predictions, zero_division=0)

no_leakage_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)
no_leakage_pipeline.fit(X_train, y_train)
no_leakage_validation_predictions = no_leakage_pipeline.predict(X_validation)
no_leakage_accuracy = accuracy_score(y_validation, no_leakage_validation_predictions)
no_leakage_f1 = f1_score(
    y_validation, no_leakage_validation_predictions, zero_division=0
)
print(
    "Leakage experiment (validation accuracy, churn F1):",
    f"with={leakage_accuracy:.3f}, {leakage_f1:.3f};",
    f"without={no_leakage_accuracy:.3f}, {no_leakage_f1:.3f}",
)

majority_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", DummyClassifier(strategy="most_frequent")),
    ]
)
majority_pipeline.fit(X_train, y_train)
majority_predictions = majority_pipeline.predict(X_validation)
majority_accuracy = accuracy_score(y_validation, majority_predictions)
majority_f1 = f1_score(y_validation, majority_predictions, zero_division=0)

logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)
logistic_pipeline.fit(X_train, y_train)
logistic_validation_predictions = logistic_pipeline.predict(X_validation)
logistic_accuracy = accuracy_score(y_validation, logistic_validation_predictions)
logistic_precision = precision_score(
    y_validation, logistic_validation_predictions, zero_division=0
)
logistic_recall = recall_score(
    y_validation, logistic_validation_predictions, zero_division=0
)
logistic_f1 = f1_score(
    y_validation, logistic_validation_predictions, zero_division=0
)

tree_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(random_state=42)),
    ]
)
tree_pipeline.fit(X_train, y_train)
tree_train_accuracy = accuracy_score(y_train, tree_pipeline.predict(X_train))
tree_validation_f1 = f1_score(
    y_validation, tree_pipeline.predict(X_validation), zero_division=0
)

forest_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
)
forest_pipeline.fit(X_train, y_train)
forest_train_accuracy = accuracy_score(y_train, forest_pipeline.predict(X_train))
forest_validation_f1 = f1_score(
    y_validation, forest_pipeline.predict(X_validation), zero_division=0
)

print(
    "Validation baseline accuracy/F1:",
    f"{majority_accuracy:.3f}/{majority_f1:.3f}",
)
print(
    "Validation logistic accuracy/precision/recall/F1:",
    f"{logistic_accuracy:.3f}/{logistic_precision:.3f}/"
    f"{logistic_recall:.3f}/{logistic_f1:.3f}",
)
print(
    "Tree train accuracy/validation F1:",
    f"{tree_train_accuracy:.3f}/{tree_validation_f1:.3f}",
)
print(
    "Random forest train accuracy/validation F1:",
    f"{forest_train_accuracy:.3f}/{forest_validation_f1:.3f}",
)

tree_depth_results = []
for max_depth in range(1, 11):
    depth_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=max_depth, random_state=42)),
        ]
    )
    depth_pipeline.fit(X_train, y_train)
    depth_train_accuracy = accuracy_score(y_train, depth_pipeline.predict(X_train))
    depth_validation_f1 = f1_score(
        y_validation, depth_pipeline.predict(X_validation), zero_division=0
    )
    tree_depth_results.append(
        (max_depth, depth_train_accuracy, depth_validation_f1)
    )
print("Decision tree depth sweep (depth, train accuracy, validation F1):")
for depth_result in tree_depth_results:
    print(
        f"{depth_result[0]:2d}: {depth_result[1]:.3f}, {depth_result[2]:.3f}"
    )

cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
logistic_search = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    ),
    param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cross_validation,
    n_jobs=1,
)
logistic_search.fit(X_train, y_train)

forest_search = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    ),
    param_grid={
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    },
    scoring="f1",
    cv=cross_validation,
    n_jobs=1,
)
forest_search.fit(X_train, y_train)

logistic_best_index = logistic_search.best_index_
forest_best_index = forest_search.best_index_
logistic_cv_mean = logistic_search.cv_results_["mean_test_score"][
    logistic_best_index
]
logistic_cv_std = logistic_search.cv_results_["std_test_score"][logistic_best_index]
forest_cv_mean = forest_search.cv_results_["mean_test_score"][forest_best_index]
forest_cv_std = forest_search.cv_results_["std_test_score"][forest_best_index]
forest_grid_combinations = len(forest_search.cv_results_["params"])
forest_model_fits = forest_grid_combinations * cross_validation.get_n_splits()
logistic_model_fits = (
    len(logistic_search.cv_results_["params"]) * cross_validation.get_n_splits()
)
print(
    "Logistic grid:",
    len(logistic_search.cv_results_["params"]),
    "combinations,",
    logistic_model_fits,
    "fits; best=",
    logistic_search.best_params_,
    f"mean F1={logistic_cv_mean:.3f}, std={logistic_cv_std:.3f}",
)
print(
    "Random forest grid:",
    forest_grid_combinations,
    "combinations,",
    forest_model_fits,
    "fits; best=",
    forest_search.best_params_,
    f"mean F1={forest_cv_mean:.3f}, std={forest_cv_std:.3f}",
)

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
logistic_validation_probabilities = logistic_search.best_estimator_.predict_proba(
    X_validation
)[:, 1]
forest_validation_probabilities = forest_search.best_estimator_.predict_proba(
    X_validation
)[:, 1]
logistic_threshold_results = []
forest_threshold_results = []

for threshold in thresholds:
    logistic_threshold_predictions = (
        logistic_validation_probabilities >= threshold
    ).astype(int)
    logistic_tn, logistic_fp, logistic_fn, logistic_tp = confusion_matrix(
        y_validation, logistic_threshold_predictions, labels=[0, 1]
    ).ravel()
    logistic_cost = 1200 * logistic_fn + 300 * logistic_fp
    logistic_threshold_results.append((threshold, logistic_cost))

    forest_threshold_predictions = (
        forest_validation_probabilities >= threshold
    ).astype(int)
    forest_tn, forest_fp, forest_fn, forest_tp = confusion_matrix(
        y_validation, forest_threshold_predictions, labels=[0, 1]
    ).ravel()
    forest_cost = 1200 * forest_fn + 300 * forest_fp
    forest_threshold_results.append((threshold, forest_cost))

logistic_best_threshold, logistic_validation_cost = min(
    logistic_threshold_results, key=lambda result: result[1]
)
forest_best_threshold, forest_validation_cost = min(
    forest_threshold_results, key=lambda result: result[1]
)
print(
    "Validation cost-optimal thresholds:",
    f"random forest={forest_best_threshold:.2f} (INR {forest_validation_cost:,});",
    f"logistic regression={logistic_best_threshold:.2f} "
    f"(INR {logistic_validation_cost:,})",
)

selected_model_name = (
    "random forest"
    if forest_validation_cost <= logistic_validation_cost
    else "logistic regression"
)
if selected_model_name == "random forest":
    selected_model = forest_search.best_estimator_
    selected_threshold = forest_best_threshold
else:
    selected_model = logistic_search.best_estimator_
    selected_threshold = logistic_best_threshold
print(
    "Selected model using validation cost:",
    selected_model_name,
    f"at threshold {selected_threshold:.2f}",
)

logistic_test_probabilities = logistic_search.best_estimator_.predict_proba(X_test)[
    :, 1
]
logistic_test_predictions = (
    logistic_test_probabilities >= logistic_best_threshold
).astype(int)
logistic_tn, logistic_fp, logistic_fn, logistic_tp = confusion_matrix(
    y_test, logistic_test_predictions, labels=[0, 1]
).ravel()
logistic_test_accuracy = accuracy_score(y_test, logistic_test_predictions)
logistic_test_precision = precision_score(
    y_test, logistic_test_predictions, zero_division=0
)
logistic_test_recall = recall_score(
    y_test, logistic_test_predictions, zero_division=0
)
logistic_test_f1 = f1_score(y_test, logistic_test_predictions, zero_division=0)
logistic_test_cost = 1200 * logistic_fn + 300 * logistic_fp

forest_test_probabilities = forest_search.best_estimator_.predict_proba(X_test)[:, 1]
forest_test_predictions = (forest_test_probabilities >= forest_best_threshold).astype(
    int
)
forest_tn, forest_fp, forest_fn, forest_tp = confusion_matrix(
    y_test, forest_test_predictions, labels=[0, 1]
).ravel()
forest_test_accuracy = accuracy_score(y_test, forest_test_predictions)
forest_test_precision = precision_score(
    y_test, forest_test_predictions, zero_division=0
)
forest_test_recall = recall_score(y_test, forest_test_predictions, zero_division=0)
forest_test_f1 = f1_score(y_test, forest_test_predictions, zero_division=0)
forest_test_cost = 1200 * forest_fn + 300 * forest_fp

test_churners = int(y_test.sum())
no_action_cost = 1200 * test_churners
offer_everyone_cost = 300 * (len(y_test) - test_churners)
print(
    "Split churners (train/validation/test):",
    int(y_train.sum()),
    int(y_validation.sum()),
    test_churners,
)
print(
    "Test random forest (TN/FP/FN/TP, accuracy, precision, recall, F1, cost):",
    f"{forest_tn}/{forest_fp}/{forest_fn}/{forest_tp}, "
    f"{forest_test_accuracy:.3f}, {forest_test_precision:.3f}, "
    f"{forest_test_recall:.3f}, "
    f"{forest_test_f1:.3f}, INR {forest_test_cost:,}",
)
print(
    "Test logistic regression (TN/FP/FN/TP, accuracy, precision, recall, F1, cost):",
    f"{logistic_tn}/{logistic_fp}/{logistic_fn}/{logistic_tp}, "
    f"{logistic_test_accuracy:.3f}, {logistic_test_precision:.3f}, "
    f"{logistic_test_recall:.3f}, "
    f"{logistic_test_f1:.3f}, INR {logistic_test_cost:,}",
)
print(
    "Test policy costs (no action, offer everybody):",
    f"INR {no_action_cost:,}, INR {offer_everyone_cost:,}",
)

best_forest = forest_search.best_estimator_
forest_feature_names = best_forest.named_steps[
    "preprocessor"
].get_feature_names_out()
forest_importances = best_forest.named_steps["model"].feature_importances_
forest_importance_order = np.argsort(forest_importances)[::-1][:5]
print("Best random forest top five feature importances:")
for importance_index in forest_importance_order:
    print(
        f"{forest_feature_names[importance_index]}: "
        f"{forest_importances[importance_index]:.3f}"
    )

best_logistic = logistic_search.best_estimator_
logistic_feature_names = best_logistic.named_steps[
    "preprocessor"
].get_feature_names_out()
logistic_coefficients = best_logistic.named_steps["model"].coef_[0]
for coefficient_feature in [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m",
]:
    coefficient_index = list(logistic_feature_names).index(coefficient_feature)
    print(
        f"Logistic coefficient {coefficient_feature}: "
        f"{logistic_coefficients[coefficient_index]:+.3f}"
    )

outputs_dir = Path("outputs")
outputs_dir.mkdir(parents=True, exist_ok=True)
model_path = outputs_dir / "churn_model.joblib"
threshold_path = outputs_dir / "churn_model_threshold.json"
threshold_path.write_text(
    json.dumps({"threshold": float(selected_threshold)}, indent=2),
    encoding="utf-8",
)
joblib.dump(selected_model, model_path)
reloaded_model = joblib.load(model_path)
reloaded_threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
original_selected_test_probabilities = selected_model.predict_proba(X_test)[:, 1]
original_selected_test_predictions = (
    original_selected_test_probabilities >= selected_threshold
).astype(int)
reloaded_test_probabilities = reloaded_model.predict_proba(X_test)[:, 1]
reloaded_test_predictions = (
    reloaded_test_probabilities >= reloaded_threshold
).astype(int)
predictions_reproduced = np.array_equal(
    original_selected_test_predictions, reloaded_test_predictions
)
if not predictions_reproduced:
    raise AssertionError("Reloaded model did not reproduce the original test predictions")

if selected_model_name == "random forest":
    selected_test_probabilities = forest_test_probabilities
else:
    selected_test_probabilities = logistic_test_probabilities
test_scores = pd.DataFrame(
    {
        "subscriber_id": test_subscriber_ids.to_numpy(),
        "churn_probability": selected_test_probabilities,
        "churned": y_test.to_numpy(),
    }
)
if (
    len(test_scores) != 480
    or list(test_scores.columns)
    != ["subscriber_id", "churn_probability", "churned"]
    or int(test_scores["churned"].sum()) != test_churners
):
    raise AssertionError(
        "Test scores must have the required 480 rows, columns, and observed labels"
    )
scores_path = outputs_dir / "test_scores.csv"
test_scores.to_csv(scores_path, index=False)

selected_test_cost = (
    forest_test_cost if selected_model_name == "random forest" else logistic_test_cost
)
selected_test_recall = (
    forest_test_recall
    if selected_model_name == "random forest"
    else logistic_test_recall
)
selected_test_f1 = (
    forest_test_f1 if selected_model_name == "random forest" else logistic_test_f1
)
if selected_test_cost > 0.60 * no_action_cost:
    raise AssertionError("Selected model's test cost exceeds 60% of no-action cost")
if selected_test_recall < 0.55:
    raise AssertionError("Selected model's test recall is below 0.55")
if selected_test_f1 < 0.50:
    raise AssertionError("Selected model's test F1 is below 0.50")

print(
    "Saved model:",
    model_path,
    "| saved test scores:",
    scores_path,
)
print("Reloaded model reproduces test predictions exactly:", predictions_reproduced)
print("Selected-model acceptance bars passed.")

