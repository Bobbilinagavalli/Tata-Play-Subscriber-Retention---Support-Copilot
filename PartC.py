from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data") / "clean"
OUTPUTS_DIR = Path("outputs")
SUBSCRIBERS_PATH = DATA_DIR / "subscribers.csv"
TEST_SCORES_PATH = OUTPUTS_DIR / "test_scores.csv"

subscribers = pd.read_csv(SUBSCRIBERS_PATH)
test_scores = pd.read_csv(TEST_SCORES_PATH)
if subscribers["subscriber_id"].duplicated().any():
    raise ValueError("Clean subscribers must have unique subscriber_id values")
if test_scores["subscriber_id"].duplicated().any():
    raise ValueError("Part B test scores must have unique subscriber_id values")

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
cluster_data = subscribers[cluster_features]
if cluster_data.isna().any().any():
    raise ValueError("K-means input columns contain missing values")

cluster_scaler = StandardScaler()
scaled_cluster_data = cluster_scaler.fit_transform(cluster_data)
kmeans_results = []
kmeans_models = {}
for cluster_count in range(2, 9):
    candidate_kmeans = KMeans(
        n_clusters=cluster_count,
        n_init=10,
        random_state=42,
    )
    candidate_labels = candidate_kmeans.fit_predict(scaled_cluster_data)
    candidate_silhouette = silhouette_score(scaled_cluster_data, candidate_labels)
    kmeans_models[cluster_count] = candidate_kmeans
    kmeans_results.append(
        {
            "K": cluster_count,
            "inertia": candidate_kmeans.inertia_,
            "silhouette": candidate_silhouette,
        }
    )
kmeans_results = pd.DataFrame(kmeans_results)
print("K-means results (all 2,400 subscribers):")
print(kmeans_results.to_string(index=False, formatters={
    "inertia": "{:.1f}".format,
    "silhouette": "{:.3f}".format,
}))

chosen_k = 4
kmeans = kmeans_models[chosen_k]
segment_ids = kmeans.labels_
segmented_subscribers = subscribers.copy()
segmented_subscribers["segment_id"] = segment_ids
segment_profile = (
    segmented_subscribers.groupby("segment_id")
    .agg(
        size=("subscriber_id", "size"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
)

profile_segment_ids = segment_profile.index.to_numpy(dtype=int)
premium_segment_id = int(
    profile_segment_ids[
        np.argmax(segment_profile["mean_monthly_recharge_inr"].to_numpy())
    ]
)
at_risk_segment_id = int(
    profile_segment_ids[np.argmax(segment_profile["churn_rate"].to_numpy())]
)
segment_name_by_id = {}
if premium_segment_id == at_risk_segment_id:
    segment_name_by_id[premium_segment_id] = "Premium At-Risk"
else:
    segment_name_by_id[premium_segment_id] = "Premium"
    segment_name_by_id[at_risk_segment_id] = "At-Risk"

remaining_segment_ids = [
    int(segment_id)
    for segment_id in segment_profile.index
    if int(segment_id) not in {premium_segment_id, at_risk_segment_id}
]
if remaining_segment_ids:
    mean_tenure_by_position = segment_profile["mean_tenure_months"].to_numpy(
        dtype=float
    )
    remaining_positions = [
        position
        for position, segment_id in enumerate(profile_segment_ids)
        if int(segment_id) in remaining_segment_ids
    ]
    established_position = max(
        remaining_positions,
        key=lambda position: mean_tenure_by_position[position],
    )
    established_segment_id = int(profile_segment_ids[established_position])
    segment_name_by_id[established_segment_id] = "Established Subscribers"
    remaining_segment_ids.remove(established_segment_id)
if remaining_segment_ids:
    segment_name_by_id[remaining_segment_ids[0]] = "Value Subscribers"

segment_action_by_name = {
    "Premium": "Protect value with proactive service and a loyalty benefit.",
    "At-Risk": "Prioritize a retention contact and resolve service or payment issues.",
    "Established Subscribers": "Reinforce loyalty and make renewal easy.",
    "Value Subscribers": "Offer a low-cost plan review or relevant add-on.",
    "Premium At-Risk": "Prioritize a high-touch retention contact and service recovery.",
}
segment_profile["segment_name"] = [
    segment_name_by_id[int(segment_id)] for segment_id in segment_profile.index
]
segment_profile["marker"] = [
    "Premium, At-Risk"
    if int(segment_id) == premium_segment_id == at_risk_segment_id
    else "Premium"
    if int(segment_id) == premium_segment_id
    else "At-Risk"
    if int(segment_id) == at_risk_segment_id
    else ""
    for segment_id in segment_profile.index
]
segment_profile["recommended_action"] = segment_profile["segment_name"].map(
    segment_action_by_name
)
print("\nChosen K=4 segment profile:")
print(
    segment_profile.reset_index().to_string(
        index=False,
        formatters={
            "mean_tenure_months": "{:.1f}".format,
            "mean_hours_watched_per_week": "{:.1f}".format,
            "mean_monthly_recharge_inr": "{:.2f}".format,
            "churn_rate": "{:.1%}".format,
        },
    )
)
print("Cluster numbers are arbitrary labels; they have no rank or order.")

segmented_subscribers["segment_name"] = segmented_subscribers["segment_id"].map(
    segment_name_by_id
)
segments_path = OUTPUTS_DIR / "segments.csv"
segment_output = segmented_subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]
if len(segment_output) != 2400:
    raise AssertionError("Segment output must contain all 2,400 subscribers")
segment_output.to_csv(segments_path, index=False)

new_subscriber = pd.DataFrame(
    [
        {
            "tenure_months": 4,
            "hours_watched_per_week": 15,
            "monthly_recharge_inr": 520,
        }
    ],
    columns=cluster_features,
)
new_subscriber_scaled = cluster_scaler.transform(new_subscriber)
centroid_distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_subscriber_scaled, axis=1
)
distance_table = pd.DataFrame(
    {
        "segment_id": np.arange(chosen_k),
        "segment_name": [
            segment_name_by_id[segment_id] for segment_id in range(chosen_k)
        ],
        "euclidean_distance": centroid_distances,
    }
).sort_values("euclidean_distance", kind="stable")
hand_assigned_segment_id = int(distance_table.iloc[0]["segment_id"])
predicted_segment_id = int(kmeans.predict(new_subscriber_scaled)[0])
if hand_assigned_segment_id != predicted_segment_id:
    raise AssertionError("Hand-computed nearest centroid differs from kmeans.predict")
print("\nNew-subscriber distances to every K=4 centroid:")
print(
    distance_table.to_string(
        index=False, formatters={"euclidean_distance": "{:.3f}".format}
    )
)
print(
    "Hand assignment:",
    segment_name_by_id[hand_assigned_segment_id],
    "| kmeans.predict agrees:",
    predicted_segment_id == hand_assigned_segment_id,
)

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
correlation_matrix = subscribers[correlation_features].corr()
print("\nEngagement feature correlation matrix:")
print(correlation_matrix.round(3).to_string())
high_correlation_pairs = []
correlation_values = correlation_matrix.to_numpy(dtype=float)
correlation_position = {
    feature: position for position, feature in enumerate(correlation_features)
}
for left_feature, right_feature in combinations(correlation_features, 2):
    correlation_value = correlation_values[
        correlation_position[left_feature], correlation_position[right_feature]
    ]
    if abs(correlation_value) > 0.9:
        high_correlation_pairs.append(
            (left_feature, right_feature, correlation_value)
        )
print("Pairs with absolute correlation above 0.9:")
for left_feature, right_feature, correlation_value in high_correlation_pairs:
    print(f"{left_feature} - {right_feature}: {correlation_value:.3f}")

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
regression_target = "next_cycle_recharge_inr"
retained_subscribers = subscribers.loc[subscribers["churned"].eq(0)].copy()
regression_data = retained_subscribers[regression_features + [regression_target]]
if regression_data.isna().any().any():
    raise ValueError("Retained-subscriber regression data contains missing values")

X_regression = regression_data[regression_features]
y_regression = regression_data[regression_target]
X_train, X_test, y_train, y_test = train_test_split(
    X_regression,
    y_regression,
    test_size=0.2,
    random_state=42,
)
if len(X_train) != 1508 or len(X_test) != 378:
    raise AssertionError("Expected 1,508 regression-train and 378 regression-test rows")

linear_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]
)
linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2",
)
linear_pipeline.fit(X_train, y_train)
linear_predictions = linear_pipeline.predict(X_test)
linear_test_r2 = r2_score(y_test, linear_predictions)
linear_test_mae = mean_absolute_error(y_test, linear_predictions)
linear_test_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
ridge_search = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ]
    ),
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
)
ridge_search.fit(X_train, y_train)
ridge_pipeline = ridge_search.best_estimator_
ridge_predictions = ridge_pipeline.predict(X_test)
ridge_test_r2 = r2_score(y_test, ridge_predictions)
ridge_test_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_test_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))

lasso_search = GridSearchCV(
    estimator=Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=10000)),
        ]
    ),
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
)
lasso_search.fit(X_train, y_train)
lasso_pipeline = lasso_search.best_estimator_
lasso_predictions = lasso_pipeline.predict(X_test)
lasso_test_r2 = r2_score(y_test, lasso_predictions)
lasso_test_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_test_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))

regression_results = pd.DataFrame(
    [
        {
            "model": "LinearRegression",
            "best_alpha": "N/A",
            "CV_R2": linear_cv_scores.mean(),
            "test_R2": linear_test_r2,
            "test_MAE": linear_test_mae,
            "test_RMSE": linear_test_rmse,
        },
        {
            "model": "Ridge",
            "best_alpha": ridge_search.best_params_["model__alpha"],
            "CV_R2": ridge_search.best_score_,
            "test_R2": ridge_test_r2,
            "test_MAE": ridge_test_mae,
            "test_RMSE": ridge_test_rmse,
        },
        {
            "model": "Lasso",
            "best_alpha": lasso_search.best_params_["model__alpha"],
            "CV_R2": lasso_search.best_score_,
            "test_R2": lasso_test_r2,
            "test_MAE": lasso_test_mae,
            "test_RMSE": lasso_test_rmse,
        },
    ]
)
print(
    "\nNext-cycle recharge regression (stayers only; train/test rows):",
    len(X_train),
    len(X_test),
)
print(
    regression_results.to_string(
        index=False,
        formatters={
            "CV_R2": "{:.4f}".format,
            "test_R2": "{:.4f}".format,
            "test_MAE": "{:.2f}".format,
            "test_RMSE": "{:.2f}".format,
        },
    )
)

lasso_coefficients = lasso_pipeline.named_steps["model"].coef_
zero_lasso_features = [
    feature
    for feature, coefficient in zip(regression_features, lasso_coefficients)
    if coefficient == 0
]
print("Lasso coefficients exactly zero:", zero_lasso_features)

linear_stability_coefficients = []
ridge_stability_coefficients = []
watched_hours_index = regression_features.index("hours_watched_per_week")
for random_state in range(5):
    X_subsample = X_train.sample(frac=0.8, random_state=random_state)
    y_subsample = y_train.loc[X_subsample.index]

    linear_subsample_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    linear_subsample_pipeline.fit(X_subsample, y_subsample)
    linear_stability_coefficients.append(
        linear_subsample_pipeline.named_steps["model"].coef_[watched_hours_index]
    )

    ridge_subsample_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=30)),
        ]
    )
    ridge_subsample_pipeline.fit(X_subsample, y_subsample)
    ridge_stability_coefficients.append(
        ridge_subsample_pipeline.named_steps["model"].coef_[watched_hours_index]
    )

linear_coefficient_std = np.std(linear_stability_coefficients, ddof=0)
ridge_coefficient_std = np.std(ridge_stability_coefficients, ddof=0)
print(
    "Population SD of standardized hours_watched_per_week coefficient "
    "(five 80% training subsamples):",
    f"LinearRegression={linear_coefficient_std:.3f}; Ridge(alpha=30)="
    f"{ridge_coefficient_std:.3f}",
)

test_subscribers = test_scores[["subscriber_id", "churn_probability"]].merge(
    subscribers[
        ["subscriber_id"] + regression_features + ["churned"]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)
if test_subscribers["churned"].isna().any():
    raise ValueError("Part B test scores include unknown subscriber IDs")
test_subscribers = test_subscribers.merge(
    segment_output,
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)
if test_subscribers["segment_name"].isna().any():
    raise ValueError("Some Part B test subscribers have no segment assignment")

predicted_next_recharges = np.asarray(
    ridge_pipeline.predict(test_subscribers[regression_features]),
    dtype=float,
).reshape(-1)
test_subscribers["predicted_next_recharge_inr"] = pd.Series(
    predicted_next_recharges,
    index=test_subscribers.index,
)
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)
retention_priority = test_subscribers.sort_values(
    ["revenue_at_risk_inr", "subscriber_id"],
    ascending=[False, True],
    kind="stable",
).head(15)[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
].copy()
if len(retention_priority) != 15:
    raise AssertionError("Retention priority output must contain 15 subscribers")
priority_churners = int(retention_priority["churned"].sum())
if priority_churners < 9:
    raise AssertionError(
        f"Only {priority_churners} of the top 15 actually churned; expected at least 9"
    )

priority_path = OUTPUTS_DIR / "retention_priority.csv"
retention_priority.to_csv(priority_path, index=False)
print("\nTop-15 retention priority list:")
print(retention_priority.to_string(index=False))
print(
    "Top-15 revenue at risk:",
    f"INR {retention_priority['revenue_at_risk_inr'].sum():,.2f}",
    "| actually churned:",
    f"{priority_churners}/15",
)
print("Saved:", segments_path, "and", priority_path)
