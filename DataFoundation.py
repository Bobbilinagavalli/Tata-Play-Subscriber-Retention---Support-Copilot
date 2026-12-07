from pathlib import Path
import sqlite3

import pandas as pd


def audit_table(name, dataframe):
    print(f"\n{name} raw table")
    print("Shape:", dataframe.shape)
    print("Data types:\n", dataframe.dtypes.to_string())

    missing = pd.DataFrame({
        "missing_count": dataframe.isna().sum(),
        "missing_percent": (dataframe.isna().mean() * 100).round(2),
    })
    print("Missing values:\n", missing.to_string())


Subscribers = pd.read_csv(Path("data") / "raw" / "subscribers.csv")
recharges = pd.read_csv(Path("data") / "raw" / "recharges.csv")
plans = pd.read_csv(Path("data") / "raw" / "plans.csv")

# Audit the raw tables before changing them.
audit_table("Subscribers", Subscribers)
audit_table("Recharges", recharges)

raw_amount_numeric = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("\nRaw data checks")
print("Subscriber duplicate rows:", Subscribers.duplicated().sum())
print("Distinct subscriber IDs:", Subscribers["subscriber_id"].nunique())
print("Blank ages:", Subscribers["age"].isna().sum())
print(
    "Ages outside 10-100:",
    ((Subscribers["age"] < 10) | (Subscribers["age"] > 100)).sum(),
)
print("Blank payment modes:", Subscribers["payment_mode"].isna().sum())
print("Distinct raw city spellings:", Subscribers["city"].nunique())
print("Distinct raw auto_renew spellings:", Subscribers["auto_renew"].nunique())
print(
    "Blank next_cycle_recharge_inr:",
    Subscribers["next_cycle_recharge_inr"].isna().sum(),
)
print("Recharge duplicate rows:", recharges.duplicated().sum())
print("Distinct recharge IDs:", recharges["recharge_id"].nunique())
print(
    "Non-numeric raw recharge amounts:",
    int((recharges["amount_inr"].notna() & raw_amount_numeric.isna()).sum()),
)
print("Distinct raw status spellings:", recharges["status"].nunique())
print(
    "Recharge rows with unknown subscriber IDs:",
    int((~recharges["subscriber_id"].isin(Subscribers["subscriber_id"])).sum()),
)

# Clean subscribers.
subscriber_duplicates = int(Subscribers.duplicated().sum())
Subscribers = Subscribers.drop_duplicates().copy()
print("\nSubscriber duplicate rows removed:", subscriber_duplicates)

original_city = Subscribers["city"].copy()
normalized_city = original_city.str.strip().str.lower()
city_aliases = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
}
Subscribers["city"] = (
    normalized_city.map(city_aliases).fillna(normalized_city).str.title()
)
print(
    "City values changed:",
    int((original_city.notna() & original_city.ne(Subscribers["city"])).sum()),
)
print("City counts:\n", Subscribers["city"].value_counts().to_string())

original_renew = Subscribers["auto_renew"].copy()
normalized_renew = original_renew.str.strip().str.lower()
normalized_renew = normalized_renew.replace({"y": "yes", "n": "no"})
Subscribers["auto_renew"] = normalized_renew.str.title()
print(
    "auto_renew values changed:",
    int((original_renew.notna() & original_renew.ne(Subscribers["auto_renew"])).sum()),
)
print("auto_renew counts:\n", Subscribers["auto_renew"].value_counts().to_string())

invalid_age = Subscribers["age"].notna() & ~Subscribers["age"].between(10, 100)
print("Out-of-range ages set to missing:", int(invalid_age.sum()))
Subscribers.loc[invalid_age, "age"] = None
print("Missing ages after cleaning:", int(Subscribers["age"].isna().sum()))
print("Missing payment modes after cleaning:", int(Subscribers["payment_mode"].isna().sum()))

churned_count = int(Subscribers["churned"].eq(1).sum())
churn_rate = churned_count / Subscribers["churned"].count() * 100
print("Churned subscribers:", churned_count, f"({churn_rate:.2f}%)")

# Clean recharges.
recharge_duplicates = int(recharges.duplicated().sum())
recharges = recharges.drop_duplicates().copy()
print("\nRecharge duplicate rows removed:", recharge_duplicates)

unknown_subscriber = ~recharges["subscriber_id"].isin(Subscribers["subscriber_id"])
unknown_subscriber_count = int(unknown_subscriber.sum())
recharges = recharges.loc[~unknown_subscriber].copy()
print("Rows with unknown subscribers removed:", unknown_subscriber_count)
print("Recharge rows remaining:", len(recharges))

original_status = recharges["status"].copy()
recharges["status"] = recharges["status"].str.lower()
status_changed = int(
    (original_status.notna() & original_status.ne(recharges["status"])).sum()
)
print("Status values changed:", status_changed)
print("Status counts:\n", recharges["status"].value_counts().to_string())

# Rebuild invalid text amounts from the subscriber's monthly recharge amount.
monthly_map = pd.to_numeric(
    Subscribers.set_index("subscriber_id")["monthly_recharge_inr"],
    errors="coerce",
)
original_amount = recharges["amount_inr"]
numeric_amount = pd.to_numeric(original_amount, errors="coerce")
fallback_amount = recharges["subscriber_id"].map(monthly_map)
invalid_amount = original_amount.notna() & numeric_amount.isna()
unrebuildable_amount = invalid_amount & fallback_amount.isna()
if unrebuildable_amount.any():
    raise ValueError(
        f"Cannot rebuild {int(unrebuildable_amount.sum())} invalid recharge amounts"
    )
rebuilt_count = int(invalid_amount.sum())
recharges["amount_inr"] = numeric_amount
recharges.loc[invalid_amount, "amount_inr"] = fallback_amount.loc[invalid_amount]
print("Amounts rebuilt:", rebuilt_count)

original_date = recharges["recharge_date"]
recharges["recharge_date"] = pd.to_datetime(
    original_date, errors="coerce"
)
date_failures = int((original_date.notna() & recharges["recharge_date"].isna()).sum())
print("Nonblank recharge dates that failed parsing:", date_failures)

successful_total = recharges.loc[
    recharges["status"].eq("success"), "amount_inr"
].sum()
print("Total successful recharge amount INR:", int(successful_total))

# Save all three cleaned tables.
output_dir = Path("data") / "clean"
output_dir.mkdir(parents=True, exist_ok=True)

Subscribers.to_csv(output_dir / "subscribers.csv", index=False)
recharges.to_csv(output_dir / "recharges.csv", index=False)
plans.to_csv(output_dir / "plans.csv", index=False)

print("Cleaned tables saved in data\\clean")

# Store the clean tables in SQLite, then execute each saved analysis query.
database_path = Path("data") / "tataplay.db"
with sqlite3.connect(database_path) as connection:
    Subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
    recharges.to_sql("recharges", connection, if_exists="replace", index=False)
    plans.to_sql("plans", connection, if_exists="replace", index=False)

    query_text = (Path("sql") / "queries.sql").read_text(encoding="utf-8")
    queries = [statement.strip() for statement in query_text.split(";") if statement.strip()]
    if len(queries) != 4:
        raise ValueError(f"Expected four SQL queries, found {len(queries)}")

    results = [
        pd.read_sql_query(query, connection)
        for query in queries
    ]

    print("\nQ1 - Revenue by plan")
    print(results[0].to_string(index=False))

    print("\nQ1 - Pandas groupby confirmation (Premium)")
    successful = recharges.loc[recharges["status"].eq("success")]
    pandas_q1 = (
        successful.merge(Subscribers[["subscriber_id", "plan_id"]], on="subscriber_id")
        .merge(plans[["plan_id", "plan_name"]], on="plan_id")
        .groupby("plan_name")["amount_inr"]
        .agg(revenue_inr="sum", average_inr="mean")
    )
    premium_sql = results[0].set_index("plan_name")
    premium_pandas = pandas_q1
    sql_revenue = premium_sql.at["Premium", "total_revenue_inr"]
    sql_average = premium_sql.at["Premium", "average_recharge_inr"]
    pandas_revenue = premium_pandas.at["Premium", "revenue_inr"]
    pandas_average = premium_pandas.at["Premium", "average_inr"]
    if (
        int(float(str(sql_revenue))) != int(float(str(pandas_revenue)))
        or round(float(str(sql_average)), 2) != round(float(str(pandas_average)), 2)
    ):
        raise AssertionError("Pandas groupby does not match the Premium SQL result")
    print(
        f"Premium: revenue INR {int(float(str(pandas_revenue)))}, "
        f"average INR {float(str(pandas_average)):.2f}"
    )

    print("\nQ2 - Subscribers with no successful recharge")
    print(
        f"Total: {len(results[1])}; tenure_months = 0: "
        f"{int(float(str(results[1]['tenure_months'].eq(0).sum())))}"
    )

    print("\nQ3 - Rank-1 subscriber count by city")
    rank_one_counts = (
        results[2].loc[results[2]["rank"] == 1]
        .groupby("city")["subscriber_id"]
        .nunique()
    )
    print(rank_one_counts.to_string())
    row_number_one_counts = (
        results[2].loc[results[2]["row_number"] == 1]
        .groupby("city")["subscriber_id"]
        .nunique()
    )
    print("ROW_NUMBER() = 1 per city:\n", row_number_one_counts.to_string())
    print("Kolkata first four rows:")
    print(
        results[2].loc[results[2]["city"].eq("Kolkata")].head(4).to_string(index=False)
    )

    print("\nQ4 - TP00010 successful recharges and running total")
    print(results[3].to_string(index=False))
