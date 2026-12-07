import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

import rag
from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table
from llm_client import prompt_to_llm


DATABASE_PATH = Path("data") / "tataplay.db"
OUTPUTS_DIR = Path("outputs")
POLICY_DIR = Path("data") / "policies"
MODEL = joblib.load(OUTPUTS_DIR / "churn_model.joblib")
PRIORITY_TABLE = pd.read_csv(OUTPUTS_DIR / "retention_priority.csv")
SEGMENT_TABLE = pd.read_csv(OUTPUTS_DIR / "segments.csv")
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class RetentionBrief(BaseModel):
    """Validated retention recommendation and its supporting policy source."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def expected_retention_action(risk_band, tenure_months, failed_recharges):
    """Return the action required by the retention policy for the supplied facts."""
    if risk_band == "High" and failed_recharges >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def validate_brief_consistency(
    brief,
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
):
    """Return a validation message when the generated brief contradicts its facts."""
    if brief.subscriber_id != subscriber_id:
        return "subscriber_id does not match the supplied facts"
    if brief.risk_band != risk_band:
        return "risk_band does not match the supplied facts"
    policy_names = {path.name for path in POLICY_DIR.glob("*.txt")}
    if brief.policy_source not in policy_names:
        return "policy_source is not a real policy filename"
    if brief.policy_source != "retention_offers_policy.txt":
        return "policy_source must be retention_offers_policy.txt"
    expected_action = expected_retention_action(
        risk_band, tenure_months, failed_recharges
    )
    if brief.recommended_action != expected_action:
        return "recommended_action does not follow the retention policy rule"
    return ""


def build_brief(subscriber_id):
    """Build and validate a policy-grounded retention brief for one subscriber."""
    matches = PRIORITY_TABLE.loc[
        PRIORITY_TABLE["subscriber_id"].eq(subscriber_id)
    ]
    if len(matches) != 1:
        raise ValueError(f"{subscriber_id} must appear once in the priority list")
    churn_probability = float(matches.iloc[0]["churn_probability"])
    risk_band = (
        "High"
        if churn_probability >= 0.40
        else "Medium"
        if churn_probability >= 0.20
        else "Low"
    )

    with sqlite3.connect(DATABASE_PATH) as connection:
        sql_facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE
                    WHEN r.status = 'failed'
                        AND DATE(r.recharge_date) >= '2025-10-01'
                        AND DATE(r.recharge_date) <= '2026-03-31'
                    THEN 1 ELSE 0
                END), 0) AS n_failed_6m
            FROM subscribers AS s
            LEFT JOIN recharges AS r
                ON r.subscriber_id = s.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.rowid
            """,
            connection,
            params=[subscriber_id],
        )
        if len(sql_facts) != 1:
            raise ValueError(f"Subscriber {subscriber_id} was not found in SQLite")
        tenure_months = int(sql_facts.iloc[0]["tenure_months"])
        failed_recharges = int(sql_facts.iloc[0]["n_failed_6m"])
        feature_row = build_feature_table(connection, subscriber_id)

    feature_row = feature_row.replace({None: np.nan})
    if len(feature_row) != 1:
        raise ValueError(f"Feature builder did not return one row for {subscriber_id}")
    if int(feature_row.iloc[0]["tenure_months"]) != tenure_months:
        raise AssertionError("SQL tenure query disagrees with the feature builder")
    if int(feature_row.iloc[0]["n_failed_6m"]) != failed_recharges:
        raise AssertionError("SQL failed-recharge query disagrees with the feature builder")

    rescored_probability = float(
        MODEL.predict_proba(feature_row[MODEL_FEATURES])[0, 1]
    )
    if round(rescored_probability, 4) != round(churn_probability, 4):
        raise AssertionError(
            f"Saved model score {rescored_probability:.8f} disagrees with "
            f"priority score {churn_probability:.8f} for {subscriber_id}"
        )

    segment_matches = SEGMENT_TABLE.loc[
        SEGMENT_TABLE["subscriber_id"].eq(subscriber_id), "segment_name"
    ]
    if len(segment_matches) != 1:
        raise ValueError(f"{subscriber_id} must have one segment assignment")
    segment_name = str(segment_matches.iloc[0])

    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {failed_recharges} failed recharges"
    )
    policy_chunks = rag.retrieve(retrieval_query, k=3)
    policy_context = rag.format_context(policy_chunks)
    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {failed_recharges}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "RETENTION BRIEF\nReply with one JSON object only. Use only the "
                "policy context and follow its retention rules.\n{format_instructions}",
            ),
            ("human", "{facts_and_policy}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    brief_chain = prompt | prompt_to_llm | parser
    retry_chain = RunnableLambda(prompt_to_llm) | parser
    prompt_value = prompt.invoke({"facts_and_policy": user_message})
    retry_messages = prompt_value.to_messages()
    attempt = 1
    validation_error = ""
    raw_reply = ""

    try:
        brief = brief_chain.invoke({"facts_and_policy": user_message})
    except OutputParserException as parse_error:
        raw_reply = parse_error.llm_output or ""
        validation_error = str(parse_error)
        brief = None
    else:
        validation_error = validate_brief_consistency(
            brief,
            subscriber_id,
            risk_band,
            tenure_months,
            failed_recharges,
        )
        if validation_error:
            raw_reply = brief.model_dump_json()
            brief = None

    while brief is None and attempt < 3:
        retry_messages.extend(
            [
                AIMessage(content=raw_reply),
                HumanMessage(content=f"VALIDATION ERROR: {validation_error}"),
            ]
        )
        attempt += 1
        try:
            brief = retry_chain.invoke(ChatPromptValue(messages=retry_messages))
        except OutputParserException as parse_error:
            raw_reply = parse_error.llm_output or ""
            validation_error = str(parse_error)
            brief = None
        else:
            validation_error = validate_brief_consistency(
                brief,
                subscriber_id,
                risk_band,
                tenure_months,
                failed_recharges,
            )
            if validation_error:
                raw_reply = brief.model_dump_json()
                brief = None

    if brief is None:
        raise RuntimeError(
            f"Could not validate retention brief for {subscriber_id} after retries: "
            f"{validation_error}"
        )
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": churn_probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment": segment_name,
        "attempts": attempt,
        "brief": brief,
    }


def run_copilot():
    """Generate JSONL retention briefs for all subscribers in the priority list."""
    rag.build_collection(size=400, overlap=60)
    output_path = OUTPUTS_DIR / "retention_briefs.jsonl"
    results = []
    with output_path.open("w", encoding="utf-8") as output_file:
        for subscriber_id in PRIORITY_TABLE["subscriber_id"].tolist():
            result = build_brief(subscriber_id)
            results.append(result)
            output_file.write(
                json.dumps(
                    {
                        "subscriber_id": result["subscriber_id"],
                        "churn_probability": result["churn_probability"],
                        "risk_band": result["risk_band"],
                        "tenure_months": result["tenure_months"],
                        "failed_recharges_6m": result["failed_recharges_6m"],
                        "segment": result["segment"],
                        "attempts": result["attempts"],
                        "brief": result["brief"].model_dump(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    risk_band_counts = Counter(result["risk_band"] for result in results)
    action_counts = Counter(
        result["brief"].recommended_action for result in results
    )
    if len(results) != 15:
        raise AssertionError("Expected 15 validated retention briefs")
    if any(
        result["brief"].policy_source != "retention_offers_policy.txt"
        for result in results
    ):
        raise AssertionError("Every brief must cite the retention offers policy")
    print("\nRetention Copilot:")
    print(f"Valid, consistent briefs: {len(results)}")
    print("Risk band counts:", dict(risk_band_counts))
    print("Recommended action counts:", dict(action_counts))
    print("Saved:", output_path)
    return results


if __name__ == "__main__":
    run_copilot()
