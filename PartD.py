import json
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm
import rag
from llm_client import prompt_to_llm


DATA_DIR = Path("data")
OUTPUTS_DIR = Path("outputs")
TICKETS_PATH = DATA_DIR / "raw" / "tickets.csv"
EXAMPLES_PATH = DATA_DIR / "raw" / "few_shot_examples.csv"
POLICY_EVAL_PATH = DATA_DIR / "raw" / "policy_eval.csv"


class TicketRecord(BaseModel):
    """Validated structured fields extracted from a support ticket."""

    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_ticket_classifier(system_prompt, tickets):
    """Run a system prompt over ticket text and return its label strings."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{ticket_text}"),
        ]
    )
    chain = prompt | prompt_to_llm | StrOutputParser()
    return [
        chain.invoke({"ticket_text": ticket_text})
        for ticket_text in tickets["text"].tolist()
    ]


def normalized_text(text):
    """Lowercase text and collapse whitespace for expected-fact comparisons."""
    return " ".join(str(text).lower().split())


def print_validation_details(label, error):
    """Print the Pydantic field and error type for a validation failure."""
    details = [
        (item["loc"][0], item["type"])
        for item in error.errors()
    ]
    print(f"{label}: {details}")


tickets = pd.read_csv(TICKETS_PATH)
readable_tickets = tickets.loc[tickets["text"].ne("...")].reset_index(drop=True)
if len(tickets) != 150 or len(readable_tickets) != 146:
    raise AssertionError("Expected 150 tickets, including four unreadable rows")

print("LLM client demonstrations:")
mock_llm.reset()
unauthorized_response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]},
)
wrong_url_response = mock_llm.post(
    mock_llm.URL + "/wrong",
    headers={
        "Authorization": "Bearer mock",
        "Content-Type": "application/json",
    },
    json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]},
)
print("Missing authorization / wrong URL status:", unauthorized_response.status_code, wrong_url_response.status_code)

mock_llm.reset()
length_response = mock_llm.post(
    mock_llm.URL,
    headers={
        "Authorization": "Bearer mock",
        "Content-Type": "application/json",
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is my name?"}],
        "temperature": 0.0,
        "max_tokens": 3,
    },
)
print(
    "Three-token response finish_reason:",
    length_response.json()["choices"][0]["finish_reason"],
)
mock_llm.reset()
with warnings.catch_warnings(record=True) as length_warnings:
    warnings.simplefilter("always")
    llm_client.call_llm(
        [{"role": "user", "content": "What is my name?"}],
        max_tokens=3,
    )
print("Client noted truncation:", bool(length_warnings))

mock_llm.reset()
alone_answer = llm_client.call_llm(
    [{"role": "user", "content": "What is my name?"}]
)
history_answer = llm_client.call_llm(
    [
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ]
)
print("Model memory demonstration:", alone_answer, "|", history_answer)

mock_llm.reset()
llm_client.RATE_LIMIT_RECOVERED = 0
for _ in range(30):
    llm_client.call_llm([{"role": "user", "content": "Hello."}])
print(
    "Thirty calls recovered rate limits / total mock post calls:",
    llm_client.RATE_LIMIT_RECOVERED,
    mock_llm._state["calls"],
)

few_shot_examples = pd.read_csv(EXAMPLES_PATH)
example_text = "\n\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}"
    for row in few_shot_examples.itertuples(index=False)
)
weak_system_prompt = "TICKET CLASSIFIER. Classify the ticket."
strong_system_prompt = (
    "TICKET CLASSIFIER\n"
    "You are a support-ticket classification assistant.\n"
    "Classify the ticket using exactly one of these four labels: "
    "billing, signal, plan_change, cancellation.\n"
    "Respond with only the label. Do not create new labels."
)
few_shot_system_prompt = f"{strong_system_prompt}\n\nExamples:\n{example_text}"

print("\nFew-shot classification:")
llm_client.RATE_LIMIT_RECOVERED = 0
mock_llm.reset()
weak_outputs = run_ticket_classifier(weak_system_prompt, readable_tickets)
weak_rate_limits = llm_client.RATE_LIMIT_RECOVERED
llm_client.RATE_LIMIT_RECOVERED = 0
mock_llm.reset()
zero_shot_outputs = run_ticket_classifier(strong_system_prompt, readable_tickets)
zero_shot_rate_limits = llm_client.RATE_LIMIT_RECOVERED
llm_client.RATE_LIMIT_RECOVERED = 0
mock_llm.reset()
few_shot_outputs = run_ticket_classifier(few_shot_system_prompt, readable_tickets)
few_shot_rate_limits = llm_client.RATE_LIMIT_RECOVERED

valid_labels = set(mock_llm.LABELS)
classification_metrics = []
for prompt_name, outputs, recovered in [
    ("weak", weak_outputs, weak_rate_limits),
    ("zero-shot", zero_shot_outputs, zero_shot_rate_limits),
    ("few-shot", few_shot_outputs, few_shot_rate_limits),
]:
    valid_count = sum(output in valid_labels for output in outputs)
    correct_count = sum(
        output == truth
        for output, truth in zip(outputs, readable_tickets["true_category"])
    )
    accuracy = correct_count / len(readable_tickets)
    classification_metrics.append((prompt_name, valid_count, correct_count, accuracy))
    print(
        f"{prompt_name}: {valid_count}/146 valid, "
        f"{correct_count}/146 correct ({accuracy:.2%}), "
        f"{recovered} rate limits recovered"
    )

wrong_few_shot = readable_tickets.loc[
    pd.Series(few_shot_outputs).to_numpy()
    != readable_tickets["true_category"].to_numpy()
].copy()
wrong_few_shot["few_shot"] = [
    output
    for output, truth in zip(few_shot_outputs, readable_tickets["true_category"])
    if output != truth
]
print("Few-shot misclassifications:")
print(wrong_few_shot[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))

ticket_classification = readable_tickets[["ticket_id", "true_category"]].copy()
ticket_classification["zero_shot"] = zero_shot_outputs
ticket_classification["few_shot"] = few_shot_outputs
ticket_classification_path = OUTPUTS_DIR / "ticket_classification.csv"
ticket_classification.to_csv(ticket_classification_path, index=False)

print("\nPydantic validation demonstrations:")
converted_record = TicketRecord.model_validate(
    {
        "subscriber_id": None,
        "category": "billing",
        "urgency": "3",
        "wants_refund": False,
    }
)
print("String urgency converted to:", converted_record.urgency, type(converted_record.urgency).__name__)
for demo_label, demo_record in [
    (
        "urgency=9",
        {
            "subscriber_id": None,
            "category": "billing",
            "urgency": 9,
            "wants_refund": False,
        },
    ),
    (
        'category="refund"',
        {
            "subscriber_id": None,
            "category": "refund",
            "urgency": 3,
            "wants_refund": False,
        },
    ),
]:
    try:
        TicketRecord.model_validate(demo_record)
    except ValidationError as validation_error:
        print_validation_details(demo_label, validation_error)
    else:
        raise AssertionError(f"{demo_label} should have failed validation")

ticket_parser = PydanticOutputParser(pydantic_object=TicketRecord)
extraction_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "TICKET EXTRACTOR\nExtract the subscriber ID, one category, urgency, "
            "and refund intent. Follow this schema:\n{format_instructions}",
        ),
        ("human", "{ticket_text}"),
    ]
).partial(format_instructions=ticket_parser.get_format_instructions())
extraction_chain = extraction_prompt | prompt_to_llm | ticket_parser
extraction_retry_chain = RunnableLambda(prompt_to_llm) | ticket_parser

print("\nStructured extraction:")
mock_llm.reset()
llm_client.RATE_LIMIT_RECOVERED = 0
extraction_jsonl_path = OUTPUTS_DIR / "ticket_extractions.jsonl"
extraction_counts = {"valid_first_attempt": 0, "valid_after_retry": 0, "manual_review": 0}
first_attempt_failure_kinds = {"invalid_json": 0, "schema_error": 0}
invalid_json_failure_kinds = Counter()
schema_error_fields = Counter()
valid_extraction_records = []
with extraction_jsonl_path.open("w", encoding="utf-8") as extraction_file:
    for ticket in tickets.itertuples(index=False):
        ticket_text = str(ticket.text)
        prompt_value = extraction_prompt.invoke({"ticket_text": ticket_text})
        retry_messages = prompt_value.to_messages()
        attempt = 1
        raw_reply = ""
        validation_error_text = ""
        try:
            record = extraction_chain.invoke({"ticket_text": ticket_text})
        except OutputParserException as parse_error:
            raw_reply = parse_error.llm_output or ""
            validation_error_text = str(parse_error)
            try:
                parsed_reply = json.loads(raw_reply)
            except json.JSONDecodeError:
                first_attempt_failure_kinds["invalid_json"] += 1
                failure_kind = (
                    "unreadable ticket"
                    if ticket_text.strip() in {"", "..."}
                    else "chatty prose"
                )
                invalid_json_failure_kinds[failure_kind] += 1
            else:
                first_attempt_failure_kinds["schema_error"] += 1
                try:
                    TicketRecord.model_validate(parsed_reply)
                except ValidationError as schema_error:
                    for detail in schema_error.errors():
                        schema_error_fields[str(detail["loc"][0])] += 1
            record = None
        else:
            extraction_counts["valid_first_attempt"] += 1

        while record is None and attempt < 3:
            retry_messages.extend(
                [
                    AIMessage(content=raw_reply),
                    HumanMessage(content=f"VALIDATION ERROR: {validation_error_text}"),
                ]
            )
            attempt += 1
            try:
                record = extraction_retry_chain.invoke(
                    ChatPromptValue(messages=retry_messages)
                )
            except OutputParserException as parse_error:
                raw_reply = parse_error.llm_output or ""
                validation_error_text = str(parse_error)
                record = None

        if record is None:
            status = "manual_review"
            extraction_counts["manual_review"] += 1
            record_json = None
        else:
            status = "valid"
            if attempt > 1:
                extraction_counts["valid_after_retry"] += 1
            record_json = json.loads(record.model_dump_json())
            valid_extraction_records.append(record)

        extraction_file.write(
            json.dumps(
                {
                    "ticket_id": ticket.ticket_id,
                    "status": status,
                    "attempts": attempt,
                    "record": record_json,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

print("Extraction outcomes:", extraction_counts)
print("First-attempt failure kinds:", first_attempt_failure_kinds)
print("Invalid JSON breakdown:", dict(invalid_json_failure_kinds))
print("Schema failure fields:", dict(schema_error_fields))
print("Extraction rate limits recovered:", llm_client.RATE_LIMIT_RECOVERED)
print(
    "Valid records with wants_refund / null subscriber_id:",
    sum(record.wants_refund for record in valid_extraction_records),
    sum(record.subscriber_id is None for record in valid_extraction_records),
)

print("\nPolicy retrieval evaluation:")
policy_collection = rag.build_collection(size=400, overlap=60)
chunk_metadata = policy_collection.get(include=["metadatas"])["metadatas"]
if chunk_metadata is None:
    raise ValueError("Chroma did not return policy chunk metadata")
chunks_by_policy = Counter(
    metadata["source"] for metadata in chunk_metadata if metadata is not None
)
print("400/60 chunks by policy:", dict(sorted(chunks_by_policy.items())))
policy_evaluation = pd.read_csv(POLICY_EVAL_PATH).fillna("")
policy_paths = sorted(rag.POLICY_DIR.glob("*.txt"))
policy_names = [path.name for path in policy_paths]
policy_text_by_name = {
    path.name: path.read_text(encoding="utf-8") for path in policy_paths
}
policy_retrieval_rows = []
answerable_top1_similarities = []
unanswerable_top1_similarities = []
retrieval_accuracies = {"hit_at_3": 0, "top_1": 0, "answerable": 0}
keyword_top1_correct = 0

for question_row in policy_evaluation.itertuples(index=False):
    question = str(question_row.question)
    expected_file = str(question_row.expected_file)
    retrieved = rag.retrieve(question, k=3)
    top1_source = retrieved[0]["source"] if retrieved else ""
    top1_similarity = retrieved[0]["similarity"] if retrieved else float("nan")
    hit_at_3 = bool(
        expected_file
        and any(result["source"] == expected_file for result in retrieved)
    )
    if expected_file:
        retrieval_accuracies["answerable"] += 1
        retrieval_accuracies["hit_at_3"] += int(hit_at_3)
        retrieval_accuracies["top_1"] += int(top1_source == expected_file)
        answerable_top1_similarities.append(top1_similarity)
    else:
        unanswerable_top1_similarities.append(top1_similarity)

    question_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    keyword_scores = {
        name: len(
            question_words
            & (set(re.findall(r"[a-z]+", policy_text_by_name[name].lower())) - mock_llm.STOP)
        )
        for name in policy_names
    }
    keyword_choice = max(policy_names, key=lambda name: keyword_scores[name])
    if expected_file and keyword_choice == expected_file:
        keyword_top1_correct += 1

    policy_retrieval_rows.append(
        {
            "question": question,
            "expected_file": expected_file,
            "retrieved": retrieved,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "keyword_choice": keyword_choice,
        }
    )

lowest_answerable_similarity = min(answerable_top1_similarities)
highest_unanswerable_similarity = max(unanswerable_top1_similarities)
rag.SIMILARITY_THRESHOLD = (
    lowest_answerable_similarity + highest_unanswerable_similarity
) / 2
similarity_margin = lowest_answerable_similarity - highest_unanswerable_similarity
print(
    "400/60 chunks:",
    policy_collection.count(),
    "| top-3 file hits:",
    f"{retrieval_accuracies['hit_at_3']}/{retrieval_accuracies['answerable']}",
    "| top-1 file hits:",
    f"{retrieval_accuracies['top_1']}/{retrieval_accuracies['answerable']}",
)
print(
    "Answerable top-1 similarity min/max/mean:",
    f"{min(answerable_top1_similarities):.3f}/"
    f"{max(answerable_top1_similarities):.3f}/"
    f"{sum(answerable_top1_similarities) / len(answerable_top1_similarities):.3f}",
)
print(
    "Unanswerable top-1 similarities:",
    [round(value, 3) for value in unanswerable_top1_similarities],
)
print(
    "Unanswerable questions and top-1 similarities:",
    [
        (row["question"], round(row["top1_similarity"], 3))
        for row in policy_retrieval_rows
        if not row["expected_file"]
    ],
)
print(
    "Keyword baseline top-1:",
    f"{keyword_top1_correct}/{retrieval_accuracies['answerable']}",
)
print(
    "Rejection threshold / range separation:",
    f"{rag.SIMILARITY_THRESHOLD:.3f}/{similarity_margin:.3f}",
)

ungrounded_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "POLICY ASSISTANT. Answer the question."),
        ("human", "{question}"),
    ]
)
ungrounded_chain = ungrounded_prompt | prompt_to_llm | StrOutputParser()
rag_eval_rows = []
grounded_fact_hits = 0
unanswerable_fallbacks = 0
for row in policy_retrieval_rows:
    question = row["question"]
    expected_file = row["expected_file"]
    grounded_answer, answer_sources = rag.answer(question)
    ungrounded_answer = ungrounded_chain.invoke({"question": question})
    expected_fact = policy_evaluation.loc[
        policy_evaluation["question"].eq(question), "expected_fact"
    ].iloc[0]
    has_expected_fact = bool(
        expected_fact
        and normalized_text(expected_fact) in normalized_text(grounded_answer)
    )
    if expected_file:
        grounded_fact_hits += int(has_expected_fact)
    else:
        unanswerable_fallbacks += int(grounded_answer == rag.FALLBACK_ANSWER)
    rag_eval_rows.append(
        {
            "question": question,
            "expected_file": expected_file,
            "top1_source": row["top1_source"],
            "top1_similarity": row["top1_similarity"],
            "hit_at_3": row["hit_at_3"],
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer,
        }
    )

rag_eval_path = OUTPUTS_DIR / "rag_eval.csv"
pd.DataFrame(rag_eval_rows).to_csv(rag_eval_path, index=False)
print(
    "Grounded expected facts / unanswerable fallbacks:",
    f"{grounded_fact_hits}/12",
    f"{unanswerable_fallbacks}/4",
)
print(
    "Unique ungrounded answers:",
    pd.Series([row["ungrounded_answer"] for row in rag_eval_rows]).nunique(),
)

small_chunk_collection = rag.build_collection(size=200, overlap=30)
small_chunk_fact_hits = 0
small_chunk_grounded_hits = 0
for row in policy_retrieval_rows:
    expected_file = row["expected_file"]
    if not expected_file:
        continue
    expected_fact = policy_evaluation.loc[
        policy_evaluation["question"].eq(row["question"]), "expected_fact"
    ].iloc[0]
    small_results = rag.retrieve(row["question"], k=3)
    retrieved_text = normalized_text(" ".join(result["text"] for result in small_results))
    small_chunk_fact_hits += int(normalized_text(expected_fact) in retrieved_text)
    small_grounded_answer, _ = rag.answer(row["question"])
    small_chunk_grounded_hits += int(
        normalized_text(expected_fact) in normalized_text(small_grounded_answer)
    )
print(
    "200/30 chunks / top-3 expected facts / grounded expected facts:",
    small_chunk_collection.count(),
    f"{small_chunk_fact_hits}/12",
    f"{small_chunk_grounded_hits}/12",
)
