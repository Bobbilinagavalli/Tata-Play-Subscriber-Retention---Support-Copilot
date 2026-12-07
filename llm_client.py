import os
import time
import warnings

import requests

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
RATE_LIMIT_RECOVERED = 0
LIVE_URL = mock_llm.URL


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the offline mock by default or OpenRouter when configured for live use."""
    global RATE_LIMIT_RECOVERED

    mode = os.environ.get("LLM_MODE", "mock").strip().lower()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if mode == "live" and not api_key:
        raise RuntimeError(
            "LLM_MODE=live requires the OPENROUTER_API_KEY environment variable"
        )
    if mode not in {"mock", "live"}:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'")

    bearer_token = api_key if mode == "live" else "mock"
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    rate_limited_attempts = 0

    for retry_number in range(MAX_RETRIES + 1):
        if mode == "live":
            response = requests.post(
                LIVE_URL,
                headers=headers,
                json=payload,
                timeout=30,
            )
        else:
            response = mock_llm.post(
                mock_llm.URL,
                headers=headers,
                json=payload,
            )

        if response.status_code == 429:
            if retry_number == MAX_RETRIES:
                raise RuntimeError(
                    "LLM request remained rate limited after "
                    f"{MAX_RETRIES} retries"
                )
            time.sleep(BASE_DELAY * (2**retry_number))
            rate_limited_attempts += 1
            continue
        if response.status_code != 200:
            detail = response.json().get("error", {}).get(
                "message", "No error details returned"
            )
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: {detail}"
            )

        RATE_LIMIT_RECOVERED += rate_limited_attempts
        result = response.json()
        choice = result["choices"][0]
        if choice.get("finish_reason") == "length":
            warnings.warn(
                "LLM response reached max_tokens and may be truncated",
                RuntimeWarning,
                stacklevel=2,
            )
        return choice["message"]["content"]

    raise RuntimeError("LLM request failed unexpectedly")


def prompt_to_llm(prompt_value):
    """Convert a LangChain prompt value to API messages and return the model text."""
    role_by_type = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_by_type[message.type], "content": message.content}
        for message in prompt_value.to_messages()
    ]
    return call_llm(messages)
