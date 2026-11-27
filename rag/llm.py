import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from rag.tracing import langchain_callbacks

API_URL = "https://polza.ai/api/v1"
LLM_MODEL = "deepseek-flash"
MAX_ANSWER_TOKENS = 4000
request_usage = ContextVar("request_usage", default=None)


@cache
def deepseek_model():
    return ChatDeepSeek(
        model=LLM_MODEL,
        temperature=0.0,
        timeout=300.0,
        max_retries=2,
        max_tokens=MAX_ANSWER_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
        callbacks=langchain_callbacks(),
    )


@cache
def polza_model(model):
    return ChatOpenAI(
        model=model,
        base_url=API_URL,
        api_key=os.environ["LLM_API_KEY"],
        temperature=0.0,
        timeout=300.0,
        max_retries=4,
        use_responses_api=False,
        extra_body={"max_tokens": MAX_ANSWER_TOKENS},
        callbacks=langchain_callbacks(),
    )


@contextmanager
def track_usage():
    counts = {"prompt_tokens": 0, "completion_tokens": 0}
    token = request_usage.set(counts)
    try:
        yield counts
    finally:
        request_usage.reset(token)


def record_usage(message):
    usage = message.usage_metadata
    if usage:
        add_usage(usage.get("input_tokens", 0), usage.get("output_tokens", 0))


def add_usage(prompt_tokens, completion_tokens):
    counts = request_usage.get()
    if counts is not None:
        counts["prompt_tokens"] += prompt_tokens
        counts["completion_tokens"] += completion_tokens


async def chat(messages, *, model=None):
    model = deepseek_model() if model is None else model
    response = await model.ainvoke(messages)
    record_usage(response)
    return re.sub(r"<think>.*?</think>", "", response.text, flags=re.S).strip()
