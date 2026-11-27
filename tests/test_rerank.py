from unittest.mock import AsyncMock

import pytest

import rag.rerank as rerank_module
from rag.rerank import rerank

pytestmark = pytest.mark.anyio

RESULTS = [{"chunk": {"text": f"фрагмент {i}"}} for i in range(1, 7)]


def ids(results):
    return [r["chunk"]["text"][-1] for r in results]


async def test_model_order_is_applied_and_rest_follows(monkeypatch):
    monkeypatch.setattr(rerank_module, "chat", AsyncMock(return_value="3, 1"))
    assert ids(await rerank("в", RESULTS, top=4)) == ["3", "1", "2", "4"]


async def test_garbage_and_duplicates_are_ignored(monkeypatch):
    monkeypatch.setattr(rerank_module, "chat", AsyncMock(return_value="номера: 2, 2, 99, 0"))
    assert ids(await rerank("в", RESULTS, top=3)) == ["2", "1", "3"]


async def test_model_failure_keeps_search_order(monkeypatch):
    monkeypatch.setattr(rerank_module, "chat", AsyncMock(side_effect=RuntimeError("API недоступен")))
    assert ids(await rerank("в", RESULTS, top=3)) == ["1", "2", "3"]


async def test_single_result_skips_the_model(monkeypatch):
    monkeypatch.setattr(rerank_module, "chat", AsyncMock(side_effect=AssertionError("модель не нужна")))
    assert await rerank("в", RESULTS[:1]) == RESULTS[:1]


async def test_prompt_contains_only_snippet(monkeypatch):
    chat = AsyncMock(return_value="1")
    monkeypatch.setattr(rerank_module, "chat", chat)
    await rerank("в", [{"chunk": {"text": "а" * 5000}}, {"chunk": {"text": "б"}}])
    assert "а" * rerank_module.SNIPPET in chat.await_args.args[0][1]["content"] and "а" * (rerank_module.SNIPPET + 1) not in chat.await_args.args[0][1]["content"]
