from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

import rag.agent as agent
import rag.ask as ask
import rag.search as search
from rag.ask import format_sources, plain, tidy
from rag.search import group_sources

SOURCES = [{"title": f"Источник {n}", "place": f"https://x/{n}", "text": "", "chunk_ids": []} for n in (1, 2, 3)]


def test_tidy_renumbers_by_first_mention():
    text, cited = tidy("Первое [3]. Второе [1][3].", SOURCES)
    assert text == "Первое [1]. Второе [2][1]."
    assert [s["title"] for s in cited] == ["Источник 3", "Источник 1"]


def test_tidy_drops_unknown_numbers_and_duplicates():
    text, cited = tidy("Факт [1][1] и ещё [9].", SOURCES)
    assert "[9]" not in text and "[1][1]" not in text
    assert len(cited) == 1


def test_tidy_single_source_cited_once_at_end():
    text, cited = tidy("Раз [2]. Два [2]. Три [2].", SOURCES)
    assert text == "Раз. Два. Три. [1]" and len(cited) == 1


def test_tidy_without_references():
    assert tidy("В материалах нет информации.", SOURCES) == ("В материалах нет информации.", [])


def test_plain_removes_bold():
    assert plain("**Итого** 5 мест") == "Итого 5 мест"


def test_group_sources_merges_chunks_of_one_file_in_order():
    def r(cid, body):
        return {"chunk": {"id": cid, "title": "T", "url": "https://u", "text": f"[бакалавриат] T\n\n{body}"}}
    sources = group_sources([r("pages/a.md#2", "три"), r("pages/b.md#0", "другой"), r("pages/a.md#0", "один")])
    assert len(sources) == 2
    assert sources[0]["text"].endswith("три\n\nодин") is False and sources[0]["text"].index("один") < sources[0]["text"].index("три")
    assert sources[0]["chunk_ids"] == ["pages/a.md#0", "pages/a.md#2"]


def test_format_sources():
    assert format_sources(SOURCES[:1]) == "  [1] Источник 1 — https://x/1"


@pytest.mark.anyio
async def test_rewrite_without_history_returns_question(monkeypatch):
    monkeypatch.setattr(ask, "chat", AsyncMock(side_effect=AssertionError("модель не нужна")))
    assert await ask.rewrite("сколько мест?", []) == "сколько мест?"


@pytest.mark.anyio
async def test_rewrite_uses_history_and_rejects_runaway_output(monkeypatch):
    history = [{"role": "user", "content": "про анализ данных"}, {"role": "assistant", "content": "29 мест"}]
    monkeypatch.setattr(ask, "chat", AsyncMock(return_value="«Сколько платных мест на программе Анализ данных?»\nлишнее"))
    assert await ask.rewrite("а платных?", history) == "Сколько платных мест на программе Анализ данных?"
    monkeypatch.setattr(ask, "chat", AsyncMock(return_value="x" * 5000))
    assert await ask.rewrite("а платных?", history) == "а платных?"


@pytest.mark.anyio
async def test_answer_falls_back_when_agent_fails(monkeypatch):
    model = SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError("сбой")))
    monkeypatch.setattr(agent, "deepseek_model", lambda: SimpleNamespace(bind_tools=lambda _: model))
    monkeypatch.setattr(search, "rerank", AsyncMock(side_effect=lambda q, results, top=5: results[:top]))
    monkeypatch.setattr(agent, "chat", AsyncMock(return_value="Ответ по источнику [1]."))
    searcher = SimpleNamespace(search=AsyncMock(return_value=[{"score": 1, "chunk": {"id": "pages/a.md#0", "title": "T", "url": "https://u", "text": "[x] T\n\nтекст"}}]))
    state = await agent.run_assistant(agent.assistant_graph([]), searcher, "вопрос")
    assert state["text"].startswith("Ответ по источнику") and len(state["cited"]) == 1 and state["query"] == "вопрос"
    searcher.search.assert_awaited_once()


@pytest.mark.anyio
async def test_respond_routes_blocked_question_to_log(monkeypatch):
    question = "x" * (agent.guard.MAX_QUESTION_CHARS + 1)
    log = Mock()
    monkeypatch.setattr(agent.guard, "log", log)
    searcher = SimpleNamespace(search=AsyncMock())

    text, sources, query = await ask.respond(agent.assistant_graph([]), searcher, "blocked-user", question)

    assert "Вопрос слишком длинный" in text
    assert sources == [] and query == question
    searcher.search.assert_not_awaited()
    log.assert_called_once_with(user="blocked-user", question=question, blocked=text)


@pytest.mark.anyio
async def test_respond_rewrites_retrieves_and_logs(monkeypatch):
    question, query = "А платных?", "Сколько платных мест на программе?"
    history = [{"role": "user", "content": "Бюджетные места"}]
    log = Mock()
    monkeypatch.setattr(agent.guard, "log", log)
    monkeypatch.setattr(ask, "chat", AsyncMock(return_value=query))
    rerank = AsyncMock(side_effect=lambda q, results, top=5: results[:top])
    monkeypatch.setattr(search, "rerank", rerank)
    chunk = {"id": "pages/a.md#0", "title": "Программа", "url": "https://u", "text": "Программа\n\nПлатных мест: 120"}
    searcher = SimpleNamespace(search=AsyncMock(return_value=[{"score": 1, "chunk": chunk}]))
    message = AIMessage("Платных мест 120 [1].", usage_metadata={"input_tokens": 20, "output_tokens": 7, "total_tokens": 27})
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=message))
    monkeypatch.setattr(agent, "deepseek_model", lambda: SimpleNamespace(bind_tools=lambda _: model))

    text, cited, actual_query = await ask.respond(agent.assistant_graph([]), searcher, "test-user", question, history)

    assert (text, actual_query) == ("Платных мест 120. [1]", query)
    assert [source["title"] for source in cited] == ["Программа"]
    searcher.search.assert_awaited_once_with(query, k=search.CANDIDATES)
    assert rerank.await_args.args[0] == query
    assert "Платных мест: 120" in model.ainvoke.await_args.args[0][-1].content
    assert log.call_args.kwargs["prompt_tokens"] == 20
    assert log.call_args.kwargs["completion_tokens"] == 7


@pytest.mark.anyio
async def test_respond_logs_failure_when_fallback_fails(monkeypatch):
    log = Mock()
    monkeypatch.setattr(agent.guard, "log", log)
    monkeypatch.setattr(agent, "retrieve", AsyncMock(return_value=[]))
    model = SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError("model error")))
    monkeypatch.setattr(agent, "deepseek_model", lambda: SimpleNamespace(bind_tools=lambda _: model))
    monkeypatch.setattr(agent, "chat", AsyncMock(side_effect=RuntimeError("fallback error")))

    text, sources, query = await ask.respond(agent.assistant_graph([]), object(), "failed-user", "вопрос")

    assert (text, sources, query) == ("Сервис временно недоступен, попробуйте позже.", [], "вопрос")
    log.assert_called_once_with(user="failed-user", question="вопрос", error="RuntimeError('fallback error')")
