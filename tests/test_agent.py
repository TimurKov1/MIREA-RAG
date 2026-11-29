from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

import rag.agent as agent
import rag.mcp_server as mcp_server
from rag.llm import add_usage, track_usage

pytestmark = pytest.mark.anyio

SOURCE = {"title": "Страница", "place": "https://u", "text": "текст страницы", "chunk_ids": ["pages/a.md#0"]}
SEARCHER = object()


def tool_message(name, args, call_id="c1"):
    return AIMessage("", tool_calls=[{"id": call_id, "name": name, "args": args}])


@pytest.fixture(autouse=True)
def stubs(program_data, monkeypatch):
    retrieve = AsyncMock(return_value=[SOURCE])
    monkeypatch.setattr(agent, "retrieve", retrieve)
    monkeypatch.setattr(mcp_server, "retrieve", retrieve)


def script(monkeypatch, *messages):
    invoke = AsyncMock(side_effect=messages)
    model = Mock()
    model.bind_tools.return_value = SimpleNamespace(ainvoke=invoke)
    monkeypatch.setattr(agent, "deepseek_model", lambda: model)
    return invoke


async def test_answer_without_tools(monkeypatch, mcp_tools):
    script(monkeypatch, AIMessage("Ответ по источнику [1]."))
    state = await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "вопрос")
    assert state["text"].startswith("Ответ по источнику") and state["called"] == [] and len(state["cited"]) == 1
    assert state["query"] == "вопрос"


async def test_tool_call_result_goes_back_to_model(monkeypatch, mcp_tools):
    invoke = script(monkeypatch, tool_message("count_programs", {"filters": {"level": "магистратура"}}), AIMessage("Программ магистратуры: 1."))
    stages = []
    state = await agent.run_assistant(
        agent.assistant_graph(mcp_tools), SEARCHER, "сколько программ в магистратуре", on_progress=stages.append,
    )
    assert state["called"] == ["count_programs"] and state["text"] == "Программ магистратуры: 1."
    assert stages == ["Ищу источники…", "Готовлю ответ…", "Проверяю данные…", "Готовлю ответ…"]
    tool = invoke.await_args_list[1].args[0][-1]
    assert isinstance(tool, ToolMessage) and tool.tool_call_id == "c1"
    assert "Программ с такими условиями: 1." in tool.content


async def test_tool_errors_are_returned_to_model_not_raised(monkeypatch, mcp_tools):
    invoke = script(monkeypatch, tool_message("find_programs", {"limit": 999}), AIMessage("Уточните запрос."))
    await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "вопрос")
    error = invoke.await_args.args[0][-1]
    assert error.status == "error" and error.tool_call_id == "c1" and "limit" in error.content


async def test_invalid_json_is_returned_to_model(monkeypatch, mcp_tools):
    invalid = AIMessage("", invalid_tool_calls=[{"id": "bad", "name": "find_programs", "args": '{"limit":', "error": "invalid JSON"}])
    invoke = script(monkeypatch, invalid, AIMessage("Уточните запрос."))

    await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "вопрос")

    error = invoke.await_args.args[0][-1]
    assert error.status == "error" and error.tool_call_id == "bad"


async def test_multiple_tools_number_sources_in_call_order(monkeypatch, mcp_tools):
    added = {"title": "Поиск", "place": "https://new", "text": "Страница поиска", "chunk_ids": ["pages/b.md#0"]}

    async def retrieve_docs(searcher, query, k):
        assert (query, k) == ("поиск", 3)
        add_usage(11, 2)
        return [added]

    monkeypatch.setattr(mcp_server, "retrieve", retrieve_docs)
    calls = [
        {"id": "search", "name": "search_docs", "args": {"query": "поиск"}},
        {"id": "program", "name": "get_program", "args": {"query": "анализ данных", "level": "магистратура"}},
    ]
    invoke = script(monkeypatch, AIMessage("", tool_calls=calls), AIMessage("Источник поиска [2] и программа [3]."))

    with track_usage() as usage:
        state = await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "вопрос", k=3)

    search, program = invoke.await_args.args[0][-2:]
    assert search.content.startswith("[2]") and program.content.startswith("[3]")
    assert state["called"] == ["search_docs", "get_program"]
    assert [source["title"] for source in state["cited"]] == ["Поиск", "09.04.04 Программная инженерия — Анализ данных"]
    assert usage == {"prompt_tokens": 11, "completion_tokens": 2}


async def test_step_limit_forces_final_answer(monkeypatch, mcp_tools):
    calls = [tool_message("count_programs", {}, f"c{i}") for i in range(agent.MAX_STEPS)]
    invoke = script(monkeypatch, *calls, AIMessage("Итоговый ответ по собранному."))
    state = await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "вопрос")
    assert state["text"] == "Итоговый ответ по собранному." and len(state["called"]) == agent.MAX_STEPS
    assert invoke.await_count == agent.MAX_STEPS + 1
    assert isinstance(invoke.await_args.args[0][-2], ToolMessage)
    assert invoke.await_args.kwargs == {"tool_choice": "none"}


async def test_greeting_instead_of_answer_routes_to_fallback(monkeypatch, mcp_tools):
    script(monkeypatch, AIMessage("Здравствуйте! Чем могу помочь?"))
    monkeypatch.setattr(agent, "chat", AsyncMock(return_value="Ответ по источнику [1]."))
    state = await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "сколько мест на программе")
    assert state["text"].startswith("Ответ по источнику") and len(state["cited"]) == 1


async def test_greeting_in_question_is_allowed(monkeypatch, mcp_tools):
    script(monkeypatch, AIMessage("Здравствуйте! Чем могу помочь?"))
    state = await agent.run_assistant(agent.assistant_graph(mcp_tools), SEARCHER, "Здравствуйте")
    assert state["text"].startswith("Здравствуйте")


async def test_offer_of_operator_is_returned_separately(monkeypatch):
    script(monkeypatch, AIMessage(f"Сведений об этой процедуре нет.\n{agent.HANDOFF_MARKER}"))

    state = await agent.run_assistant(
        agent.assistant_graph([]), SEARCHER, "Как восстановиться?", ticket_user_id=11,
    )

    assert state["offer_ticket"] is True
    assert state["text"] == "Сведений об этой процедуре нет."


async def test_ticket_mcp_uses_authenticated_graph_user(monkeypatch):
    import httpx
    from langchain_mcp_adapters.client import MultiServerMCPClient

    key = "test-ticket-secret"
    monkeypatch.setenv("TICKETS_MCP_TOKEN", key)
    tickets = SimpleNamespace(get=AsyncMock(return_value={"status": "assigned", "answer_delivered": False}))
    app = mcp_server.create_server(SEARCHER, tickets=tickets, ticket_token=key).streamable_http_app()

    def http_client(**kwargs):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), **kwargs)

    client = MultiServerMCPClient({"admissions": {
        "url": "http://127.0.0.1:8000/mcp",
        "transport": "streamable_http",
        "httpx_client_factory": http_client,
    }}, tool_interceptors=[agent.propagate_ticket_actor])

    async with app.router.lifespan_context(app):
        tools = await client.get_tools()
        status_tool = next(tool for tool in tools if tool.name == "get_ticket_status")
        assert set(status_tool.args_schema["properties"]) == {"ticket_id"}
        invoke = script(monkeypatch, tool_message("get_ticket_status", {"ticket_id": 104}), AIMessage("Готово."))
        await agent.run_assistant(agent.assistant_graph(tools), SEARCHER, "Где ответ?", ticket_user_id=42)
        tickets.get.assert_awaited_once_with(42, 104)
        assert "Обращение №104 · В работе" in invoke.await_args.args[0][-1].content

        tickets.get.reset_mock()
        invoke = script(monkeypatch, tool_message("get_ticket_status", {"ticket_id": 104}), AIMessage("Уточните."))
        await agent.run_assistant(agent.assistant_graph(tools), SEARCHER, "Где ответ?")
        tickets.get.assert_not_awaited()
        assert "доступны в личном чате" in invoke.await_args.args[0][-1].content
