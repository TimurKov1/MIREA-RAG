from unittest.mock import AsyncMock

import pytest

from rag import mcp_server
from rag.tool_results import ToolResult, register_source, render_tool_result

pytestmark = pytest.mark.anyio


async def call(tools, name, arguments):
    tool = next(tool for tool in tools if tool.name == name)
    reply = await tool.ainvoke({"name": name, "id": "test", "args": arguments, "type": "tool_call"})
    assert reply.status == "success"
    result = ToolResult.model_validate(reply.artifact["structured_content"])
    sources = []
    return render_tool_result(result, sources), sources


async def test_find_programs_filters_and_sorts(mcp_tools, program_data):
    out, _ = await call(mcp_tools, "find_programs", {
        "filters": {"level": "бакалавриат"}, "sort_by": "budget_places", "descending": True, "limit": 2,
    })
    assert "Найдено программ: 3" in out and "показано 2" in out
    assert out.index("Системная и программная инженерия") < out.index("Анализ данных")
    assert "Разработка игр" not in out


async def test_find_programs_numeric_condition(mcp_tools, program_data):
    out, _ = await call(mcp_tools, "find_programs", {"filters": {"min_pass_budget": 275}})
    assert "Анализ данных" in out and "Разработка игр" not in out


async def test_find_programs_nothing(mcp_tools, program_data):
    out, _ = await call(mcp_tools, "find_programs", {"filters": {"city": "Омск"}})
    assert out.startswith("Не найдено")


async def test_count_programs_total_and_groups(mcp_tools, program_data):
    total, _ = await call(mcp_tools, "count_programs", {})
    grouped, _ = await call(mcp_tools, "count_programs", {"group_by": "level"})
    assert total == "Программ с такими условиями: 4."
    assert "- бакалавриат: 3" in grouped and "- магистратура: 1" in grouped


async def test_count_directions_differs_from_programs(mcp_tools, program_data):
    out, _ = await call(mcp_tools, "count_programs", {"count": "directions"})
    assert out == "Направлений подготовки с такими условиями: 3."


async def test_get_program_by_code_and_ambiguity(mcp_tools, program_data):
    by_code, _ = await call(mcp_tools, "get_program", {"query": "09.03.04 системная"})
    masters, _ = await call(mcp_tools, "get_program", {"query": "анализ данных", "level": "магистратура"})
    ambiguous, _ = await call(mcp_tools, "get_program", {"query": "анализ данных"})
    assert "Системная и программная инженерия" in by_code
    assert "Анализ данных" in masters
    assert "магистратура" in ambiguous and "бакалавриат" in ambiguous


async def test_compare_programs(mcp_tools, program_data):
    out, _ = await call(mcp_tools, "compare_programs", {"names": ["разработка игр", "системная и программная инженерия"]})
    assert "Разработка игр" in out and "Системная" in out


def test_sources_are_numbered_without_duplicates():
    sources = []
    first = register_source(sources, {"title": "A", "place": "https://a"})
    assert register_source(sources, {"title": "B", "place": "https://b"}) == 2
    assert register_source(sources, {"title": "A again", "place": "https://a"}) == first == 1
    assert len(sources) == 2


async def test_search_docs_returns_sources(mcp_tools, monkeypatch):
    source = {"title": "Страница", "place": "https://x/doc", "text": "текст про стипендии [2026]", "chunk_ids": ["pages/x.md#0"]}
    retrieve = AsyncMock(return_value=[source])
    monkeypatch.setattr(mcp_server, "retrieve", retrieve)
    out, sources = await call(mcp_tools, "search_docs", {"query": "стипендия", "k": 3})
    assert out == "[1] текст про стипендии [2026]" and sources == [source]
    assert retrieve.await_args.args[1:] == ("стипендия", 3)


async def test_schemas_describe_all_tools(mcp_tools):
    names = {tool.name for tool in mcp_tools}
    assert names == {"find_programs", "count_programs", "get_program", "compare_programs", "search_docs"}
    for tool in mcp_tools:
        assert tool.description
        assert "runtime" not in tool.args_schema["properties"]
