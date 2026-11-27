import asyncio
import os
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

from rag import tracing
from rag.llm import track_usage
from rag.search import CANDIDATES, open_searcher, retrieve
from rag.tool_results import Source, ToolResult
from rag.tools import compare_programs, count_programs, find_programs, get_program


def create_server(searcher, host="127.0.0.1"):
    mcp = FastMCP("МИРЭА — приёмная комиссия", host=host, stateless_http=True, json_response=True)
    mcp.add_tool(find_programs)
    mcp.add_tool(count_programs)
    mcp.add_tool(get_program)
    mcp.add_tool(compare_programs)

    @mcp.tool()
    async def search_docs(
        query: Annotated[str, Field(min_length=2, description="Вопрос или ключевые слова")],
        ctx: Context,
        k: Annotated[int, Field(ge=1, le=CANDIDATES, description="Число источников")] = 5,
    ) -> ToolResult:
        """Ищет по страницам приёмной комиссии и институтов правила, сроки, документы и льготы.
        Подходит для вопросов о стипендиях, общежитиях, контактах, руководстве и кафедрах институтов.
        """
        request = ctx.request_context.request
        with tracing.remote_trace(request.headers if request else {}), track_usage() as usage:
            found = await retrieve(searcher, query, k)
        if not found:
            return ToolResult(parts=["Ничего не найдено."], usage=usage)
        parts = []
        for source in found:
            if parts:
                parts.append("\n\n")
            parts.extend([Source.model_validate(source), f" {source['text']}"])
        return ToolResult(parts=parts, usage=usage)

    return mcp


async def main():
    async with open_searcher() as searcher:
        server = create_server(searcher, host=os.getenv("MCP_HOST", "127.0.0.1"))
        await server.run_streamable_http_async()


if __name__ == "__main__":
    asyncio.run(main())
