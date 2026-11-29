import asyncio
import os
import re
from hmac import compare_digest
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

from rag import tracing
from rag.llm import track_usage
from rag.search import CANDIDATES, open_searcher, retrieve
from rag.tickets import TicketStore, status_label
from rag.tool_results import Source, ToolResult
from rag.tools import compare_programs, count_programs, find_programs, get_program


def add_ticket_tools(server, tickets, token):
    def actor(ctx):
        request = ctx.request_context.request
        if request is None:
            return None
        provided = request.headers.get("x-mirea-ticket-token", "")
        raw_id = request.headers.get("x-mirea-ticket-user", "")
        if compare_digest(provided.encode(), token.encode()) and re.fullmatch(r"[1-9][0-9]{0,17}", raw_id):
            return int(raw_id)
        return None

    @server.tool()
    async def get_ticket_status(ticket_id: Annotated[int, Field(ge=1, lt=10**18)], ctx: Context) -> ToolResult:
        """Узнаёт текущий статус собственного обращения пользователя по номеру."""
        user_id = actor(ctx)
        if user_id is None:
            return ToolResult(parts=["Статусы обращений доступны в личном чате с ботом."])
        ticket = await tickets.get(user_id, ticket_id)
        if not ticket:
            return ToolResult(parts=["Обращение не найдено."])
        return ToolResult(parts=[f"Обращение №{ticket_id} · {status_label(ticket)}"])

    @server.tool()
    async def list_my_tickets(ctx: Context, open_only: bool = False) -> ToolResult:
        """Показывает номера и статусы последних обращений текущего пользователя."""
        user_id = actor(ctx)
        if user_id is None:
            return ToolResult(parts=["Статусы обращений доступны в личном чате с ботом."])
        found = await tickets.list(user_id, open_only=open_only)
        lines = [f"№{ticket['id']} · {status_label(ticket)}" for ticket in found]
        empty = "У вас нет открытых обращений." if open_only else "У вас пока нет обращений."
        return ToolResult(parts=["\n".join(lines) if lines else empty])


def create_server(searcher, host="127.0.0.1", *, tickets=None, ticket_token=None):
    mcp = FastMCP("МИРЭА — приёмная комиссия", host=host, stateless_http=True, json_response=True)
    mcp.add_tool(find_programs)
    mcp.add_tool(count_programs)
    mcp.add_tool(get_program)
    mcp.add_tool(compare_programs)
    if tickets and ticket_token:
        add_ticket_tools(mcp, tickets, ticket_token)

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
        server = create_server(
            searcher, host=os.getenv("MCP_HOST", "127.0.0.1"),
            tickets=TicketStore.from_env(), ticket_token=os.getenv("TICKETS_MCP_TOKEN"),
        )
        await server.run_streamable_http_async()


if __name__ == "__main__":
    asyncio.run(main())
