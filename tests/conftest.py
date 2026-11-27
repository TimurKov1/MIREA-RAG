import os
from pathlib import Path

for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "QDRANT_URL"):
    os.environ.pop(name, None)
os.environ.setdefault("LLM_API_KEY", "test-key")

import pytest

from rag import tools as tools_module
from rag.programs import Exam, Program

ROOT = Path(__file__).resolve().parent.parent


def make_program(**kw):
    base = dict(id=1, url="https://priem.mirea.ru/guide-direction?direction_id=1", file="guide-direction__aaa.md", code="09.03.04",
                direction="Программная инженерия", name="Системная и программная инженерия", level="бакалавриат", form="очная", city="г. Москва",
                institute="Институт информационных технологий", duration_months=48, budget_places=30, paid_places=60, prices={"Базовая": 400000},
                pass_budget=250, exams=[Exam(subject="Математика (профиль)", kind="Экзамен", min_score=50)])
    return Program(**{**base, **kw})


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def programs():
    return [
        make_program(),
        make_program(id=2, file="guide-direction__bbb.md", code="09.03.04", name="Разработка игр", budget_places=10, paid_places=100, prices={"Базовая": 500000}, pass_budget=270),
        make_program(id=3, file="guide-direction__ccc.md", code="01.03.04", direction="Прикладная математика", name="Анализ данных", budget_places=29, paid_places=60, prices={"Базовая": 379000}, pass_budget=280),
        make_program(id=4, file="guide-direction__ddd.md", code="09.04.04", direction="Программная инженерия", name="Анализ данных", level="магистратура", duration_months=24,
                     budget_places=20, paid_places=10, prices={"Базовая": 300000}, pass_budget=None),
    ]


@pytest.fixture
def program_data(programs, monkeypatch):
    monkeypatch.setattr(tools_module, "load_programs", lambda: programs)


@pytest.fixture
async def mcp_tools(anyio_backend):
    import httpx
    from langchain_mcp_adapters.client import MultiServerMCPClient

    from rag.mcp_server import create_server

    app = create_server(object()).streamable_http_app()

    def http_client(**kwargs):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), **kwargs)

    client = MultiServerMCPClient({"admissions": {
        "url": "http://127.0.0.1:8000/mcp",
        "transport": "streamable_http",
        "httpx_client_factory": http_client,
    }})
    async with app.router.lifespan_context(app):
        yield await client.get_tools()
