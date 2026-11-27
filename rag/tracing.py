"""
Трассировка в Langfuse (необязательная). Включается, если заданы LANGFUSE_PUBLIC_KEY и LANGFUSE_SECRET_KEY (и LANGFUSE_HOST, если сервер свой);
без них все функции ниже ничего не делают, а пакет langfuse можно не устанавливать, так что поведение проекта не меняется.

CallbackHandler записывает узлы LangGraph, инструменты и вызовы моделей.
Эмбеддинги записываются отдельными наблюдениями с моделью и расходом токенов.
"""
import os
from contextlib import contextmanager, nullcontext
from functools import cache

ENABLED = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))

if ENABLED:
    from langfuse import get_client, observe, propagate_attributes
    from langfuse.langchain import CallbackHandler
    from opentelemetry import context
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    trace_context = TraceContextTextMapPropagator()
else:
    def observe(func=None, **_):
        """Заглушка: поддерживает и @observe, и @observe(name=...)."""
        return func if func is not None else (lambda f: f)


@cache
def langchain_callbacks():
    if not ENABLED:
        return []
    handler = CallbackHandler()
    # Вложенные наблюдения используют контекст текущего узла LangGraph.
    handler.run_inline = True
    return [handler]


@contextmanager
def preserve_context():
    if not ENABLED:
        yield
        return
    # LangChain завершает часть callback-событий в отдельных asyncio-задачах.
    token = context.attach(context.get_current())
    try:
        yield
    finally:
        context.detach(token)


async def propagate_mcp_trace(request, execute):
    headers = dict(request.headers or {})
    trace_context.inject(headers)
    return await execute(request.override(headers=headers))


@contextmanager
def remote_trace(headers):
    if not ENABLED or "traceparent" not in headers:
        yield
        return
    token = context.attach(trace_context.extract(headers))
    try:
        yield
    finally:
        context.detach(token)


def embedding_observation(model, inputs):
    if not ENABLED:
        return nullcontext()
    return get_client().start_as_current_observation(
        name="embeddings", as_type="embedding", model=model, input=inputs,
    )


def session(user, name):
    """Контекст, в котором все шаги записываются на пользователя (user_id) и диалог (session_id) и получают имя трассы."""
    return propagate_attributes(user_id=str(user), session_id=str(user), trace_name=name) if ENABLED else nullcontext()


def annotate(**fields):
    """Дописывает вход, выход и метаданные к текущему шагу (корню трассы)."""
    if ENABLED:
        get_client().update_current_span(**fields)
