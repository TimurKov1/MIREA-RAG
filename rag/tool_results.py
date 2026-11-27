from pydantic import BaseModel


class Source(BaseModel):
    title: str
    place: str
    text: str
    chunk_ids: list[str]


class ToolResult(BaseModel):
    parts: list[str | Source]
    usage: dict[str, int] | None = None


def register_source(sources, source):
    for number, existing in enumerate(sources, 1):
        if existing["place"] == source["place"]:
            return number
    sources.append(source)
    return len(sources)


def render_tool_result(result: ToolResult, sources):
    return "".join(
        part if isinstance(part, str) else f"[{register_source(sources, part.model_dump())}]"
        for part in result.parts
    )
