from __future__ import annotations

from pydantic import BaseModel, Field
from mcp.server import MCPServer

from app.config import MCP_HOST, MCP_PORT, TOP_K
from app.db import get_rpd as db_get_rpd, init_db, list_disciplines as db_list_disciplines
from app.services.rag_service import create_rag


class RAGMatch(BaseModel):
    chunk_id: int
    rpd_id: int
    university_rpd_id: str | None = None
    discipline_id: str
    title: str
    page: int
    chunk_index: int
    text: str
    similarity: float
    origin: str = "uploaded"  # uploaded — загруженные РПД (app.db), reference — эталонная SQLite


class SearchResponse(BaseModel):
    matches: list[RAGMatch]


class RPDResponse(BaseModel):
    id: int
    university_rpd_id: str | None = None
    discipline_id: str
    title: str
    source: str
    created_at: str


class DisciplineItem(BaseModel):
    discipline_id: str
    rpd_count: int


mcp = MCPServer(
    "RPD RAG MCP",
    instructions="Инструменты для поиска по двум базам РПД (загруженные РПД и эталонная SQLite) и получения метаданных.",
)
rag = create_rag()
init_db()


@mcp.tool(title="Поиск похожих фрагментов")
def search_similar_text(query: str, limit: int = TOP_K) -> SearchResponse:
    """Ищет top-k семантически похожих chunks сразу в двух индексах: загруженные РПД и эталонная SQLite."""
    rag.reload()
    items = rag.search(query, max(1, min(limit, 20)))
    matches = [
        RAGMatch(
            chunk_id=int(item["id"]),
            rpd_id=int(item["rpd_id"]),
            university_rpd_id=item.get("university_rpd_id"),
            discipline_id=str(item["discipline_id"]),
            title=str(item["title"]),
            page=int(item["page"]),
            chunk_index=int(item["chunk_index"]),
            text=str(item["text"]),
            similarity=float(item["similarity"]),
            origin=str(item.get("origin", "uploaded")),
        )
        for item in items
    ]
    return SearchResponse(matches=matches)


@mcp.tool(title="Получить РПД")
def get_rpd(rpd_id: int) -> RPDResponse:
    """Возвращает метаданные загруженной РПД из внутренней базы по id."""
    row = db_get_rpd(rpd_id)
    if row is None:
        raise ValueError(f"РПД с id={rpd_id} не найдена")
    return RPDResponse(**dict(row))


@mcp.tool(title="Список дисциплин")
def list_disciplines() -> list[DisciplineItem]:
    """Возвращает список дисциплин и количество РПД в каждой."""
    return [DisciplineItem(**dict(row)) for row in db_list_disciplines()]


if __name__ == "__main__":
    init_db()
    mcp.run(transport="streamable-http", host=MCP_HOST, port=MCP_PORT)
