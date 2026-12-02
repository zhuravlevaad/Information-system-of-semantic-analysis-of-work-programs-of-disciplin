from __future__ import annotations

from typing import Any

from mcp import Client

from .config import MCP_URL


class MCPClient:
    def __init__(self, url: str = MCP_URL) -> None:
        self.url = url

    async def search_similar_text(
        self,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        async with Client(self.url) as client:
            result = await client.call_tool(
                "search_similar_text",
                {"query": query, "limit": limit},
            )

            if result.is_error:
                raise RuntimeError(
                    "MCP tool search_similar_text returned an error"
                )

            data = result.structured_content or {}
            return list(data.get("matches", []))

    async def search_many(
        self,
        queries: list[str],
        limit: int,
    ) -> list[list[dict[str, Any]]]:
        """Одна MCP-сессия на все запросы (вместо новой сессии на каждый фрагмент)."""
        results: list[list[dict[str, Any]]] = []
        async with Client(self.url) as client:
            for query in queries:
                result = await client.call_tool(
                    "search_similar_text",
                    {"query": query, "limit": limit},
                )
                if result.is_error:
                    raise RuntimeError(
                        "MCP tool search_similar_text returned an error"
                    )
                data = result.structured_content or {}
                results.append(list(data.get("matches", [])))
        return results

    async def get_rpd(self, rpd_id: int) -> dict[str, Any]:
        async with Client(self.url) as client:
            result = await client.call_tool(
                "get_rpd",
                {"rpd_id": rpd_id},
            )

            if result.is_error:
                raise RuntimeError(
                    "MCP tool get_rpd returned an error"
                )

            return dict(result.structured_content or {})

    async def list_tools(self) -> list[str]:
        async with Client(self.url) as client:
            result = await client.list_tools()

            return [tool.name for tool in result.tools]