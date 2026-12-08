"""Built-in production tools: calculator, datetime, knowledge search, memory, Wikipedia."""

from __future__ import annotations

import ast
import math
import operator
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from app.tools.registry import ToolContext, ToolRegistry

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTANTS:
        return _SAFE_CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent exceeds safe limit (1000).")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.List | ast.Tuple):
        return [_eval_math_node(elt) for elt in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError(f"Unsupported function '{node.func.id}'.")
        args = [_eval_math_node(arg) for arg in node.args]
        return fn(*args)
    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic/scientific math expression without `eval()`."""
    expr = expression.strip()
    if not expr or len(expr) > 300:
        raise ValueError("Expression must be between 1 and 300 characters.")
    parsed = ast.parse(expr, mode="eval")
    result = _eval_math_node(parsed)
    return {"expression": expr, "result": result}


def get_current_datetime(timezone_name: str = "UTC") -> dict[str, str]:
    """Return the current date, time, and weekday for an IANA timezone."""
    tz_key = (timezone_name or "UTC").strip()
    try:
        tz = ZoneInfo(tz_key)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown IANA timezone '{tz_key}'. Try e.g. 'UTC', 'Asia/Kolkata', 'America/New_York'."
        ) from exc

    now = datetime.now(tz)
    return {
        "timezone": tz_key,
        "iso": now.isoformat(),
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
    }


async def search_knowledge_base(
    query: str,
    top_k: int = 5,
    context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve relevant chunks from the indexed local/cloud knowledge base."""
    ctx = context or ToolContext()
    if ctx.rag_service is None:
        return {"hits": [], "message": "Knowledge base is not configured."}
    hits = await ctx.rag_service.retrieve(query=query, top_k=max(1, min(int(top_k), 12)))
    return {
        "query": query,
        "count": len(hits),
        "hits": [
            {
                "citation_id": f"S{idx + 1}",
                "source": hit["source"],
                "chunk_index": hit.get("chunk_index", 0),
                "score": round(float(hit.get("score", 0.0)), 4),
                "content": hit["content"],
            }
            for idx, hit in enumerate(hits)
        ],
    }


def save_user_memory(
    key: str,
    fact: str,
    category: str = "preference",
    context: ToolContext | None = None,
) -> dict[str, Any]:
    """Persist a durable user preference or fact across conversations."""
    ctx = context or ToolContext()
    if ctx.memory_store is None:
        return {"saved": False, "detail": "Memory store unavailable."}
    item = ctx.memory_store.save_memory(
        user_id=ctx.user_id,
        key=key,
        content=fact,
        category=category,
    )
    return {"saved": True, "memory": item}


def recall_user_memory(
    query: str,
    limit: int = 5,
    context: ToolContext | None = None,
) -> dict[str, Any]:
    """Recall stored facts and preferences for the current user."""
    ctx = context or ToolContext()
    if ctx.memory_store is None:
        return {"memories": [], "detail": "Memory store unavailable."}
    items = ctx.memory_store.recall_memories(
        user_id=ctx.user_id,
        query=query,
        k=max(1, min(int(limit), 20)),
    )
    return {"count": len(items), "memories": items}


async def wikipedia_lookup(query: str) -> dict[str, Any]:
    """Look up factual encyclopedia summaries from Wikipedia (zero API key required)."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Search query cannot be empty.")

    headers = {"User-Agent": "ProductionAgenticAIAssistant/1.0"}
    async with httpx.AsyncClient(timeout=8.0, headers=headers, follow_redirects=True) as client:
        search_resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": cleaned,
                "srlimit": 3,
                "format": "json",
            },
        )
        search_resp.raise_for_status()
        results = search_resp.json().get("query", {}).get("search", [])
        if not results:
            return {"query": cleaned, "found": False, "summary": "No Wikipedia article found."}

        top_title = results[0]["title"]
        summary_resp = await client.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{top_title.replace(' ', '_')}"
        )
        if summary_resp.status_code == 200:
            data = summary_resp.json()
            return {
                "query": cleaned,
                "found": True,
                "title": data.get("title", top_title),
                "description": data.get("description", ""),
                "summary": data.get("extract", ""),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            }
        return {
            "query": cleaned,
            "found": True,
            "title": top_title,
            "summary": results[0].get("snippet", ""),
        }


def build_default_registry(default_timeout_seconds: float = 20.0) -> ToolRegistry:
    """Create a ToolRegistry populated with the core production tools."""
    registry = ToolRegistry(default_timeout_seconds=default_timeout_seconds)

    registry.register(
        name="calculator",
        description=(
            "Evaluate mathematical expressions accurately (arithmetic, powers, roots, "
            "trigonometry, logarithms, min/max, rounding)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate, e.g. '(2340 * 0.175) + sqrt(144)'.",
                }
            },
            "required": ["expression"],
        },
        handler=safe_calculate,
    )

    registry.register(
        name="current_datetime",
        description="Get the current date, time, and weekday in a given IANA timezone.",
        parameters={
            "type": "object",
            "properties": {
                "timezone_name": {
                    "type": "string",
                    "description": "IANA timezone such as 'UTC', 'Asia/Kolkata', 'Asia/Tokyo', 'America/New_York'.",
                    "default": "UTC",
                }
            },
            "required": [],
        },
        handler=get_current_datetime,
    )

    registry.register(
        name="search_knowledge_base",
        description=(
            "Search the uploaded documents and local knowledge base using hybrid "
            "semantic + keyword retrieval. Use for questions about documents, policies, "
            "architecture, or stored knowledge."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Focused search query."},
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of chunks to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        handler=search_knowledge_base,
    )

    registry.register(
        name="save_user_memory",
        description=(
            "Save a durable fact or preference about the user (e.g. preferred language, "
            "response style, role, project context) for future sessions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Short snake_case memory identifier, e.g. 'preferred_language'.",
                },
                "fact": {
                    "type": "string",
                    "description": "The user fact or preference to remember.",
                },
                "category": {
                    "type": "string",
                    "description": "Memory category such as 'preference', 'profile', or 'project'.",
                    "default": "preference",
                },
            },
            "required": ["key", "fact"],
        },
        handler=save_user_memory,
    )

    registry.register(
        name="recall_user_memory",
        description="Recall saved facts or preferences about the current user.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic or keywords to recall."},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        handler=recall_user_memory,
    )

    registry.register(
        name="wikipedia_lookup",
        description=(
            "Look up general encyclopedic knowledge, biographies, definitions, or public "
            "facts from Wikipedia when live external reference context is helpful."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic or entity name to look up."}
            },
            "required": ["query"],
        },
        handler=wikipedia_lookup,
    )

    return registry
