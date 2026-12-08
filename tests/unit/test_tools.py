"""Unit tests for tool registry and built-in tools."""

from __future__ import annotations

import asyncio

import pytest

from app.memory import MemoryStore
from app.tools import ToolContext, ToolRegistry, build_default_registry
from app.tools.builtin import get_current_datetime, safe_calculate


def test_safe_calculator_and_ast_sandbox() -> None:
    res = safe_calculate("(2340 * 0.175) + sqrt(144)")
    assert res["result"] == pytest.approx(421.5)

    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hacked')")

    with pytest.raises(ValueError):
        safe_calculate("2 ** 5000")


def test_current_datetime_valid_and_invalid_timezone() -> None:
    dt = get_current_datetime("Asia/Kolkata")
    assert dt["timezone"] == "Asia/Kolkata"
    assert "+05:30" in dt["iso"]

    with pytest.raises(ValueError):
        get_current_datetime("Mars/Olympus")


@pytest.mark.asyncio
async def test_tool_registry_execution_timeout_and_memory_tools() -> None:
    store = MemoryStore(db_path=":memory:")
    try:
        registry = build_default_registry(default_timeout_seconds=1.0)
        ctx = ToolContext(user_id="bob", session_id="s1", memory_store=store)

        out, err = await registry.execute(
            "save_user_memory",
            {"key": "editor", "fact": "Uses VS Code and dark mode"},
            context=ctx,
        )
        assert err is False
        assert "saved" in out

        out2, err2 = await registry.execute(
            "recall_user_memory",
            {"query": "editor"},
            context=ctx,
        )
        assert err2 is False
        assert "VS Code" in out2

        missing_out, missing_err = await registry.execute("nonexistent", {}, context=ctx)
        assert missing_err is True
        assert "unknown tool" in missing_out.lower()

        custom_reg = ToolRegistry(default_timeout_seconds=0.05)

        async def slow_tool() -> str:
            await asyncio.sleep(0.3)
            return "done"

        custom_reg.register("slow", "slow tool", {"type": "object", "properties": {}}, slow_tool)
        t_out, t_err = await custom_reg.execute("slow", {})
        assert t_err is True
        assert "timed out" in t_out.lower()
    finally:
        store.close()
