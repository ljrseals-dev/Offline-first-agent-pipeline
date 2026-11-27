"""In-process / HTTP client for the Brute Genius MCP server.

Safety contract (enforced by the server, mirrored here):
  1. Always call plan() first.
  2. Never launch without a plan_id returned by an approved plan.
  3. Respect max_cost_usd — the server raises if the estimate exceeds it.
  4. kill() is always available and stops every node for a plan.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("brute_genius.client")

# Ensure the vendored package root is importable when running from agent.py
_PKG_ROOT = Path(__file__).resolve().parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))


class BruteGeniusClient:
    """Thin async wrapper around FastMCP Client talking to the local server.

    Usage
    -----
    async with BruteGeniusClient() as bg:
        plan = await bg.plan(space={...}, objective="sphere", max_cost_usd=0.5)
        if plan.get("plan_id"):
            await bg.launch(plan["plan_id"])
            results = await bg.results(plan["plan_id"], top_k=5)
    """

    def __init__(self, transport: str = "inprocess") -> None:
        """
        transport:
          "inprocess" — import server.mcp and use FastMCP in-memory Client
          "stdio"     — spawn `python -m brute_genius.server` as a subprocess
        """
        self.transport = transport
        self._client = None
        self._cm = None

    async def __aenter__(self) -> "BruteGeniusClient":
        from fastmcp import Client

        if self.transport == "inprocess":
            # Import the live server instance (same process, shared plan store)
            from server import mcp  # type: ignore

            self._cm = Client(mcp)
        else:
            # stdio transport against the same server.py
            server_path = str(_PKG_ROOT / "server.py")
            self._cm = Client(f"python {server_path}")

        self._client = await self._cm.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._cm is not None:
            await self._cm.__aexit__(*exc)
        self._client = None
        self._cm = None

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    async def plan(
        self,
        space: dict[str, list[Any]],
        objective: str,
        max_cost_usd: float,
        chip: str = "cpu",
        nodes: int = 1,
    ) -> dict[str, Any]:
        """Enumerate Cartesian product and return a cost estimate.

        Raises (propagated from server) when estimated cost > max_cost_usd
        or when the objective name is unknown.
        """
        assert self._client is not None, "Client not entered"
        log.info(
            "brute_genius_plan space=%s objective=%s max_cost=%.4f chip=%s nodes=%d",
            list(space.keys()),
            objective,
            max_cost_usd,
            chip,
            nodes,
        )
        result = await self._client.call_tool(
            "brute_genius_plan",
            {
                "space": space,
                "objective": objective,
                "max_cost_usd": max_cost_usd,
                "chip": chip,
                "nodes": nodes,
            },
        )
        data = result.data if hasattr(result, "data") else result
        log.info("plan → plan_id=%s cost=%.4f combos=%s", data.get("plan_id"), data.get("estimated_cost_usd"), data.get("total_combinations"))
        return data

    async def launch(
        self,
        plan_id: str,
        chip: Optional[str] = None,
        nodes: Optional[int] = None,
    ) -> dict[str, Any]:
        """Shard and score every combination. Re-checks balance before work."""
        assert self._client is not None, "Client not entered"
        payload: dict[str, Any] = {"plan_id": plan_id}
        if chip is not None:
            payload["chip"] = chip
        if nodes is not None:
            payload["nodes"] = nodes
        log.info("brute_genius_launch plan_id=%s", plan_id)
        result = await self._client.call_tool("brute_genius_launch", payload)
        data = result.data if hasattr(result, "data") else result
        log.info("launch → state=%s evaluated=%s", data.get("state"), data.get("combinations_evaluated"))
        return data

    async def status(self, plan_id: str) -> dict[str, Any]:
        assert self._client is not None
        result = await self._client.call_tool("brute_genius_status", {"plan_id": plan_id})
        return result.data if hasattr(result, "data") else result

    async def results(self, plan_id: str, top_k: int = 10) -> list[dict[str, Any]]:
        assert self._client is not None
        result = await self._client.call_tool(
            "brute_genius_results", {"plan_id": plan_id, "top_k": top_k}
        )
        data = result.data if hasattr(result, "data") else result
        return list(data) if data else []

    async def kill(self, plan_id: str) -> dict[str, Any]:
        assert self._client is not None
        result = await self._client.call_tool("brute_genius_kill", {"plan_id": plan_id})
        return result.data if hasattr(result, "data") else result

    async def xpu_probe(self, chip: str = "cpu") -> dict[str, Any]:
        assert self._client is not None
        result = await self._client.call_tool("xpu_probe", {"chip": chip})
        return result.data if hasattr(result, "data") else result


# ---------------------------------------------------------------------------
# Synchronous convenience wrappers used by the pipeline agent
# ---------------------------------------------------------------------------

def plan_sync(
    space: dict[str, list[Any]],
    objective: str,
    max_cost_usd: float,
    chip: str = "cpu",
    nodes: int = 1,
) -> dict[str, Any]:
    async def _run() -> dict[str, Any]:
        async with BruteGeniusClient() as bg:
            return await bg.plan(space, objective, max_cost_usd, chip=chip, nodes=nodes)

    return asyncio.run(_run())


def launch_sync(plan_id: str) -> dict[str, Any]:
    async def _run() -> dict[str, Any]:
        async with BruteGeniusClient() as bg:
            return await bg.launch(plan_id)

    return asyncio.run(_run())


def results_sync(plan_id: str, top_k: int = 5) -> list[dict[str, Any]]:
    async def _run() -> list[dict[str, Any]]:
        async with BruteGeniusClient() as bg:
            return await bg.results(plan_id, top_k=top_k)

    return asyncio.run(_run())


def kill_sync(plan_id: str) -> dict[str, Any]:
    async def _run() -> dict[str, Any]:
        async with BruteGeniusClient() as bg:
            return await bg.kill(plan_id)

    return asyncio.run(_run())
