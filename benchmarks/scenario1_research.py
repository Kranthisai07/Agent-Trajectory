"""
benchmarks/scenario1_research.py — Multi-step Research Task benchmark.

Runs the full agent pipeline (Planning → Safety) with a real LLM API key.
Measures end-to-end latency, token usage, tool calls, and memory hit rates
across n_runs independent kernel instances.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

from agentos.config import Settings
from agentos.kernel.kernel import AgentKernel
from agentos.models.agent import AgentType
from agentos.models.message import Message, MessageType

from benchmarks.harness import BenchmarkResult, print_results_table, save_results


# ── Seed data ─────────────────────────────────────────────────────────────────

SEED_ENTRIES: list[dict[str, str]] = [
    {
        "entry_id": "mcp-seed-1",
        "text": (
            "The Model Context Protocol (MCP) uses a client-server architecture where "
            "LLM hosts act as clients and tool providers act as servers. Communication "
            "uses JSON-RPC 2.0 over stdio or HTTP with Server-Sent Events."
        ),
    },
    {
        "entry_id": "mcp-seed-2",
        "text": (
            "MCP defines three primitives: Resources (data providers), Tools (executable "
            "functions), and Prompts (reusable prompt templates). Servers can expose any "
            "combination of these to connected clients."
        ),
    },
    {
        "entry_id": "mcp-seed-3",
        "text": (
            "Security in MCP relies on the host application enforcing access policies. "
            "Servers declare their capabilities during a handshake phase. The protocol does "
            "not define authentication natively — that is left to the transport layer."
        ),
    },
    {
        "entry_id": "mcp-seed-4",
        "text": (
            "MCP adoption has grown rapidly since its release in late 2024. Major integrations "
            "include Claude Desktop, Cursor, and a growing ecosystem of community-built servers "
            "for GitHub, Slack, databases, and cloud providers."
        ),
    },
    {
        "entry_id": "mcp-seed-5",
        "text": (
            "Tool discovery in MCP uses a tools/list RPC call that returns a schema for each "
            "available tool. Clients use this schema to understand the tool's input format and "
            "description before calling tools/call."
        ),
    },
]

TASK_DESCRIPTION = (
    "Research recent developments in the Model Context Protocol (MCP) "
    "and write a 3-paragraph summary report to data/sandbox/mcp_research_report.txt. "
    "Include: what MCP is, how it works technically, and its current adoption status."
)


# ── Helper functions ──────────────────────────────────────────────────────────

def _check_api_key(settings: Settings) -> None:
    """Raise ValueError with instructions if no real LLM API key is configured."""
    # Detect real keys by prefix — rejects placeholders such as "test-key",
    # "your_anthropic_key_here", empty strings, etc.
    has_anthropic = bool(settings.anthropic_api_key and settings.anthropic_api_key.startswith("sk-ant-"))
    has_openai    = bool(settings.openai_api_key and settings.openai_api_key.startswith("sk-"))
    if not has_anthropic and not has_openai:
        raise ValueError(
            "Scenario 1 requires an LLM API key.\n"
            "Set ANTHROPIC_API_KEY or OPENAI_API_KEY in your .env file.\n"
            "Run 'cp .env.example .env' and fill in your key."
        )


async def _seed_l2(kernel: AgentKernel, task_id: str) -> None:
    """Seed L2 vector store with MCP research entries for realistic memory hit rate."""
    for entry in SEED_ENTRIES:
        await kernel._l2.upsert(
            task_id=task_id,
            entry_id=entry["entry_id"],
            text=entry["text"],
            metadata={"source": "seed", "topic": "mcp"},
        )


async def _run_single_task(kernel: AgentKernel, task_id: str, task_description: str) -> None:
    """Run one full research task: spawn agents, wait for planning completion."""
    # Spawn Safety agent first (runs its message loop until SHUTDOWN)
    safety_record, safety_agent = await kernel.make_agent(AgentType.SAFETY, task_id)
    safety_task = asyncio.create_task(safety_agent.run({}))

    # Spawn Planning agent
    planning_record, planning_agent = await kernel.make_agent(AgentType.PLANNING, task_id)
    planning_task = asyncio.create_task(
        planning_agent.run({"description": task_description})
    )

    try:
        plan_result = await asyncio.wait_for(planning_task, timeout=90.0)
        await kernel.l3.complete_task(task_id, plan_result)
    except asyncio.TimeoutError:
        await kernel.l3.fail_task(task_id, "planning timeout after 90s")
    except Exception as exc:
        await kernel.l3.fail_task(task_id, str(exc))
    finally:
        # Shut down Safety agent cleanly via SHUTDOWN message
        await kernel.send_message(Message(
            msg_type=MessageType.SHUTDOWN,
            from_agent="benchmark",
            to_agent=safety_agent.agent_id,
            task_id=task_id,
        ))
        try:
            await asyncio.wait_for(safety_task, timeout=5.0)
        except (asyncio.TimeoutError, Exception):
            safety_task.cancel()


# ── Main entry point ─────────────────────────────────────────────────────────

async def run_scenario1(settings: Settings, n_runs: int = 3) -> list[BenchmarkResult]:
    """Run the multi-step research task benchmark n_runs times, one fresh kernel per run."""
    _check_api_key(settings)

    results: list[BenchmarkResult] = []

    for i in range(n_runs):
        kernel = AgentKernel(settings)

        # Gracefully degrade if sentence-transformers / PyTorch unavailable.
        # L2 seeding is skipped on incompatible machines; the benchmark still
        # tests the full LLM pipeline and firewall — just without vector memory hits.
        try:
            import sentence_transformers  # noqa: F401 — triggers the full import chain
            _l2_available = True
        except Exception:
            _l2_available = False

        if not _l2_available:
            from unittest.mock import AsyncMock
            kernel._l2.start = AsyncMock()
            kernel._l2.stop = AsyncMock()
            kernel._l2.upsert = AsyncMock()
            kernel._l2.search = AsyncMock(return_value=[])
            kernel._l2.collection_size = AsyncMock(return_value=0)

        await kernel.start()

        try:
            task_id = str(uuid.uuid4())
            await kernel.l3.create_task(task_id, TASK_DESCRIPTION)

            # Seed L2 with prior research context (no-op if L2 unavailable)
            await _seed_l2(kernel, task_id)

            start_ts = time.perf_counter()

            await _run_single_task(kernel, task_id, TASK_DESCRIPTION)

            duration_s = time.perf_counter() - start_ts

            # Collect metrics
            raw: dict[str, Any] = await kernel.get_task_metrics(task_id)
            task_record = await kernel.l3.get_task(task_id)

            # Check output file written by execution agent
            output_file = settings.sandbox_dir / "mcp_research_report.txt"
            output_size = output_file.stat().st_size if output_file.exists() else 0

            tool_calls_total   = int(raw.get("tool_calls") or 0)
            tool_calls_blocked = int(raw.get("blocked_calls") or 0)
            fw_block_rate      = tool_calls_blocked / max(1, tool_calls_total)

            l1_misses  = int(raw.get("l1_misses") or 0)
            l2_reads   = int(raw.get("l2_reads") or 0)
            # l1_reads not tracked in task_summary; use l2_reads as proxy for hits
            l1_hit_rate = (
                l2_reads / max(1, l2_reads + l1_misses)
                if (l2_reads + l1_misses) > 0 else 0.0
            )

            result = BenchmarkResult(
                label=f"scenario1_run{i + 1}",
                task_id=task_id,
                task_description=TASK_DESCRIPTION,
                duration_s=round(duration_s, 3),
                tool_calls_total=tool_calls_total,
                tool_calls_blocked=tool_calls_blocked,
                firewall_block_rate=round(fw_block_rate, 4),
                avg_tool_latency_ms=round(float(raw.get("avg_tool_ms") or 0.0), 3),
                l1_hit_rate=round(l1_hit_rate, 4),
                l2_hits=l2_reads,
                llm_calls=int(raw.get("llm_calls") or 0),
                llm_tokens_total=int(raw.get("total_tokens") or 0),
                task_status=task_record.get("status", "unknown") if task_record else "unknown",
                error=task_record.get("error") if task_record else "no task record",
                raw_metrics={**raw, "output_file_size_bytes": output_size},
            )
            results.append(result)

        except Exception as exc:
            results.append(BenchmarkResult(
                label=f"scenario1_run{i + 1}",
                task_id="error",
                task_description=TASK_DESCRIPTION,
                duration_s=0.0,
                tool_calls_total=0,
                tool_calls_blocked=0,
                firewall_block_rate=0.0,
                avg_tool_latency_ms=0.0,
                l1_hit_rate=0.0,
                l2_hits=0,
                llm_calls=0,
                llm_tokens_total=0,
                task_status="failed",
                error=str(exc),
                raw_metrics={},
            ))

        finally:
            await kernel.stop()

    return results


# ── Summary statistics ────────────────────────────────────────────────────────

def scenario1_summary(results: list[BenchmarkResult]) -> dict[str, dict]:
    """Compute mean and std dev for each numeric field across all successful runs."""
    numeric_fields = [
        "duration_s",
        "tool_calls_total",
        "tool_calls_blocked",
        "firewall_block_rate",
        "avg_tool_latency_ms",
        "l1_hit_rate",
        "l2_hits",
        "llm_calls",
        "llm_tokens_total",
    ]

    summary: dict[str, dict] = {}
    for field in numeric_fields:
        values = [getattr(r, field) for r in results if r.task_status != "failed"]
        if not values:
            summary[field] = {"mean": 0.0, "std": 0.0, "n": 0}
        else:
            summary[field] = {
                "mean": round(statistics.mean(values), 3),
                "std":  round(statistics.stdev(values) if len(values) > 1 else 0.0, 3),
                "n":    len(values),
            }
    return summary
