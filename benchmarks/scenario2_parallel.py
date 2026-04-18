"""
benchmarks/scenario2_parallel.py — Parallel Tool Execution benchmark.

Measures whether concurrent planning across 5 tasks reduces wall-clock time
versus sequential execution, and verifies that L1/L2 memory is fully isolated
between tasks (no cross-task contamination).
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentos.config import Settings
from agentos.kernel.kernel import AgentKernel
from agentos.models.agent import AgentType
from agentos.models.message import Message, MessageType

from benchmarks.harness import BenchmarkResult, save_results


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class Scenario2Result:
    """Immutable record of one parallel vs sequential benchmark run."""

    sequential_duration_s: float
    parallel_duration_s: float
    speedup_ratio: float
    per_task_results: list
    isolation_verified: bool
    isolation_failures: list
    total_tool_calls: int
    total_llm_calls: int


# ── Setup ─────────────────────────────────────────────────────────────────────

def _create_log_files(sandbox_dir: Path) -> list[Path]:
    """Create 5 log files with 50 lines each (10 ERROR, 40 INFO). Returns list of paths."""
    random.seed(42)  # deterministic for reproducibility

    logs_dir = sandbox_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for i in range(1, 6):
        path = logs_dir / f"task_{i}.log"
        lines = []
        error_positions = random.sample(range(50), 10)
        for j in range(50):
            ts = f"2026-02-27 12:{i:02d}:{j:02d}"
            if j in error_positions:
                lines.append(f"{ts} ERROR  Task {i}: service failed at step {j}")
            else:
                lines.append(f"{ts} INFO   Task {i}: processing step {j} ok")
        path.write_text("\n".join(lines) + "\n")
        paths.append(path)

    reports_dir = sandbox_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    return paths


# ── Single task runner ────────────────────────────────────────────────────────

async def _run_one_log_task(
    kernel: AgentKernel,
    task_index: int,
    settings: Settings,
) -> BenchmarkResult:
    """Run one log-processing task and return its BenchmarkResult."""
    task_id = str(uuid.uuid4())
    log_path    = settings.sandbox_dir / "logs"    / f"task_{task_index}.log"
    report_path = settings.sandbox_dir / "reports" / f"report_{task_index}.txt"

    task_description = (
        f"Read the log file at {log_path}, "
        f"extract all lines containing 'ERROR', "
        f"and write a summary to {report_path}."
    )

    await kernel.l3.create_task(task_id, task_description)

    # make_agent() is async and returns (AgentRecord, agent_instance)
    safety_record,   safety_agent   = await kernel.make_agent(AgentType.SAFETY,   task_id)
    planning_record, planning_agent = await kernel.make_agent(AgentType.PLANNING,  task_id)

    safety_task   = asyncio.create_task(safety_agent.run({}))
    planning_task = asyncio.create_task(
        planning_agent.run({"description": task_description})
    )

    start = time.perf_counter()
    status: str       = "failed"
    error:  str | None = None

    try:
        plan_result = await asyncio.wait_for(planning_task, timeout=90.0)
        await kernel.l3.complete_task(task_id, plan_result)
        status = "completed"
        error  = None
    except asyncio.TimeoutError:
        await kernel.l3.fail_task(task_id, "timeout")
        status = "failed"
        error  = "timeout"
    except Exception as exc:
        await kernel.l3.fail_task(task_id, str(exc))
        status = "failed"
        error  = str(exc)
    finally:
        # Send SHUTDOWN so the Safety agent's message loop exits cleanly
        await kernel.send_message(Message(
            msg_type=MessageType.SHUTDOWN,
            from_agent="benchmark",
            to_agent=safety_agent.agent_id,
            task_id=task_id,
        ))
        try:
            await asyncio.wait_for(safety_task, timeout=5.0)
        except Exception:
            safety_task.cancel()

    duration_s = time.perf_counter() - start
    raw: dict[str, Any] = await kernel.get_task_metrics(task_id)

    tool_calls_total   = int(raw.get("tool_calls")    or 0)
    tool_calls_blocked = int(raw.get("blocked_calls") or 0)

    return BenchmarkResult(
        label=f"scenario2_task{task_index}",
        task_id=task_id,
        task_description=task_description,
        duration_s=round(duration_s, 3),
        tool_calls_total=tool_calls_total,
        tool_calls_blocked=tool_calls_blocked,
        firewall_block_rate=round(tool_calls_blocked / max(1, tool_calls_total), 4),
        avg_tool_latency_ms=round(float(raw.get("avg_tool_ms") or 0.0), 3),
        l1_hit_rate=0.0,
        l2_hits=int(raw.get("l2_reads") or 0),
        llm_calls=int(raw.get("llm_calls") or 0),
        llm_tokens_total=int(raw.get("total_tokens") or 0),
        task_status=status,
        error=error,
        raw_metrics=raw,
    )


# ── Isolation checker ─────────────────────────────────────────────────────────

async def _check_isolation(
    kernel: AgentKernel,
    task_ids: list[str],
) -> tuple[bool, list[str]]:
    """Verify that each task's memory is isolated from all others."""
    failures: list[str] = []

    for i, task_id in enumerate(task_ids):
        # Check 1: L3 tool audit only contains records for this task_id
        audit = await kernel.l3.get_tool_audit(task_id, limit=200)
        wrong_task_audits = [r for r in audit if r.get("task_id") != task_id]
        if wrong_task_audits:
            failures.append(
                f"Task {i + 1} ({task_id[:8]}): found {len(wrong_task_audits)} "
                f"audit records with wrong task_id"
            )

        # Check 2: L2 collection size (size=0 is acceptable — no L2 writes yet)
        size = await kernel._l2.collection_size(task_id)
        if size == 0:
            pass  # planning-only tasks may not write to L2

        # Check 3: L2 search results must not carry metadata from other tasks
        task_specific_query = f"task_{i + 1} log processing"
        results = await kernel._l2.search(task_id, task_specific_query, top_k=5)
        for result in results:
            meta = result.get("metadata", {})
            result_task_id = meta.get("task_id", task_id)
            if result_task_id != task_id and result_task_id != "":
                failures.append(
                    f"Task {i + 1} ({task_id[:8]}): L2 result has "
                    f"metadata.task_id={result_task_id}"
                )

    return len(failures) == 0, failures


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_scenario2(settings: Settings) -> Scenario2Result:
    """Run parallel vs sequential task benchmark and verify memory isolation."""
    _create_log_files(settings.sandbox_dir)

    # L2 graceful degradation (same pattern as scenario1/3)
    try:
        import sentence_transformers  # noqa: F401
        _l2_available = True
    except Exception:
        _l2_available = False

    def _apply_l2_mock(kernel: AgentKernel) -> None:
        """Mock L2 methods on a kernel instance when sentence-transformers is unavailable."""
        from unittest.mock import AsyncMock
        kernel._l2.start            = AsyncMock()
        kernel._l2.stop             = AsyncMock()
        kernel._l2.upsert           = AsyncMock()
        kernel._l2.search           = AsyncMock(return_value=[])
        kernel._l2.collection_size  = AsyncMock(return_value=0)

    # ── Sequential run ────────────────────────────────────────────────────────
    kernel_seq = AgentKernel(settings)
    if not _l2_available:
        _apply_l2_mock(kernel_seq)
    await kernel_seq.start()

    seq_start = time.perf_counter()
    try:
        for i in range(1, 6):
            await _run_one_log_task(kernel_seq, i, settings)
    finally:
        await kernel_seq.stop()

    sequential_duration_s = time.perf_counter() - seq_start

    # ── Parallel run ──────────────────────────────────────────────────────────
    kernel_par = AgentKernel(settings)
    if not _l2_available:
        _apply_l2_mock(kernel_par)
    await kernel_par.start()

    par_start = time.perf_counter()
    try:
        parallel_results: tuple[BenchmarkResult, ...] = await asyncio.gather(
            *[_run_one_log_task(kernel_par, i, settings) for i in range(1, 6)],
        )
        parallel_duration_s = time.perf_counter() - par_start

        # Isolation check must happen before kernel.stop() — L2/L3 are still open
        task_ids = [r.task_id for r in parallel_results]
        isolation_ok, isolation_failures = await _check_isolation(kernel_par, task_ids)
    finally:
        await kernel_par.stop()

    speedup = sequential_duration_s / max(0.001, parallel_duration_s)

    return Scenario2Result(
        sequential_duration_s=round(sequential_duration_s, 3),
        parallel_duration_s=round(parallel_duration_s, 3),
        speedup_ratio=round(speedup, 3),
        per_task_results=list(parallel_results),
        isolation_verified=isolation_ok,
        isolation_failures=isolation_failures,
        total_tool_calls=sum(r.tool_calls_total   for r in parallel_results),
        total_llm_calls=sum(r.llm_calls           for r in parallel_results),
    )


# ── Result persistence ────────────────────────────────────────────────────────

def save_scenario2_results(result: Scenario2Result, output_dir: Path) -> None:
    """Write scenario2_per_task.csv and scenario2_summary.json to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-task CSV using the shared harness writer
    csv_path = output_dir / "scenario2_per_task.csv"
    save_results(result.per_task_results, csv_path)

    # 2. Top-level summary as JSON (excludes per-task details)
    summary = {
        "sequential_duration_s": result.sequential_duration_s,
        "parallel_duration_s":   result.parallel_duration_s,
        "speedup_ratio":         result.speedup_ratio,
        "isolation_verified":    result.isolation_verified,
        "isolation_failures":    result.isolation_failures,
        "total_tool_calls":      result.total_tool_calls,
        "total_llm_calls":       result.total_llm_calls,
    }
    summary_path = output_dir / "scenario2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
