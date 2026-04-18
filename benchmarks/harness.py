"""
benchmarks/harness.py — Core benchmark harness for AgentOS performance measurement.
"""

from __future__ import annotations

import asyncio
import csv
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from agentos.models.agent import AgentType


@dataclass
class BenchmarkResult:
    """Immutable record of a single benchmark scenario run."""

    label: str
    task_id: str
    task_description: str
    duration_s: float
    tool_calls_total: int
    tool_calls_blocked: int
    firewall_block_rate: float
    avg_tool_latency_ms: float
    l1_hit_rate: float
    l2_hits: int
    llm_calls: int
    llm_tokens_total: int
    task_status: str
    error: str | None
    raw_metrics: dict = field(default_factory=dict, repr=False)


# Fields to include in CSV / table (everything except raw_metrics)
_CSV_FIELDS = [f.name for f in fields(BenchmarkResult) if f.name != "raw_metrics"]


async def run_benchmark(
    kernel: Any,
    task_description: str,
    label: str,
    timeout_s: float = 120,
) -> BenchmarkResult:
    """Run one benchmark scenario end-to-end and return a populated BenchmarkResult."""
    start_time = time.perf_counter()
    task_id = str(uuid.uuid4())

    await kernel.l3.create_task(task_id, task_description)

    # Spawn Safety agent first (must be live before any tool calls)
    _safety_rec, safety_agent = await kernel.make_agent(AgentType.SAFETY, task_id)
    asyncio.create_task(safety_agent.run({"task_id": task_id}))

    # Spawn Planning agent to decompose and drive the task
    _plan_rec, planning_agent = await kernel.make_agent(AgentType.PLANNING, task_id)
    asyncio.create_task(planning_agent.run({"description": task_description}))

    # Poll L3 until the task reaches a terminal state or times out
    task_status = "failed"
    error: str | None = None
    deadline = time.perf_counter() + timeout_s
    timed_out = True

    while time.perf_counter() < deadline:
        await asyncio.sleep(1)
        task_row = await kernel.l3.get_task(task_id)
        if task_row is None:
            continue
        status = task_row.get("status", "running")
        if status in ("completed", "failed"):
            task_status = status
            error = task_row.get("error")
            timed_out = False
            break

    if timed_out:
        await kernel.l3.fail_task(task_id, "benchmark timeout")
        task_status = "failed"
        error = "benchmark timeout"

    duration_s = time.perf_counter() - start_time

    # Collect per-task metrics from the metrics collector
    raw: dict[str, Any] = await kernel.get_task_metrics(task_id)

    tool_calls_total = int(raw.get("tool_calls") or 0)
    tool_calls_blocked = int(raw.get("blocked_calls") or 0)
    firewall_block_rate = tool_calls_blocked / max(1, tool_calls_total)
    avg_tool_latency_ms = float(raw.get("avg_tool_ms") or 0.0)

    # l1_reads is not in task_summary(); default to 0 so hit_rate is 0.0
    l1_reads = int(raw.get("l1_reads") or 0)
    l1_misses = int(raw.get("l1_misses") or 0)
    if l1_reads or l1_misses:
        l1_hit_rate = l1_reads / max(1, l1_reads + l1_misses)
    else:
        l1_hit_rate = 0.0

    l2_hits = int(raw.get("l2_reads") or 0)
    llm_calls = int(raw.get("llm_calls") or 0)
    llm_tokens_total = int(raw.get("total_tokens") or 0)

    return BenchmarkResult(
        label=label,
        task_id=task_id,
        task_description=task_description,
        duration_s=duration_s,
        tool_calls_total=tool_calls_total,
        tool_calls_blocked=tool_calls_blocked,
        firewall_block_rate=firewall_block_rate,
        avg_tool_latency_ms=avg_tool_latency_ms,
        l1_hit_rate=l1_hit_rate,
        l2_hits=l2_hits,
        llm_calls=llm_calls,
        llm_tokens_total=llm_tokens_total,
        task_status=task_status,
        error=error,
        raw_metrics=raw,
    )


def save_results(results: list[BenchmarkResult], output_path: Path) -> None:
    """Append benchmark results to a CSV file, writing the header only when creating a new file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        for result in results:
            row = {k: v for k, v in asdict(result).items() if k in _CSV_FIELDS}
            writer.writerow(row)


def print_results_table(results: list[BenchmarkResult]) -> None:
    """Print a fixed-width summary table of benchmark results to stdout."""
    if not results:
        print("(no results)")
        return

    # Column definitions: (header, attribute_name, width)
    cols = [
        ("label",             "label",               20),
        ("duration_s",        "duration_s",          10),
        ("tool_calls",        "tool_calls_total",    10),
        ("blocked",           "tool_calls_blocked",  8),
        ("block_rate",        "firewall_block_rate", 11),
        ("avg_ms",            "avg_tool_latency_ms", 8),
        ("l1_hit",            "l1_hit_rate",         8),
        ("llm_calls",         "llm_calls",           10),
        ("tokens",            "llm_tokens_total",    8),
        ("status",            "task_status",         10),
    ]

    def fmt(val: Any, width: int) -> str:
        if isinstance(val, float):
            s = f"{val:.2f}"
        else:
            s = str(val)
        return s.ljust(width)

    header = "  ".join(h.ljust(w) for h, _, w in cols)
    separator = "  ".join("-" * w for _, _, w in cols)

    print(header)
    print(separator)
    for r in results:
        row = "  ".join(fmt(getattr(r, attr), w) for _, attr, w in cols)
        print(row)
