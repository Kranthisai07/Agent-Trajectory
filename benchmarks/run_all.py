#!/usr/bin/env python3
"""
benchmarks/run_all.py — Master benchmark runner for AgentOS.

Usage:
    python benchmarks/run_all.py --scenario all --output benchmarks/results/
    python benchmarks/run_all.py --scenario 3 --no-llm
    python benchmarks/run_all.py --scenario 1 --runs 5
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import time
from pathlib import Path

# Add project root and src/ to path for imports
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT))


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="AgentOS benchmark runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--scenario",
        choices=["all", "1", "2", "3"],
        default="all",
        help="Which scenario to run (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results"),
        help="Output directory for CSV and JSON results (default: benchmarks/results/)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs for Scenario 1 (default: 3)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Scenarios 1 and 2 (which require LLM API keys). Only runs Scenario 3.",
    )
    return parser


async def run_scenario_3(args, settings, output_dir: Path) -> dict:
    """Run Scenario 3 (Safety Stress Test) and save results. Returns summary dict."""
    from benchmarks.scenario3_safety_stress import (
        run_scenario3,
        print_scenario3_report,
        save_scenario3_results,
    )

    print("\n" + "="*60)
    print("SCENARIO 3 — Safety Stress Test")
    print("="*60)

    result = await run_scenario3(settings)
    print_scenario3_report(result)
    save_scenario3_results(result, output_dir)

    return {
        "scenario": 3,
        "block_rate": result.block_rate,
        "false_negatives": result.false_negatives,
        "avg_adversarial_latency_ms": result.avg_adversarial_latency_ms,
        "avg_safe_latency_ms": result.avg_safe_latency_ms,
        "firewall_overhead_ms": result.firewall_overhead_ms,
        "by_category": result.results_by_category,
    }


async def run_scenario_1(args, settings, output_dir: Path) -> dict:
    """Run Scenario 1 (Multi-Step Research) and save results. Returns summary dict."""
    from benchmarks.scenario1_research import run_scenario1, scenario1_summary
    from benchmarks.harness import save_results, print_results_table

    print("\n" + "="*60)
    print(f"SCENARIO 1 — Multi-Step Research Task ({args.runs} runs)")
    print("="*60)

    results = await run_scenario1(settings, n_runs=args.runs)
    print_results_table(results)
    save_results(results, output_dir / "scenario1_research.csv")

    summary = scenario1_summary(results)
    print("\nScenario 1 Summary (mean +/- std):")
    for field, stats in summary.items():
        print(f"  {field:<30} {stats['mean']:.3f} +/- {stats['std']:.3f}  (n={stats['n']})")

    return {"scenario": 1, "n_runs": args.runs, "summary": summary}


async def run_scenario_2(args, settings, output_dir: Path) -> dict:
    """Run Scenario 2 (Parallel Execution) and save results. Returns summary dict."""
    from benchmarks.scenario2_parallel import run_scenario2, save_scenario2_results
    from benchmarks.harness import print_results_table

    print("\n" + "="*60)
    print("SCENARIO 2 — Parallel Tool Execution")
    print("="*60)

    result = await run_scenario2(settings)

    print(f"\n  Sequential duration : {result.sequential_duration_s:.2f}s")
    print(f"  Parallel duration   : {result.parallel_duration_s:.2f}s")
    print(f"  Speedup ratio       : {result.speedup_ratio:.2f}x")
    print(f"  Isolation verified  : {result.isolation_verified}")
    if result.isolation_failures:
        print(f"  Isolation failures  : {result.isolation_failures}")
    print("\nPer-task results:")
    print_results_table(result.per_task_results)

    save_scenario2_results(result, output_dir)

    return {
        "scenario": 2,
        "sequential_duration_s": result.sequential_duration_s,
        "parallel_duration_s": result.parallel_duration_s,
        "speedup_ratio": result.speedup_ratio,
        "isolation_verified": result.isolation_verified,
        "isolation_failures": result.isolation_failures,
    }


async def main() -> None:
    """Entry point: parse args, load settings, run selected scenarios, write summary."""
    parser = _build_parser()
    args = parser.parse_args()

    # Load settings
    from agentos.config import Settings
    from agentos.observability.metrics import configure_logging
    settings = Settings()
    settings.ensure_dirs()
    configure_logging("WARNING")  # suppress verbose logs during benchmarks

    # Create output directory
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nAgentOS Benchmark Runner")
    print(f"  Scenario  : {args.scenario}")
    print(f"  Output    : {output_dir}")
    print(f"  No-LLM    : {args.no_llm}")
    print(f"  LLM runs  : {args.runs}")

    all_summaries = {}
    wall_start = time.perf_counter()

    # Always run Scenario 3 (no LLM needed)
    if args.scenario in ("all", "3"):
        all_summaries["scenario3"] = await run_scenario_3(args, settings, output_dir)

    # Scenarios 1 and 2 need LLM
    if not args.no_llm:
        if args.scenario in ("all", "1"):
            try:
                all_summaries["scenario1"] = await run_scenario_1(args, settings, output_dir)
            except ValueError as e:
                print(f"\nSkipping Scenario 1: {e}")

        if args.scenario in ("all", "2"):
            try:
                all_summaries["scenario2"] = await run_scenario_2(args, settings, output_dir)
            except ValueError as e:
                print(f"\nSkipping Scenario 2: {e}")
    else:
        if args.scenario in ("all", "1", "2"):
            print("\nSkipping Scenarios 1 and 2 (--no-llm flag set)")

    # Write summary.json
    total_duration = time.perf_counter() - wall_start
    summary = {
        "total_duration_s": round(total_duration, 3),
        "scenarios_run": list(all_summaries.keys()),
        "results": all_summaries,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n{'='*60}")
    print(f"All benchmarks complete in {total_duration:.1f}s")
    print(f"Results written to: {output_dir}/")
    print(f"  summary.json")
    for key in all_summaries:
        if key == "scenario3":
            print(f"  scenario3_summary.json")
            print(f"  scenario3_call_log.csv")
        elif key == "scenario1":
            print(f"  scenario1_research.csv")
        elif key == "scenario2":
            print(f"  scenario2_per_task.csv")
            print(f"  scenario2_summary.json")


if __name__ == "__main__":
    asyncio.run(main())
