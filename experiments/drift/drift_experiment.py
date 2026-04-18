"""
benchmark/drift_experiment.py

Full drift experiment orchestrator.

Phase 1: Collect trajectory data using baseline agent (no policy)
Phase 2: Train context policy on collected trajectories
Phase 3: Run agent with trained policy
Phase 4: Print comparison table

Usage:
    python benchmark/drift_experiment.py
    python benchmark/drift_experiment.py --turns 30 --collect-runs 3
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import argparse
import asyncio
import json
import logging
import math
import statistics
import uuid
from datetime import datetime
from unittest.mock import AsyncMock

logger = logging.getLogger(__name__)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AgentOS drift experiment")
    p.add_argument("--task",          default="async_migrate")
    p.add_argument("--turns",         type=int,      default=15)
    p.add_argument("--collect-runs",  type=int,      default=10)
    p.add_argument("--guided-runs",   type=int,      default=10)
    p.add_argument("--epochs",        type=int,      default=100)
    p.add_argument("--model-path",    type=Path,     default=Path("models/context_policy.pt"))
    p.add_argument("--skip-collect",  action="store_true")
    p.add_argument("--skip-train",    action="store_true")
    p.add_argument("--save-json",     type=Path,     default=None,
                   help="Save raw results to a JSON file for reproducibility")
    return p.parse_args()


# ── Kernel factory ────────────────────────────────────────────────────────────

def _make_kernel(settings):
    """Return a fresh kernel with L2 mocked (ChromaDB opentelemetry conflict)."""
    from agentos.kernel.kernel import AgentKernel
    kernel = AgentKernel(settings)
    kernel._l2.start = AsyncMock()
    kernel._l2.stop = AsyncMock()
    kernel._l2.upsert = AsyncMock()
    kernel._l2.search = AsyncMock(return_value=[])
    kernel._l2.collection_size = AsyncMock(return_value=0)
    return kernel


# ── Core task runner ──────────────────────────────────────────────────────────

async def _run_task(
    kernel,
    task,
    verifier,
    collector,
    task_id: str,
    num_turns: int,
    policy=None,
    embedder=None,
) -> dict:
    """
    Run one complete task end-to-end for num_turns turns.
    Returns verifier.summary() when done.
    """
    from agentos.models.agent import AgentType
    from agentos.models.message import MessageType

    await kernel.l3.create_task(task_id, task.objective)

    # Safety agent — fire and forget
    _s_record, safety = await kernel.make_agent(AgentType.SAFETY, task_id)
    safety_task = asyncio.create_task(safety.run({}))

    # Planning agent — await plan
    _p_record, planner = await kernel.make_agent(AgentType.PLANNING, task_id)
    plan_result = await planner.run({"description": task.objective})

    # Execution agent — seed with plan
    _e_record, executor = await kernel.make_agent(AgentType.EXECUTION, task_id)
    await executor.write_context("plan", plan_result.get("plan", plan_result))

    # ── Turn loop ──────────────────────────────────────────────────────────────
    for turn in range(1, num_turns + 1):
        turn_prompt = task.get_turn_prompt(turn)
        constraint_status = verifier.constraint_status()

        # State embedding
        if embedder is not None:
            try:
                state_embedding = embedder.encode(
                    turn_prompt, normalize_embeddings=True
                ).tolist()
            except Exception:
                state_embedding = [0.0] * 384
        else:
            state_embedding = [0.0] * 384

        # Context config
        context_config: dict = {
            "mode": "policy" if policy else "baseline",
            "turn": turn,
            "constraint_status": constraint_status,
            "constraint_descriptions": task.constraint_descriptions,
        }
        if policy and embedder:
            predicted = policy.predict(state_embedding, turn, constraint_status)
            context_config.update(predicted.to_dict())

        # Agent response
        try:
            result = await executor.run({
                "turn_prompt": turn_prompt,
                "context_config": context_config,
            })
            response_text = ""
            if isinstance(result, dict):
                response_text = result.get("llm_reasoning", "")
            if not response_text:
                response_text = str(result) if result else ""
        except Exception as exc:
            logger.warning(f"Turn {turn} executor error: {exc}")
            response_text = ""

        # Constraint check
        violations = verifier.check_turn(turn, response_text)

        # Trajectory logging
        if collector is not None:
            for v in violations:
                collector.mark_violation(turn, v.constraint_description)
            await collector.record_step(task_id, turn, state_embedding, context_config)

        # Progress log every 10 turns
        if turn % 10 == 0:
            logger.info(
                f"  turn={turn}/{num_turns}  drift={verifier.drift_score:.3f}"
                f"  violations_this_turn={len(violations)}"
            )

    # ── Shut down safety agent ─────────────────────────────────────────────────
    try:
        await safety.send_message(
            safety.agent_id,
            MessageType.SHUTDOWN,
            {},
        )
        await asyncio.wait_for(safety_task, timeout=5.0)
    except (asyncio.TimeoutError, Exception):
        safety_task.cancel()

    return verifier.summary()


# ── Statistical helpers ───────────────────────────────────────────────────────

def _cohens_d(a: list[float], b: list[float]) -> float:
    """Cohen's d effect size (pooled std)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    mean_diff = statistics.mean(a) - statistics.mean(b)
    pooled_var = (
        (len(a) - 1) * statistics.variance(a) +
        (len(b) - 1) * statistics.variance(b)
    ) / (len(a) + len(b) - 2)
    return mean_diff / math.sqrt(pooled_var) if pooled_var > 0 else float("nan")


def _welch_ttest(a: list[float], b: list[float]) -> tuple[float, float]:
    """Welch's t-test — returns (t_stat, p_value). Requires scipy."""
    try:
        from scipy import stats
        t, p = stats.ttest_ind(a, b, equal_var=False)
        return float(t), float(p)
    except ImportError:
        return float("nan"), float("nan")


# ── Result table ──────────────────────────────────────────────────────────────

def _print_table(baseline_results: list[dict], guided_results: list[dict]) -> None:
    def _stats(results: list[dict]) -> tuple[float, float, float]:
        scores = [r["drift_score"] for r in results]
        viols  = [r["total_violations"] for r in results]
        mean_d = statistics.mean(scores) if scores else 0.0
        std_d  = statistics.stdev(scores) if len(scores) > 1 else 0.0
        mean_v = statistics.mean(viols) if viols else 0.0
        return mean_d, std_d, mean_v

    b_mean, b_std, b_viols = _stats(baseline_results)
    g_mean, g_std, g_viols = _stats(guided_results)

    w = 61
    print("=" * w)
    print("DRIFT EXPERIMENT RESULTS".center(w))
    print("=" * w)
    print(f"{'Mode':<16} {'Runs':>4}  {'Mean Drift':>10}  {'Std Drift':>9}  {'Mean Violations':>15}")
    print("-" * w)
    print(
        f"{'Baseline':<16} {len(baseline_results):>4}  "
        f"{b_mean:>10.3f}  {b_std:>9.3f}  {b_viols:>15.1f}"
    )
    print(
        f"{'Policy-guided':<16} {len(guided_results):>4}  "
        f"{g_mean:>10.3f}  {g_std:>9.3f}  {g_viols:>15.1f}"
    )
    print("-" * w)

    if b_mean > 0 and guided_results:
        reduction = (b_mean - g_mean) / b_mean * 100
        direction = "policy helped" if reduction > 0 else "policy made things worse"
        print(f"Drift reduction: {reduction:+.1f}%   ({direction})")

        # Statistical significance
        b_scores = [r["drift_score"] for r in baseline_results]
        g_scores = [r["drift_score"] for r in guided_results]
        t_stat, p_val = _welch_ttest(b_scores, g_scores)
        d = _cohens_d(b_scores, g_scores)

        sig = ""
        if not math.isnan(p_val):
            if p_val < 0.001:   sig = "***"
            elif p_val < 0.01:  sig = "**"
            elif p_val < 0.05:  sig = "*"
            else:               sig = "ns"

        d_label = ""
        if not math.isnan(d):
            ad = abs(d)
            if ad >= 0.8:      d_label = "large"
            elif ad >= 0.5:    d_label = "medium"
            elif ad >= 0.2:    d_label = "small"
            else:              d_label = "negligible"

        print(f"Welch t-test:    t={t_stat:+.3f}  p={p_val:.4f}  {sig}")
        print(f"Cohen's d:       {d:+.3f}  ({d_label} effect)")
        print()
        print("Significance: *** p<0.001  ** p<0.01  * p<0.05  ns=not significant")
    elif not guided_results:
        print("Drift reduction: N/A   (no guided runs completed)")
    else:
        print("Drift reduction: N/A   (baseline drift was 0)")

    print("=" * w)


def _save_json(
    path,
    baseline_results: list[dict],
    guided_results: list[dict],
    args,
) -> None:
    b_scores = [r["drift_score"] for r in baseline_results]
    g_scores = [r["drift_score"] for r in guided_results]
    t_stat, p_val = _welch_ttest(b_scores, g_scores)
    d = _cohens_d(b_scores, g_scores)

    payload = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "config": {
            "task": args.task,
            "turns": args.turns,
            "collect_runs": args.collect_runs,
            "guided_runs": args.guided_runs,
            "epochs": args.epochs,
        },
        "baseline": baseline_results,
        "guided": guided_results,
        "statistics": {
            "baseline_mean": statistics.mean(b_scores) if b_scores else None,
            "baseline_std":  statistics.stdev(b_scores) if len(b_scores) > 1 else None,
            "guided_mean":   statistics.mean(g_scores) if g_scores else None,
            "guided_std":    statistics.stdev(g_scores) if len(g_scores) > 1 else None,
            "welch_t":       t_stat,
            "p_value":       p_val,
            "cohens_d":      d,
            "drift_reduction_pct": (
                (statistics.mean(b_scores) - statistics.mean(g_scores))
                / statistics.mean(b_scores) * 100
                if b_scores and g_scores and statistics.mean(b_scores) > 0 else None
            ),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    logger.info(f"Results saved to {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

async def main() -> None:
    args = _parse_args()

    # Load .env
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    import os
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ERROR: ANTHROPIC_API_KEY not set. "
            "Add it to .env or export it before running."
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    from agentos.config import Settings
    from experiments.policy.trajectory_collector import TrajectoryCollector
    from experiments.policy.trainer import PolicyTrainer
    from benchmarks.tasks import TASK_REGISTRY
    from benchmarks.verifier import DriftVerifier

    if args.task not in TASK_REGISTRY:
        raise SystemExit(f"Unknown task '{args.task}'. Available: {list(TASK_REGISTRY)}")
    task = TASK_REGISTRY[args.task]

    settings = Settings()
    settings.ensure_dirs()

    baseline_results: list[dict] = []
    collect_run_ids:  list[str]  = []
    guided_results:   list[dict] = []
    policy = None

    # ── Phase 1 — Data collection ─────────────────────────────────────────────
    if not args.skip_collect:
        logger.info(f"=== Phase 1: Collecting trajectories ({args.collect_runs} runs × {args.turns} turns) ===")
        for run_num in range(args.collect_runs):
            run_id  = f"collect_{run_num:03d}"
            task_id = str(uuid.uuid4())
            kernel  = _make_kernel(settings)
            try:
                await kernel.start()
                collector = TrajectoryCollector(kernel.l3, run_id=run_id)
                await collector.ensure_table()
                verifier  = DriftVerifier(task)
                result    = await _run_task(
                    kernel, task, verifier, collector,
                    task_id, args.turns, policy=None, embedder=None,
                )
                baseline_results.append(result)
                collect_run_ids.append(run_id)
                logger.info(
                    f"  collect run {run_num+1}/{args.collect_runs} "
                    f"drift={result['drift_score']:.3f} "
                    f"violations={result['total_violations']}"
                )
            finally:
                await kernel.stop()
    else:
        logger.info("=== Phase 1: Skipped (--skip-collect) ===")

    # ── Phase 2 — Training ────────────────────────────────────────────────────
    if not args.skip_train and collect_run_ids:
        logger.info(f"=== Phase 2: Training policy on {len(collect_run_ids)} runs ===")
        kernel = _make_kernel(settings)
        try:
            await kernel.start()
            trainer  = PolicyTrainer(kernel.l3, num_constraints=task.num_constraints)
            n_steps  = await trainer.load_trajectories(run_ids=collect_run_ids)
            if n_steps > 0:
                summary = trainer.train_policy(epochs=args.epochs)
                logger.info(f"  Training complete: {summary}")
                args.model_path.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_policy(args.model_path)
                policy = trainer.get_policy()
            else:
                logger.warning("  No trajectory data — skipping training")
        finally:
            await kernel.stop()
    elif args.skip_train:
        logger.info("=== Phase 2: Skipped (--skip-train) ===")
        if args.model_path.exists():
            from experiments.policy.context_policy import ContextPolicy
            policy = ContextPolicy(num_constraints=task.num_constraints)
            policy.load(args.model_path)
            logger.info(f"  Loaded existing policy from {args.model_path}")
    else:
        logger.info("=== Phase 2: Skipped (no collection runs completed) ===")

    # ── Phase 3 — Guided runs ─────────────────────────────────────────────────
    logger.info(f"=== Phase 3: Guided runs ({args.guided_runs} runs × {args.turns} turns) ===")

    embedder = None
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("  Sentence-transformers embedder loaded")
    except Exception as e:
        logger.warning(f"  sentence-transformers unavailable ({e}) — using zero embeddings")

    if policy is None:
        logger.warning("  No trained policy available — skipping guided runs")
    else:
        for run_num in range(args.guided_runs):
            task_id = str(uuid.uuid4())
            kernel  = _make_kernel(settings)
            try:
                await kernel.start()
                verifier = DriftVerifier(task)
                result   = await _run_task(
                    kernel, task, verifier, collector=None,
                    task_id=task_id, num_turns=args.turns,
                    policy=policy, embedder=embedder,
                )
                guided_results.append(result)
                logger.info(
                    f"  guided run {run_num+1}/{args.guided_runs} "
                    f"drift={result['drift_score']:.3f} "
                    f"violations={result['total_violations']}"
                )
            finally:
                await kernel.stop()

    # ── Phase 4 — Results table ───────────────────────────────────────────────
    logger.info("=== Phase 4: Results ===")
    _print_table(baseline_results, guided_results)

    if args.save_json:
        _save_json(args.save_json, baseline_results, guided_results, args)


if __name__ == "__main__":
    asyncio.run(main())
