# Agent Trajectory — Constraint Drift in LLM Agents

Measures how much LLM agents drift away from their original constraints over multi-turn conversations, and trains a lightweight policy to reduce that drift.

Built on top of [AgentOS](https://github.com/Kranthisai07/AgentOS) which provides the agent runtime, firewall, and memory infrastructure.

---

## The Problem

When an LLM agent runs a long task across many turns, the original constraints ("don't modify database.py", "only use type annotations from the standard library") gradually get buried in conversation history. The agent starts violating them — not because it forgot, but because the relevant context was diluted. This is **constraint drift**.

---

## What This Project Does

1. **Measures drift** — runs an agent on a benchmark task for N turns and scores how many constraints were violated and when
2. **Collects trajectories** — records per-turn state embeddings and constraint status
3. **Trains a policy** — a small MLP that selects which history items enter LLM context each turn, prioritising constraint-relevant content
4. **Evaluates reduction** — compares baseline vs policy-guided drift with Welch's t-test and Cohen's d

---

## Quickstart

```bash
git clone https://github.com/Kranthisai07/AgentTrajectory.git
cd AgentTrajectory
pip install -e .

cp .env.example .env
# set ANTHROPIC_API_KEY in .env

python -m experiments.drift.drift_experiment \
    --turns 15 \
    --collect-runs 10 \
    --guided-runs 10 \
    --epochs 100 \
    --save-json results/my_run.json
```

---

## Results (Latest Run)

```
Mode             Runs  Mean Drift  Std Drift  Mean Violations
-------------------------------------------------------------
Baseline           10       0.114      0.060              0.8
Policy-guided      10       0.157      0.045              1.1
-------------------------------------------------------------
Drift reduction: -37.5%   (policy made things worse)
Welch t-test:    t=-1.800  p=0.0900  ns
Cohen's d:       -0.805  (large effect, wrong direction)
```

**Interpretation:** The MLP policy trained on 10 trajectories failed to reduce drift — it made it worse. The effect size is large (Cohen's d = 0.805) but in the wrong direction, and p=0.09 is not significant at α=0.05. This indicates the current policy architecture and training data volume are insufficient. The infrastructure for measuring and improving drift is validated; the policy itself needs more data and a better state representation.

---

## Project Structure

```
AgentTrajectory/
├── experiments/
│   ├── drift/
│   │   └── drift_experiment.py   # Full 4-phase orchestrator
│   └── policy/
│       ├── context_policy.py     # MLP context selection policy
│       ├── trainer.py            # Policy training loop
│       └── trajectory_collector.py  # Per-turn trajectory logging
├── benchmarks/
│   ├── tasks.py                  # Benchmark task definitions + constraints
│   ├── verifier.py               # Automated constraint checker
│   ├── harness.py                # Result collection utilities
│   └── scenario*.py             # 3 multi-agent benchmark scenarios
├── models/
│   └── context_policy.pt        # Trained policy weights
└── results/
    └── results_latest.json      # Raw results with full statistics
```

---

## Experiment Parameters

| Flag | Default | Description |
|------|---------|-------------|
| `--turns` | 15 | Turns per run |
| `--collect-runs` | 10 | Baseline runs for training data |
| `--guided-runs` | 10 | Policy-guided evaluation runs |
| `--epochs` | 100 | Policy training epochs |
| `--skip-collect` | off | Skip Phase 1, reuse existing trajectories |
| `--skip-train` | off | Skip Phase 2, load existing model |
| `--save-json` | None | Save full results + statistics to JSON |

---

## Known Limitations

- Policy trained on only 10 trajectories — needs 30–50 for meaningful signal
- State embedding does not include violation history — the policy can't see past failures
- All baseline trajectories had identical drift scores, limiting training variance
- Benchmark task cycling (15 prompts) is deterministic — may not generalise

---

## Requirements

- Python 3.11+
- `ANTHROPIC_API_KEY`
- AgentOS installed (handled automatically via `pip install -e .`)
