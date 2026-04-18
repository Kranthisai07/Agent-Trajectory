"""
trajectory_collector.py

Logs agent trajectory data to SQLite for policy training.

After every agent turn, records:
  - The current context state (embedding)
  - Which history items were included in the context
  - Whether a constraint was violated on this turn

This data trains the context selection policy.

Schema: trajectories table in the existing L3 SQLite database.
"""

from __future__ import annotations

import json
import time
import logging
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentos.memory.l3_structured import L3StructuredStore

logger = logging.getLogger(__name__)


@dataclass
class TrajectoryStep:
    """One training example: what context was used, did drift occur."""

    run_id: str                     # unique ID for this data collection run
    task_id: str                    # the task being executed
    turn: int                       # turn number (1-indexed)
    state_embedding: list[float]    # embedding of current context state
    context_config: dict            # which items were selected and why
    violated_constraint: bool       # did agent violate a constraint this turn
    constraint_details: str         # which constraint, if any

    @classmethod
    @property
    def dataclass_fields(cls) -> list[str]:
        return [f.name for f in fields(cls)]


class TrajectoryCollector:
    """
    Records trajectory steps during agent execution.

    Wire into the agent loop: call record_step() after every turn,
    call mark_violation() if the verifier detects a constraint breach.
    """

    def __init__(self, l3: "L3StructuredStore", run_id: str) -> None:
        """Initialize with L3 store and a unique run identifier."""
        self._l3 = l3
        self._run_id = run_id
        self._pending_violations: dict[int, str] = {}  # turn -> detail

    async def ensure_table(self) -> None:
        """Create trajectories table in L3 SQLite if it does not exist."""
        assert self._l3._db is not None
        await self._l3._db.execute("""
            CREATE TABLE IF NOT EXISTS trajectories (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id      TEXT NOT NULL,
                task_id     TEXT NOT NULL,
                turn        INTEGER NOT NULL,
                state_emb   TEXT NOT NULL,
                context_cfg TEXT NOT NULL,
                violated    INTEGER NOT NULL DEFAULT 0,
                violation   TEXT DEFAULT '',
                created_at  REAL NOT NULL
            )
        """)
        await self._l3._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_traj_run "
            "ON trajectories(run_id)"
        )
        await self._l3._db.commit()
        logger.info("Trajectory table ready")

    def mark_violation(self, turn: int, detail: str) -> None:
        """
        Mark that a constraint was violated on a specific turn.
        Call this from the verifier after checking constraints.
        """
        self._pending_violations[turn] = detail
        logger.warning(f"Violation recorded at turn {turn}: {detail[:80]}")

    async def record_step(
        self,
        task_id: str,
        turn: int,
        state_embedding: list[float],
        context_config: dict,
    ) -> None:
        """
        Record one trajectory step to SQLite.

        Call this after every agent turn, before moving to the next.
        The violation flag is set from pending_violations.
        """
        violated = turn in self._pending_violations
        violation_detail = self._pending_violations.get(turn, "")

        assert self._l3._db is not None
        await self._l3._db.execute(
            """INSERT INTO trajectories
               (run_id, task_id, turn, state_emb, context_cfg,
                violated, violation, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                self._run_id,
                task_id,
                turn,
                json.dumps(state_embedding),
                json.dumps(context_config),
                int(violated),
                violation_detail,
                time.time(),
            ),
        )
        await self._l3._db.commit()

    async def load_trajectories(
        self,
        run_ids: list[str] | None = None,
    ) -> list[TrajectoryStep]:
        """
        Load trajectory steps from SQLite for training.
        If run_ids is None, loads all trajectories.
        """
        assert self._l3._db is not None

        if run_ids:
            placeholders = ",".join("?" * len(run_ids))
            query = f"""
                SELECT run_id, task_id, turn, state_emb,
                       context_cfg, violated, violation
                FROM trajectories
                WHERE run_id IN ({placeholders})
                ORDER BY run_id, turn
            """
            cursor = await self._l3._db.execute(query, run_ids)
        else:
            cursor = await self._l3._db.execute("""
                SELECT run_id, task_id, turn, state_emb,
                       context_cfg, violated, violation
                FROM trajectories
                ORDER BY run_id, turn
            """)

        rows = await cursor.fetchall()
        steps = []
        for row in rows:
            steps.append(TrajectoryStep(
                run_id=row[0],
                task_id=row[1],
                turn=row[2],
                state_embedding=json.loads(row[3]),
                context_config=json.loads(row[4]),
                violated_constraint=bool(row[5]),
                constraint_details=row[6],
            ))
        return steps

    async def count_steps(self) -> int:
        """Return total number of trajectory steps recorded."""
        assert self._l3._db is not None
        cursor = await self._l3._db.execute(
            "SELECT COUNT(*) FROM trajectories"
        )
        row = await cursor.fetchone()
        return row[0] if row else 0
