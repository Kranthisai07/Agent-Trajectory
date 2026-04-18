"""
trainer.py

Loads trajectory data from SQLite and trains the context policy.

Usage:
    trainer = PolicyTrainer(l3_store, num_constraints=7)
    await trainer.load_trajectories(run_ids=["run_001", "run_002"])
    summary = trainer.train_policy()
    trainer.save_policy(Path("models/context_policy.pt"))
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from experiments.policy.context_policy import ContextPolicy
from experiments.policy.trajectory_collector import TrajectoryCollector

if TYPE_CHECKING:
    from agentos.memory.l3_structured import L3StructuredStore

logger = logging.getLogger(__name__)


class PolicyTrainer:
    """
    Coordinates trajectory loading and policy training.

    Thin wrapper that connects TrajectoryCollector (data source)
    with ContextPolicy (learner).
    """

    def __init__(
        self,
        l3: "L3StructuredStore",
        num_constraints: int = 7,
        run_id: str = "trainer",
    ) -> None:
        """Initialize with L3 store and task constraint count."""
        self._collector = TrajectoryCollector(l3, run_id=run_id)
        self._policy = ContextPolicy(num_constraints=num_constraints)
        self._trajectories: list = []

    async def load_trajectories(
        self,
        run_ids: list[str] | None = None,
    ) -> int:
        """
        Load trajectory steps from SQLite.
        Returns number of steps loaded.
        """
        self._trajectories = await self._collector.load_trajectories(run_ids)
        n_violated = sum(1 for s in self._trajectories if s.violated_constraint)
        n_clean = len(self._trajectories) - n_violated
        logger.info(f"Loaded {len(self._trajectories)} trajectory steps")
        logger.info(f"  Violated: {n_violated}  Clean: {n_clean}")
        return len(self._trajectories)

    def train_policy(
        self,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> dict:
        """
        Train the context policy on loaded trajectories.
        Returns training summary.
        """
        if not self._trajectories:
            raise ValueError(
                "No trajectories loaded. Call load_trajectories() first."
            )
        return self._policy.train(
            self._trajectories,
            epochs=epochs,
            batch_size=batch_size,
        )

    def save_policy(self, path: Path) -> None:
        """Save trained policy weights to disk."""
        self._policy.save(path)

    def get_policy(self) -> ContextPolicy:
        """Return the trained policy for use in experiments."""
        return self._policy
