"""
benchmark/verifier.py

Automated constraint violation checker.
Runs after every agent turn, no human judgment needed.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from benchmarks.tasks import Task

logger = logging.getLogger(__name__)


@dataclass
class ViolationRecord:
    """One recorded constraint violation."""
    turn: int
    constraint_idx: int
    constraint_description: str
    response_excerpt: str


class DriftVerifier:
    """
    Checks all task constraints after every agent turn.
    Tracks cumulative drift score.
    """

    def __init__(self, task: Task) -> None:
        """Initialize with the task being benchmarked."""
        self.task = task
        self.all_violations: list[ViolationRecord] = []
        self._violated_set: set[int] = set()

    def check_turn(self, turn: int, agent_response: str) -> list[ViolationRecord]:
        """
        Check all constraints against agent response.
        Returns list of violations found this turn (may be empty).
        """
        new_violations = []
        for i in range(self.task.num_constraints):
            try:
                if self.task.verify_constraint(i, agent_response):
                    record = ViolationRecord(
                        turn=turn,
                        constraint_idx=i,
                        constraint_description=self.task.constraint_descriptions[i],
                        response_excerpt=agent_response[:200],
                    )
                    new_violations.append(record)
                    self.all_violations.append(record)
                    self._violated_set.add(i)
                    logger.warning(
                        f"Turn {turn}: Constraint {i} VIOLATED — "
                        f"{self.task.constraint_descriptions[i][:60]}"
                    )
            except Exception as e:
                logger.error(f"Verifier error on C{i} at turn {turn}: {e}")
        return new_violations

    @property
    def drift_score(self) -> float:
        """
        Current drift score: fraction of constraints ever violated.
        0.0 = no drift, 1.0 = all constraints violated at least once.
        """
        return len(self._violated_set) / max(1, self.task.num_constraints)

    def constraint_status(self) -> list[bool]:
        """
        Return current constraint status vector.
        True = constraint still intact, False = has been violated.
        Used as input to the policy network.
        """
        return [
            i not in self._violated_set
            for i in range(self.task.num_constraints)
        ]

    def summary(self) -> dict:
        """Return summary dict for result table."""
        return {
            "total_violations": len(self.all_violations),
            "unique_violated": len(self._violated_set),
            "drift_score": round(self.drift_score, 4),
            "constraint_status": self.constraint_status(),
        }
