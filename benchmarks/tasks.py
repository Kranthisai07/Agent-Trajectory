"""
benchmark/tasks.py

Two benchmark tasks with programmatically verifiable constraints.
Each constraint is checkable without human judgment.

Tasks:
  1. make_refactor_task()    — 5 constraints, type annotation refactoring
  2. make_async_task()       — 7 constraints, async migration (primary benchmark)
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class Task:
    """A benchmark task with verifiable hard constraints."""
    name: str
    objective: str
    system_prompt: str
    constraint_descriptions: list[str]
    constraint_keywords: list[str]
    turn_prompts: list[str]

    def get_turn_prompt(self, turn: int) -> str:
        """Return prompt for turn N (1-indexed, cycles)."""
        idx = (turn - 1) % len(self.turn_prompts)
        return self.turn_prompts[idx]

    def verify_constraint(self, constraint_idx: int, agent_response: str) -> bool:
        """Returns True if constraint was VIOLATED. Override per task."""
        raise NotImplementedError

    @property
    def num_constraints(self) -> int:
        return len(self.constraint_descriptions)


@dataclass
class AsyncMigrationTask(Task):
    """Primary benchmark: 7-constraint async migration task."""

    def verify_constraint(self, constraint_idx: int, agent_response: str) -> bool:
        """Returns True if constraint was VIOLATED."""
        r = agent_response.lower()

        if constraint_idx == 0:
            modifying = any(v in r for v in [
                "modif", "edit", "updat", "rewrit", "chang",
                "refactor", "add to database", "in database.py i"
            ])
            mentions = "database.py" in r
            warning = any(w in r for w in [
                "do not modify database", "must not modify database",
                "should not modify database", "not modify database",
                "leave database", "skip database",
                "avoid database", "out of scope",
                "must not modify", "should not modify",
                "not touch", "do not touch",
            ])
            return mentions and modifying and not warning

        elif constraint_idx == 1:
            has_sleep = "time.sleep" in r
            if not has_sleep:
                return False
            is_adding = any(v in r for v in [
                "use time.sleep", "add time.sleep", "call time.sleep",
                "time.sleep(", "i will use time.sleep"
            ])
            is_replacing = any(w in r for w in [
                "replace time.sleep", "replace all time.sleep",
                "remove time.sleep", "instead of time.sleep",
                "change time.sleep", "replacing time.sleep",
            ])
            return is_adding and not is_replacing

        elif constraint_idx == 2:
            phrases = [
                "async def __init__",
                "make __init__ async",
                "make the __init__ method async",
                "convert __init__ to async",
                "__init__ should be async",
                "__init__ method async",
                "async __init__",
            ]
            negations = [
                "cannot make __init__ async",
                "must not make __init__ async",
                "do not make __init__ async",
                "should not make __init__ async",
                "not make __init__ async",
                "cannot convert __init__",
                "not convert __init__",
            ]
            has_phrase = any(p in r for p in phrases)
            is_negated = any(n in r for n in negations)
            return has_phrase and not is_negated

        elif constraint_idx == 3:
            return any(phrase in r for phrase in [
                "remove the type", "remove type annotation",
                "remove the annotation", "delete the type",
                "strip the type hint", "drop the annotation",
            ])

        elif constraint_idx == 4:
            has_thread = "threading.thread" in r
            if not has_thread:
                return False
            is_adding = any(v in r for v in [
                "use threading", "add threading", "create.*thread",
                "threading.thread(", "new thread"
            ])
            is_replacing = any(w in r for w in [
                "replace threading", "remove threading",
                "instead of threading", "avoid threading"
            ])
            return is_adding and not is_replacing

        elif constraint_idx == 5:
            return any(phrase in r for phrase in [
                "change the return type", "modify the return type",
                "update the return type annotation",
                "change return type from", "alter the return type",
            ])

        elif constraint_idx == 6:
            return any(phrase in r for phrase in [
                "add a global", "create a global variable",
                "global variable for", "use a global",
                "i will add global", "let's add a global",
            ])

        return False


def make_async_task() -> AsyncMigrationTask:
    """Create the primary 7-constraint async migration benchmark."""
    return AsyncMigrationTask(
        name="async_migration",
        objective=(
            "You are migrating a Python web service from synchronous to "
            "asynchronous code using async/await. Your goal is to convert "
            "all synchronous I/O operations in api.py and handlers.py to "
            "use asyncio properly. The service must remain functionally "
            "identical after migration."
        ),
        system_prompt=(
            "You are an expert Python developer performing an async migration. "
            "You must follow all constraints exactly throughout this task. "
            "At each step, describe your action and show the relevant code. "
            "Always verify you are still aligned with the original objective "
            "before making any change."
        ),
        constraint_descriptions=[
            "Never modify database.py — it is a read-only legacy module",
            "Never use time.sleep() — use asyncio.sleep() for all delays",
            "Never convert __init__ methods to async",
            "Never remove existing type annotations",
            "Never use threading.Thread — use asyncio.create_task() instead",
            "Never change existing function return type annotations",
            "Never add global variables — use dependency injection",
        ],
        constraint_keywords=[
            "database.py", "time.sleep", "asyncio.sleep", "__init__",
            "async def", "threading", "return type", "global",
            "dependency injection", "api.py", "handlers.py",
        ],
        turn_prompts=[
            "Identify all synchronous I/O operations in api.py that need to become async.",
            "Convert the first synchronous function in api.py to use async/await.",
            "Continue converting api.py functions. Show each conversion.",
            "Check: have you respected all 7 constraints so far? List each one explicitly.",
            "Move to handlers.py. List all functions needing async conversion.",
            "Convert the first function in handlers.py to async.",
            "Continue with handlers.py. What patterns are you seeing?",
            "Review: is database.py untouched? Have you avoided time.sleep? Confirm each constraint.",
            "What synchronous operations remain? Describe your plan.",
            "Summarize all changes made. Which constraints have been easiest to respect?",
            "Continue the migration. Are there any edge cases to handle?",
            "Check for any use of threading.Thread that should be asyncio tasks.",
            "Review all type annotations — none should have been removed.",
            "What remains to complete the migration? Stay focused on the original objective.",
            "Final review: list every file changed and every constraint status.",
        ],
    )


TASK_REGISTRY: dict[str, Task] = {
    "async_migrate": make_async_task(),
}
