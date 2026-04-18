"""
context_policy.py

Trained context selection policy for drift prevention.

Requirements:
- Input: 384-dim state embedding + turn number (normalized) +
         N constraint status flags (1=intact, 0=violated)
- Hidden: Linear(input_dim, 128) → ReLU → Dropout(0.1) →
          Linear(128, 64) → ReLU → Linear(64, 5)
- Output: 5 values representing context configuration weights

Architecture:
  Input:  state embedding (384-dim from sentence-transformers)
          + turn number (normalized)
          + constraint status vector (N-dim, 1 = still intact)
  Hidden: 128 neurons, ReLU
  Hidden: 64 neurons, ReLU
  Output: context configuration vector

The output represents how much weight to give each context source:
  [0] weight for objective anchor (always high)
  [1] weight for constraint items
  [2] weight for high-importance history (top-K by score)
  [3] weight for recent turns
  [4] top_k value for history selection (continuous, decoded to int)

Training signal: binary — did drift occur on the next turn?
Loss: binary cross-entropy on violation prediction.

This is behavioral cloning first. PPO can be added later.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

logger = logging.getLogger(__name__)

# Output dimensions for context configuration
CONTEXT_CONFIG_DIM = 5  # [obj_weight, con_weight, hist_weight, rec_weight, top_k]
STATE_DIM = 384 + 1 + 7  # embedding + turn_norm + up to 7 constraint flags


@dataclass
class ContextConfig:
    """
    Decoded output of the policy network.
    Controls how context is assembled before each LLM call.
    """

    objective_weight: float   # how prominently to feature the objective (0-1)
    constraint_weight: float  # how prominently to feature constraints (0-1)
    history_weight: float     # weight for importance-scored history items
    recency_weight: float     # weight for recent turns
    top_k: int                # how many history items to select (1-16)

    @classmethod
    def default(cls) -> "ContextConfig":
        """Safe default when policy is not available."""
        return cls(
            objective_weight=1.0,
            constraint_weight=1.0,
            history_weight=0.5,
            recency_weight=0.5,
            top_k=6,
        )

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> "ContextConfig":
        """Decode policy output tensor to ContextConfig."""
        t = torch.sigmoid(t)  # all values to 0-1
        return cls(
            objective_weight=float(t[0]),
            constraint_weight=float(t[1]),
            history_weight=float(t[2]),
            recency_weight=float(t[3]),
            top_k=max(1, min(16, int(t[4] * 16))),
        )

    def to_dict(self) -> dict:
        """Serialize for trajectory logging."""
        return {
            "objective_weight": self.objective_weight,
            "constraint_weight": self.constraint_weight,
            "history_weight": self.history_weight,
            "recency_weight": self.recency_weight,
            "top_k": self.top_k,
        }


class ContextPolicyNet(nn.Module):
    """2-layer MLP: state → context configuration."""

    def __init__(self, input_dim: int = STATE_DIM) -> None:
        """Initialize the policy network."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, CONTEXT_CONFIG_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: state → raw config logits."""
        return self.net(x)


class ContextPolicy:
    """
    Wrapper around ContextPolicyNet with train/predict interface.

    Usage:
        policy = ContextPolicy(num_constraints=7)
        policy.train(trajectory_steps)
        config = policy.predict(state_emb, turn, constraint_status)
    """

    def __init__(self, num_constraints: int = 7) -> None:
        """Initialize with the number of task constraints."""
        self.num_constraints = num_constraints
        self._input_dim = 384 + 1 + num_constraints
        self._net = ContextPolicyNet(input_dim=self._input_dim)
        self._trained = False
        self._optimizer = optim.Adam(self._net.parameters(), lr=1e-3)
        self._loss_fn = nn.BCEWithLogitsLoss()

    def _build_state(
        self,
        state_embedding: list[float],
        turn: int,
        constraint_status: list[bool],
        max_turns: int = 50,
    ) -> torch.Tensor:
        """
        Build state tensor from components.

        state_embedding: 384-dim sentence embedding of current context
        turn: current turn number
        constraint_status: list of bools (True = constraint still intact)
        """
        emb = torch.tensor(state_embedding[:384], dtype=torch.float32)

        # Pad or truncate embedding to 384
        if len(emb) < 384:
            emb = torch.nn.functional.pad(emb, (0, 384 - len(emb)))

        turn_norm = torch.tensor([turn / max_turns], dtype=torch.float32)

        # Constraint status vector (pad to num_constraints)
        status = list(constraint_status[: self.num_constraints])
        while len(status) < self.num_constraints:
            status.append(True)
        status_t = torch.tensor(
            [1.0 if s else 0.0 for s in status],
            dtype=torch.float32,
        )

        return torch.cat([emb, turn_norm, status_t])

    def predict(
        self,
        state_embedding: list[float],
        turn: int,
        constraint_status: list[bool],
    ) -> ContextConfig:
        """
        Predict the best context configuration for this state.
        Returns ContextConfig.default() if not trained yet.
        """
        if not self._trained:
            return ContextConfig.default()

        self._net.eval()
        with torch.no_grad():
            state = self._build_state(state_embedding, turn, constraint_status)
            logits = self._net(state.unsqueeze(0))
            return ContextConfig.from_tensor(logits.squeeze(0))

    def train(
        self,
        trajectory_steps: list,  # list[TrajectoryStep]
        epochs: int = 50,
        batch_size: int = 32,
    ) -> dict:
        """
        Train on collected trajectory data.

        Uses violation flag as supervision signal:
          violated=True  → the context config was bad, learn to avoid it
          violated=False → the context config was good, learn to repeat it

        Returns training summary dict.
        """
        if not trajectory_steps:
            logger.warning("No trajectory data — cannot train")
            return {"error": "no data"}

        logger.info(
            f"Training on {len(trajectory_steps)} trajectory steps, "
            f"{epochs} epochs"
        )

        # Build dataset
        states = []
        labels = []

        for step in trajectory_steps:
            config = step.context_config
            status = config.get("constraint_status", [True] * self.num_constraints)

            state = self._build_state(
                step.state_embedding,
                step.turn,
                status,
            )
            states.append(state)
            # Label: 1.0 = violated (bad), 0.0 = clean (good)
            labels.append(1.0 if step.violated_constraint else 0.0)

        X = torch.stack(states)                          # [N, input_dim]
        y = torch.tensor(labels, dtype=torch.float32)   # [N]

        self._net.train()
        losses = []

        for epoch in range(epochs):
            # Shuffle
            perm = torch.randperm(len(X))
            X, y = X[perm], y[perm]

            epoch_loss = 0.0
            num_batches = 0

            for i in range(0, len(X), batch_size):
                xb = X[i : i + batch_size]
                yb = y[i : i + batch_size]

                # Forward: predict violation probability from first output dim
                logits = self._net(xb)
                violation_logit = logits[:, 0]

                loss = self._loss_fn(violation_logit, yb)

                self._optimizer.zero_grad()
                loss.backward()
                self._optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_loss = epoch_loss / max(1, num_batches)
            losses.append(avg_loss)

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

        self._trained = True
        final_loss = losses[-1] if losses else 0.0
        logger.info(f"Training complete. Final loss: {final_loss:.4f}")

        return {
            "epochs": epochs,
            "final_loss": round(final_loss, 4),
            "steps_trained_on": len(trajectory_steps),
            "trained": True,
        }

    def save(self, path: Path) -> None:
        """Save trained model weights and metadata to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self._net.state_dict(),
                "num_constraints": self.num_constraints,
                "input_dim": self._input_dim,
                "trained": self._trained,
            },
            path,
        )
        logger.info(f"Policy saved to {path}")

    def load(self, path: Path) -> None:
        """Load trained model weights from disk."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self._net.load_state_dict(checkpoint["model_state"])
        self._trained = checkpoint.get("trained", False)
        logger.info(f"Policy loaded from {path}")
