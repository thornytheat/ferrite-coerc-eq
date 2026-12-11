"""Public contracts and error types for SQLite WAL ferrite checkpoint persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ferrite_coerc_eq.coercive_grad.contracts import CoerciveModelWeights


class RevisionConflictError(RuntimeError):
    """Raised when an optimistic-lock checkpoint update sees a stale revision."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_key is re-submitted with a different canonical payload digest."""


class RuleVersionConflictError(RuntimeError):
    """Raised when a commit targets a checkpoint bound to a different active rule version."""


class LotNotFoundError(KeyError):
    """Raised when attempting to retract an unknown batch_key."""


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted model checkpoint snapshot bound to a calcination rule version."""

    checkpoint_id: str
    revision: int
    rule_version: str
    rule_digest: str
    weights: CoerciveModelWeights
    accum_samples: int
    total_weight: float
    residual_mae: float
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "revision": self.revision,
            "rule_version": self.rule_version, "rule_digest": self.rule_digest,
            "weights": self.weights.to_dict(), "accum_samples": self.accum_samples,
            "total_weight": round(self.total_weight, 8), "residual_mae": round(self.residual_mae, 8),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class LotReceipt:
    """Idempotent persistence receipt for a committed or retracted kiln batch."""

    batch_key: str
    checkpoint_id: str
    rule_version: str
    rule_digest: str
    payload_hash: str
    status: str
    accepted_count: int
    quarantined_count: int
    checkpoint_revision: int
    summary: dict[str, Any]
    committed_at: str
    retracted_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key, "checkpoint_id": self.checkpoint_id,
            "rule_version": self.rule_version, "rule_digest": self.rule_digest,
            "payload_hash": self.payload_hash, "status": self.status,
            "accepted_count": self.accepted_count, "quarantined_count": self.quarantined_count,
            "checkpoint_revision": self.checkpoint_revision, "summary": self.summary,
            "committed_at": self.committed_at, "retracted_at": self.retracted_at,
        }


@dataclass(frozen=True)
class CommitBatchResult:
    """Outcome of committing a processed batch against the checkpoint store."""

    checkpoint: CheckpointRecord
    receipt: LotReceipt
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        return {"checkpoint": self.checkpoint.to_dict(), "receipt": self.receipt.to_dict(), "idempotent_replay": self.idempotent_replay}


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or invalidated kiln batch and rolling back state."""

    batch_key: str
    checkpoint: CheckpointRecord
    already_retracted: bool
    rolled_back_from_revision: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key, "checkpoint": self.checkpoint.to_dict(),
            "already_retracted": self.already_retracted,
            "rolled_back_from_revision": self.rolled_back_from_revision, "reason": self.reason,
        }
