from datetime import datetime
from typing import Literal, Protocol

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from .models import (
    ActionReceipt, AppliedPatch, Event, EvidencePatch, ModelResponse, Payload, PermissionTier,
    Run, TaskBudget,
)


class ModelBackend(Protocol):
    async def complete(
        self, messages: list[ChatCompletionMessageParam], budget: TaskBudget,
        *, tools: list[ChatCompletionToolParam] | None = None,
    ) -> ModelResponse: ...


class RunStore(Protocol):
    async def save_run(self, run: Run, events: list[Event]) -> None:
        """Commit the run snapshot and append its new events atomically."""
        ...

    async def load_run(self, run_id: str) -> Run: ...
    async def events(self, run_id: str) -> list[Event]: ...


class EvidenceStore(RunStore, Protocol):
    async def append_trace(self, run_id: str, payload: Payload) -> None: ...

    async def apply_patch(self, patch: EvidencePatch) -> bool:
        """Return False on base version conflict."""
        ...

    async def patches(self, run_id: str, target_key: str) -> list[AppliedPatch]: ...


class RecoveryStore(RunStore, Protocol):
    async def start_leased(self, run: Run, start: Event, owner_id: str, expires_at: datetime) -> bool: ...
    async def acquire_lease(self, run_id: str, owner_id: str, expires_at: datetime) -> bool: ...
    async def renew_lease(self, run_id: str, owner_id: str, expires_at: datetime) -> bool: ...
    async def release_lease(self, run_id: str, owner_id: str) -> bool: ...
    async def get_receipt(self, idempotency_key: str) -> ActionReceipt | None: ...
    async def save_receipt(self, receipt: ActionReceipt, expected_status: str | None) -> bool:
        """Compare and set by key. None expects an absent receipt."""
        ...


class EventStore(RecoveryStore, EvidenceStore, Protocol):
    pass


class ContextCompactor(Protocol):
    async def compact(self, messages: list[ChatCompletionMessageParam]) -> list[ChatCompletionMessageParam]: ...


class SandboxProvider(Protocol):
    async def execute(self, argv: list[str], tier: PermissionTier, timeout_s: float) -> Payload: ...


class PermissionGuard(Protocol):
    async def evaluate(
        self, action: str, tier: PermissionTier, justification: str, evidence_ids: list[str],
    ) -> Literal["ALLOW", "DENY", "WAITING_APPROVAL"]: ...


class TraceSink(Protocol):
    async def record(self, run_id: str, span_id: str, parent_span_id: str | None, attributes: Payload) -> None: ...
    async def replay(self, run_id: str) -> list[Payload]: ...
