from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, JsonValue, NonNegativeInt

from incident_harness.config import BudgetLimits

Payload = dict[str, JsonValue]
PermissionTier = Literal["read_only", "sandbox_exec", "mutating_approval_required"]


class UsageMetrics(BaseModel):
    prompt_cache_hit_tokens: NonNegativeInt
    prompt_cache_miss_tokens: NonNegativeInt
    completion_tokens: NonNegativeInt
    cost_cny: Decimal = Field(ge=0)
    latency_ms: float = Field(ge=0)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: Payload


class ModelResponse(BaseModel):
    content: str | None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: UsageMetrics


class Run(BaseModel):
    run_id: str
    task_id: str
    status: Literal["RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "WAITING_APPROVAL"]
    config: Payload
    step_count: NonNegativeInt = 0
    budget_spent_cny: Decimal = Field(default=Decimal(0), ge=0)


class Step(BaseModel):
    run_id: str
    step_id: str
    response: ModelResponse


class Event(BaseModel):
    seq_id: int | None = None
    run_id: str
    step_id: str | None = None
    event_type: str
    payload: Payload
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EvidencePatch(BaseModel):
    patch_id: str
    run_id: str
    worker_id: str
    target_key: str
    base_version: NonNegativeInt
    content: Payload


class AppliedPatch(EvidencePatch):
    new_version: int
    status: Literal["APPLIED"]


class ActionReceipt(BaseModel):
    idempotency_key: str
    run_id: str
    step_id: str
    action_name: str
    args_hash: str
    status: Literal["PENDING", "COMMITTED", "FAILED"]
    result: Payload | None = None


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class TaskBudget:
    """One task on one event loop. Outstanding reservations count toward the cap."""

    limits: BudgetLimits
    steps: int = 0
    spent_cny: Decimal = Decimal(0)
    reserved_cny: Decimal = Decimal(0)

    def reserve(self, upper_bound: Decimal) -> None:
        if self.steps >= self.limits.max_steps:
            raise BudgetExceededError("step limit reached")
        if self.spent_cny + self.reserved_cny + upper_bound > self.limits.max_cny:
            raise BudgetExceededError("insufficient CNY budget")
        self.steps += 1
        self.reserved_cny += upper_bound

    def settle(self, reservation: Decimal, actual: Decimal) -> None:
        self.reserved_cny -= reservation
        self.spent_cny += actual
        if actual > reservation:
            raise BudgetExceededError("provider charge exceeded configured upper bound")
