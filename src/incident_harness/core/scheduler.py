"""Bounded evidence collection and coordinator-owned optimistic arbitration."""
import asyncio
import json
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, localcontext
from functools import partial
from typing import Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from incident_harness.config import BudgetLimits
from .loop import ReplayState, ToolExecutionError, ToolExecutor, assistant_message, replay
from .json_answer import parse_answer
from .models import AppliedPatch, BudgetExceededError, Event, EvidencePatch, TaskBudget
from .protocols import EvidenceStore, ModelBackend

T = TypeVar("T")
SOURCES = ("metrics", "logs", "traces")


@dataclass
class Job(Generic[T]):
    work: Callable[[], Awaitable[T]]
    timeout_s: float


@dataclass
class Outcome(Generic[T]):
    status: Literal["OK", "TIMEOUT", "DEGRADED"]
    value: T | None = None
    error: str | None = None


class Scheduler:
    def __init__(self, max_concurrency: int = 3):
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.capacity = max_concurrency
        self.permits = asyncio.Semaphore(max_concurrency)

    async def run(self, jobs: Iterable[Job[T]]) -> list[Outcome[T]]:
        queue = asyncio.Queue(maxsize=self.capacity)
        results = {}

        async def consume():
            while (item := await queue.get()) is not None:
                index, job = item
                await self.permits.acquire()
                try:
                    async with asyncio.timeout(job.timeout_s):
                        results[index] = Outcome("OK", await job.work())
                except TimeoutError:
                    results[index] = Outcome("TIMEOUT", error="TimeoutError")
                except Exception as error:
                    # One failed branch produces one result. Cancellation still propagates.
                    results[index] = Outcome("DEGRADED", error=type(error).__name__)
                finally:
                    self.permits.release()

        async with asyncio.TaskGroup() as group:
            for _ in range(self.capacity):
                group.create_task(consume())
            for index, job in enumerate(jobs):
                await queue.put((index, job))
            for _ in range(self.capacity):
                await queue.put(None)
        return [results[i] for i in range(len(results))]


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    service: str = Field(min_length=1, max_length=96)
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(min_length=1, max_length=400)


@dataclass
class Branch:
    model: ModelBackend
    execute_tool: ToolExecutor
    max_sub_steps: int = 4
    timeout_s: float = 30


async def collect(source: str, branch: Branch, budget: TaskBudget, parent: ReplayState,
                  run_id: str, target_key: str, version: int, store: EvidenceStore) -> EvidencePatch:
    # Copy the parent's static messages, goal and hard constraints, never sibling observations.
    prefix = deepcopy([m for m in parent.messages if m["role"] in ("system", "user")])
    prefix.append({"role": "user", "content":
        f"Collect {source} evidence for {target_key}. Use query_telemetry for {source} only. "
        'Return only JSON with these exact keys: {"service": "<exact_service_name>", '
        '"confidence": 0.8, "summary": "<short evidence summary>"}. '
        "Set confidence to a number from 0.0 to 1.0 and keep summary within 400 characters."})
    prefix[-1]["content"] += f" You have {budget.limits.max_steps} model turns including the final JSON finding."
    tools = deepcopy(parent.tools)
    messages = prefix.copy()
    handles = set()
    observed = False
    for turn in range(budget.limits.max_steps):
        if turn == budget.limits.max_steps - 1:
            messages.append({"role": "user", "content": "<system-reminder>Final turn. Stop calling tools "
                             "and return only the JSON finding with service, confidence and summary.</system-reminder>"})
        response = await branch.model.complete(messages, budget, tools=tools)
        await store.append_trace(run_id, {"agent": source, "operation": "chat", "step": budget.steps,
                                          "answer": response.content, "usage": response.usage.model_dump(mode="json")})
        if not response.tool_calls:
            if not observed:
                raise ToolExecutionError("no telemetry evidence")
            finding = parse_answer(Finding, response.content or "")
            return EvidencePatch(patch_id=uuid4().hex, run_id=run_id, target_key=target_key,
                                 worker_id=source, base_version=version, content=finding.model_dump())
        observation_limit = min(1800, 7200 // len(response.tool_calls))
        messages.append(assistant_message(response))
        for call in response.tool_calls:
            try:
                local_query = call.name == "query_telemetry" and call.arguments.get("source") == source
                local_page = call.name == "read_handle" and call.arguments.get("handle_id") in handles
                if not (local_query or local_page):
                    raise ToolExecutionError("tool outside assigned evidence source")
                observation = await branch.execute_tool(call)
                payload = json.loads(observation)
                if isinstance(payload, dict) and "handle_id" in payload:
                    handles.add(payload["handle_id"])
                observed |= bool(payload.get("rows", payload) if isinstance(payload, dict) else payload)
                tool_error = {}
            except ToolExecutionError as error:
                observation = json.dumps({"error": str(error)})
                tool_error = {"error_type": type(error).__name__}
            await store.append_trace(run_id, {"agent": source, "operation": "execute_tool", "tool_name": call.name,
                                              "step": budget.steps, "call_id": call.id, **tool_error})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": observation[:observation_limit]})
    raise BudgetExceededError("sub-agent step limit reached")


def decision(findings: dict[str, Finding]) -> dict:
    weights = defaultdict(Decimal)
    for finding in findings.values():
        weights[finding.service] += Decimal(str(finding.confidence))
    ranked = sorted(weights, key=lambda name: (-weights[name], name))
    if not ranked or (len(ranked) > 1 and weights[ranked[0]] == weights[ranked[1]]):
        return {"service": None, "confidence": 0.0}
    return {"service": ranked[0], "confidence": float(weights[ranked[0]] / len(SOURCES))}


def synthesis(findings: dict[str, Finding]) -> dict:
    strongest = max((f.confidence for f in findings.values()), default=0.0)
    return {"highest_confidence": strongest,
            "conflicting_services": len({f.service for f in findings.values()}) > 1,
            "needs_human": strongest < (0.7 if len(findings) < 2 else 0.5)}


def reviewed(patch: EvidencePatch, history: list[AppliedPatch], cross_modal: bool = False) -> EvidencePatch:
    findings = {p.worker_id: Finding.model_validate(p.content["finding"]) for p in history}
    findings[patch.worker_id] = Finding.model_validate(patch.content)
    return patch.model_copy(update={
        "base_version": history[-1].new_version if history else 0,
        "content": {"finding": patch.content, "decision": synthesis(findings) if cross_modal else decision(findings),
                    "sources": sorted(findings), "submitted_base_version": patch.base_version},
    })


class Coordinator:
    def __init__(self, store: EvidenceStore, confidence_threshold: float = 0.5, *, cross_modal_synthesis: bool = False):
        self.store = store
        self.scheduler = Scheduler()
        self.confidence_threshold = confidence_threshold
        self.cross_modal = cross_modal_synthesis
        self.review_lock = asyncio.Lock()

    async def _submit(self, patch: EvidencePatch, snapshot: list[AppliedPatch]) -> None:
        if await self.store.apply_patch(reviewed(patch, snapshot, self.cross_modal)):
            return
        async with self.review_lock:
            while True:
                latest = await self.store.patches(patch.run_id, patch.target_key)
                if await self.store.apply_patch(reviewed(patch, latest, self.cross_modal)):
                    return

    async def investigate(self, run_id: str, target_key: str, branches: dict[str, Branch], *,
                          share_steps: bool = False) -> dict:
        parent = replay(await self.store.events(run_id))
        snapshot = await self.store.patches(run_id, target_key)
        version = snapshot[-1].new_version if snapshot else 0
        available = parent.budget.limits.max_cny - parent.budget.spent_cny - parent.budget.reserved_cny
        with localcontext() as ctx:
            ctx.rounding = ROUND_DOWN
            allowance = max(Decimal(0), available) / len(SOURCES)
        # Reserve one coordinator turn before splitting the task's remaining model calls.
        per_source = max(0, parent.budget.limits.max_steps - parent.budget.steps - 1) // len(SOURCES)
        budgets = {s: TaskBudget(BudgetLimits(
            max_steps=min(branches[s].max_sub_steps, per_source) if share_steps else branches[s].max_sub_steps,
            max_cny=allowance)) for s in SOURCES}
        outcomes = await self.scheduler.run(
            Job(partial(collect, s, branches[s], budgets[s], parent, run_id, target_key, version, self.store), branches[s].timeout_s)
            for s in SOURCES
        )
        patches = [o.value for o in outcomes if o.value is not None]
        async with asyncio.TaskGroup() as group:
            for patch in patches:
                group.create_task(self._submit(patch, snapshot))
        findings = {p.worker_id: Finding.model_validate(p.content) for p in patches}
        if self.cross_modal:
            assessment = synthesis(findings)
            needs_human = assessment["needs_human"]
            assessment["instruction"] = ("Infer the causal root service from the findings. Distinguish direct resource "
                                         "anomalies from downstream symptoms and reconcile disagreements. Decide now "
                                         "or make one or two targeted checks, then return the root_service JSON.")
        else:
            assessment = decision(findings)
            needs_human = assessment["service"] is None or assessment["confidence"] < self.confidence_threshold
        review = {**assessment, "target_key": target_key,
                  "findings": {s: f.model_dump() for s, f in findings.items()},
                  "branches": {s: {"status": o.status, "error": o.error, "steps": budgets[s].steps}
                               for s, o in zip(SOURCES, outcomes)}}
        if needs_human:
            parent.run.status = "WAITING_APPROVAL"
        parent.budget.spent_cny += sum(b.spent_cny for b in budgets.values())
        parent.budget.reserved_cny += sum(b.reserved_cny for b in budgets.values())
        if share_steps:
            parent.run.step_count = parent.budget.steps + sum(b.steps for b in budgets.values())
        parent.run.budget_spent_cny = parent.budget.spent_cny
        event = Event(run_id=run_id, event_type="EVIDENCE_REVIEWED", payload={
            "review": review, "status": parent.run.status, "steps": parent.run.step_count,
            "spent_cny": str(parent.budget.spent_cny), "reserved_cny": str(parent.budget.reserved_cny),
        })
        await self.store.save_run(parent.run, [event])
        return event.payload
