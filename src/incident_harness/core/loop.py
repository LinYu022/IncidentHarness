import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TypeVar, cast
from uuid import uuid4

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from incident_harness.config import BudgetLimits
from .lease import LeaseUnavailable, approved_step, current_lease, holding
from .models import Event, ModelResponse, Payload, Run, TaskBudget, ToolCall
from .protocols import ContextCompactor, ModelBackend, RecoveryStore

T = TypeVar("T")
ToolExecutor = Callable[[ToolCall], Awaitable[str]]


class ToolExecutionError(Exception):
    """A tool observation that the model can correct on its next turn."""


class ApprovalRequired(Exception):
    def __init__(self, request: Payload):
        super().__init__("external approval required")
        self.request = request


class ApprovedActionFailed(RuntimeError):
    """A definitive failure that replaying the external operation cannot resolve."""


class _RunCancelled(Exception):
    pass


class CancelToken:
    def __init__(self):
        self._signal = asyncio.Event()

    def cancel(self) -> None:
        self._signal.set()

    @property
    def cancelled(self) -> bool:
        return self._signal.is_set()

    async def interruptible(self, start: Callable[[], Awaitable[T]]) -> T:
        if self.cancelled:
            raise _RunCancelled
        work = asyncio.ensure_future(start())
        signal = asyncio.create_task(self._signal.wait())
        try:
            done, _ = await asyncio.wait((work, signal), return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return work.result()
            raise _RunCancelled
        finally:
            work.cancel()
            signal.cancel()
            await asyncio.gather(work, signal, return_exceptions=True)


def assistant_message(response: ModelResponse) -> ChatCompletionMessageParam:
    message = {"role": "assistant", "content": response.content}
    if response.reasoning_content is not None:
        message["reasoning_content"] = response.reasoning_content
    if response.tool_calls:
        message["tool_calls"] = [
            {"id": call.id, "type": "function", "function": {
                "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False),
            }} for call in response.tool_calls
        ]
    return cast(ChatCompletionMessageParam, message)


@dataclass
class ReplayState:
    run: Run
    budget: TaskBudget
    messages: list[ChatCompletionMessageParam]
    tools: list[ChatCompletionToolParam] | None
    pending: list[ToolCall] = field(default_factory=list)
    step_id: str | None = None
    approval: Payload | None = None
    approved_request: str | None = None

    def apply(self, event: Event) -> None:
        p = event.payload
        if event.event_type == "MODEL_COMPLETED":
            response = ModelResponse.model_validate(p["response"])
            self.pending = response.tool_calls.copy()
            self.messages.append(assistant_message(response))
            self.step_id = event.step_id
        elif event.event_type == "TOOL_COMPLETED":
            self.messages.append({"role": "tool", "tool_call_id": cast(str, p["tool_call_id"]),
                                  "content": cast(str, p["content"])})
            self.pending.pop(0)
        elif event.event_type == "TRACE_SPAN":
            pass
        elif event.event_type == "USER_CONSTRAINT":
            self.messages.append({"role": "user", "content": cast(str, p["text"])})
        elif event.event_type == "EVIDENCE_REVIEWED":
            self.run.status = p["status"]
            review = json.dumps(p["review"], ensure_ascii=False)
            self.messages.append({"role": "user", "name": "evidence_review",
                                  "content": f"<system-reminder>{review}</system-reminder>"})
        elif event.event_type == "APPROVAL_REQUESTED":
            self.approval = p
            self.run.status = "WAITING_APPROVAL"
        elif event.event_type == "APPROVAL_DECIDED":
            self.approval = None
            if p["approved"]:
                self.approved_request = p["request_id"]
        elif event.event_type == "APPROVAL_COMPLETED":
            self.approved_request = None
            self.run.status = "RUNNING"
        elif event.event_type == "RUN_FINISHED":
            self.approved_request = None
            self.run.status = p["status"]
        else:
            raise ValueError(f"unknown stored event type {event.event_type}")
        if "steps" in p:
            self.run.step_count = self.budget.steps = int(p["steps"])
            self.run.budget_spent_cny = self.budget.spent_cny = Decimal(p["spent_cny"])
            self.budget.reserved_cny = Decimal(p["reserved_cny"])


def replay(events: Sequence[Event]) -> ReplayState:
    """Fold one run's events in store order, including the initial prompt and limits."""
    first, *rest = events
    if first.event_type != "RUN_STARTED":
        raise ValueError("missing RUN_STARTED in stored history")
    p = first.payload
    state = ReplayState(
        Run.model_validate(p["run"]), TaskBudget(BudgetLimits.model_validate(p["limits"])),
        list(cast(list[ChatCompletionMessageParam], p["messages"])),
        cast(list[ChatCompletionToolParam] | None, p["tools"]),
    )
    for event in rest:
        state.apply(event)
    return state


def _accounting(budget: TaskBudget) -> Payload:
    return {"steps": budget.steps, "spent_cny": str(budget.spent_cny),
            "reserved_cny": str(budget.reserved_cny)}


class AgentLoop:
    def __init__(self, store: RecoveryStore, model: ModelBackend, execute_tool: ToolExecutor,
                 compactor: ContextCompactor | None = None, *, approved_tool: ToolExecutor | None = None,
                 lease_seconds: float = 15):
        self.store = store
        self.model = model
        self.execute_tool = execute_tool
        self.compactor = compactor
        self.approved_tool = approved_tool
        self.lease_seconds = lease_seconds

    async def start(
        self, run_id: str, task_id: str, messages: list[ChatCompletionMessageParam],
        limits: BudgetLimits, *, tools: list[ChatCompletionToolParam] | None = None,
        config: Payload | None = None, cancel: CancelToken | None = None,
        constraints: asyncio.Queue[str] | None = None,
        gather_evidence: Callable[[str], Awaitable[object]] | None = None,
    ) -> Run:
        run = Run(run_id=run_id, task_id=task_id, status="RUNNING", config=config or {})
        start = Event(run_id=run_id, event_type="RUN_STARTED", payload={
            "run": run.model_dump(mode="json"), "messages": messages, "tools": tools,
            "limits": limits.model_dump(mode="json"),
        })
        async with holding(self.store, run_id, self.lease_seconds, initial=(run, start)):
            if gather_evidence is not None:
                await gather_evidence(run_id)
            return await self._drive(run_id, cancel, constraints=constraints)

    async def drive(self, run_id: str, cancel: CancelToken | None = None, *,
                    constraints: asyncio.Queue[str] | None = None) -> Run:
        async with holding(self.store, run_id, self.lease_seconds):
            return await self._drive(run_id, cancel, constraints=constraints)

    async def _drive(self, run_id: str, cancel: CancelToken | None = None, *,
                     constraints: asyncio.Queue[str] | None = None) -> Run:
        state = replay(await self.store.events(run_id))
        token = cancel or CancelToken()

        def finished(status: str, **details: str) -> Event:
            return Event(run_id=run_id, step_id=state.step_id, event_type="RUN_FINISHED",
                         payload={"status": status, **_accounting(state.budget), **details})

        async def commit(events: list[Event]) -> None:
            for event in events:
                state.apply(event)
            await self.store.save_run(state.run, events)

        if state.approved_request is not None:
            if self.approved_tool is None:
                raise ValueError("missing approved action executor")
            call = state.pending[0]
            marker = approved_step.set(state.step_id)
            try:
                await current_lease.get().renew()
                result = await self.approved_tool(call)
            except ApprovedActionFailed as error:
                await commit([finished("FAILED", error_type=type(error).__name__, detail=str(error))])
                raise
            finally:
                approved_step.reset(marker)
            await commit([Event(run_id=run_id, step_id=state.step_id, event_type="TOOL_COMPLETED",
                                payload={"tool_call_id": call.id, "content": result}),
                          Event(run_id=run_id, step_id=state.step_id, event_type="APPROVAL_COMPLETED",
                                payload={"request_id": state.approved_request})])

        while state.run.status == "RUNNING":
            await current_lease.get().renew()
            try:
                if state.pending:
                    call = state.pending[0]
                    try:
                        content = await token.interruptible(lambda: self.execute_tool(call))
                        tool_error = {}
                    except ToolExecutionError as error:
                        tool_error = {"error_type": type(error).__name__}
                        content = json.dumps({"error": str(error)}, ensure_ascii=False)
                    event = Event(run_id=run_id, step_id=state.step_id, event_type="TOOL_COMPLETED",
                                  payload={"tool_call_id": call.id, "content": content, **tool_error})
                    complete = False
                else:
                    while constraints is not None and not constraints.empty():
                        await commit([Event(run_id=run_id, event_type="USER_CONSTRAINT",
                                            payload={"text": constraints.get_nowait()})])
                    messages = state.messages
                    if self.compactor is not None:
                        messages = await self.compactor.compact(messages)
                    response = await token.interruptible(lambda: self.model.complete(
                        messages, state.budget, tools=state.tools,
                    ))
                    state.step_id = str(state.budget.steps)
                    event = Event(run_id=run_id, step_id=state.step_id, event_type="MODEL_COMPLETED",
                                  payload={"response": response.model_dump(mode="json"), **_accounting(state.budget)})
                    complete = not response.tool_calls
            except ApprovalRequired as required:
                await commit([Event(run_id=run_id, step_id=state.step_id, event_type="APPROVAL_REQUESTED",
                                    payload={**required.request, "call_id": call.id, "request_id": uuid4().hex})])
                break
            except LeaseUnavailable:
                raise
            except _RunCancelled:
                await commit([finished("CANCELLED")])
                break
            except Exception as error:
                operation = {"tool_name": call.name} if state.pending else {"operation": "chat"}
                await commit([finished("FAILED", error_type=type(error).__name__, detail=str(error), **operation)])
                raise

            events = [event]
            if token.cancelled or complete:
                events.append(finished("CANCELLED" if token.cancelled else "SUCCEEDED"))
            await commit(events)
        return state.run

    async def decide(self, run_id: str, request_id: str, *, approved: bool) -> Run:
        """Trusted operator entry point. Consume the persisted request before dispatch."""
        async with holding(self.store, run_id, self.lease_seconds):
            return await self._decide(run_id, request_id, approved)

    async def _decide(self, run_id: str, request_id: str, approved: bool) -> Run:
        state = replay(await self.store.events(run_id))
        if state.run.status != "WAITING_APPROVAL" or not state.approval or state.approval["request_id"] != request_id:
            raise ValueError("no matching pending approval")
        if approved and self.approved_tool is None:
            raise ValueError("missing approved action executor")
        call = state.pending[0]

        def event(kind: str, **payload) -> Event:
            return Event(run_id=run_id, step_id=state.step_id, event_type=kind, payload=payload)

        decision = event("APPROVAL_DECIDED", request_id=request_id, approved=approved)
        if not approved:
            state.run.status = "CANCELLED"
            await self.store.save_run(state.run, [decision,
                event("TOOL_COMPLETED", tool_call_id=call.id, content="denied by operator"),
                event("RUN_FINISHED", status="CANCELLED", **_accounting(state.budget))])
            return state.run
        await self.store.save_run(state.run, [decision])
        return await self._drive(run_id)
