"""Allowlisted cluster operations; operator decisions have no model tool schema."""
import hashlib
import json
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from incident_harness.core.loop import ApprovalRequired, ApprovedActionFailed, ToolExecutionError
from incident_harness.core.lease import approved_step, current_lease
from incident_harness.core.models import ActionReceipt, Event, ToolCall
from incident_harness.core.protocols import PermissionGuard, SandboxProvider
from incident_harness.plugins.policy_guard import ACTION_TIERS


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Health(Arguments):
    service: Literal["gateway", "order", "inventory"]


class Command(Arguments):
    argv: list[str] = Field(min_length=1)
    timeout_s: float = Field(default=5, gt=0, le=30)


class Justification(Arguments):
    reason: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    expected_impact: str = Field(min_length=1)


class Restore(Health):
    expected_revision: int = Field(ge=0)
    justification: Justification


SCHEMAS = {"check_health": Health, "sandbox_exec": Command, "restore_service": Restore}
TOOLS = [{"type": "function", "function": {"name": name, "parameters": schema.model_json_schema()}}
         for name, schema in SCHEMAS.items()]


class Remediation:
    """Bind one tool session to one run and a trusted map of local service URLs."""
    def __init__(self, urls: dict[str, str], guard: PermissionGuard, sandbox: SandboxProvider):
        self.urls = urls
        self.guard = guard
        self.sandbox = sandbox
        self.observations: dict[str, tuple[str, int]] = {}

    def rebuild_observations(self, events: list[Event]) -> None:
        self.observations.clear()
        health_calls = set()
        for event in events:
            p = event.payload
            if event.event_type == "MODEL_COMPLETED":
                health_calls = {c["id"] for c in p["response"]["tool_calls"] if c["name"] == "check_health"}
            elif event.event_type == "TOOL_COMPLETED" and p["tool_call_id"] in health_calls:
                observation = json.loads(p["content"])
                if "evidence_id" in observation:
                    self.observations[observation["evidence_id"]] = (observation["service"], observation["revision"])

    async def health(self, service: str) -> dict:
        async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
            reply = await client.get(self.urls[service] + "/health")
            if reply.status_code != 503:
                reply.raise_for_status()
            return reply.json()

    async def execute(self, call: ToolCall) -> str:
        if call.name not in SCHEMAS:
            raise ToolExecutionError("unknown remediation action")
        try:
            args = SCHEMAS[call.name].model_validate(call.arguments)
        except ValidationError as error:
            raise ToolExecutionError(str(error)) from error
        tier = ACTION_TIERS[call.name]
        why = args.justification if isinstance(args, Restore) else None
        decision = await self.guard.evaluate(call.name, tier, why.expected_impact if why else "",
                                             why.evidence_ids if why else [])
        if isinstance(args, Restore):
            lease = current_lease.get()
            if lease is not None:
                self.rebuild_observations(await lease.store.events(lease.run_id))
            if decision != "WAITING_APPROVAL" or not all(
                self.observations.get(key) == (args.service, args.expected_revision) for key in why.evidence_ids
            ):
                raise ToolExecutionError("restore requires observed unhealthy evidence for this service revision")
            raise ApprovalRequired({"action": call.name, **args.model_dump()})
        if decision != "ALLOW":
            raise ToolExecutionError("permission denied")
        if isinstance(args, Health):
            result = await self.health(args.service)
            if not result["healthy"]:
                evidence_id = "health:" + call.id
                self.observations[evidence_id] = (args.service, result["revision"])
                result["evidence_id"] = evidence_id
        else:
            result = await self.sandbox.execute(args.argv, tier, args.timeout_s)
        return json.dumps(result)

    async def apply_approved(self, call: ToolCall) -> str:
        if call.name != "restore_service":
            raise PermissionError("unsupported approved action")
        args = Restore.model_validate(call.arguments)
        lease = current_lease.get()
        if lease is None:
            raise PermissionError("approved action requires an active run lease")
        step = approved_step.get()
        args_hash = hashlib.sha256(json.dumps(call.arguments, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        identity = json.dumps([lease.run_id, step, call.name, args_hash], separators=(",", ":"))
        key = hashlib.sha256(identity.encode()).hexdigest()
        pending = ActionReceipt(idempotency_key=key, run_id=lease.run_id, step_id=step, action_name=call.name,
                                args_hash=args_hash, status="PENDING")
        fresh = await lease.store.save_receipt(pending, None)
        external = None
        async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
            if not fresh:
                receipt = await lease.store.get_receipt(key)
                if receipt.status == "COMMITTED":
                    return self._verified_result(receipt.result)
                if receipt.status != "PENDING":
                    raise ApprovedActionFailed("approved action previously failed")
                reply = await client.get(f"{self.urls[args.service]}/control/receipt/{key}")
                if reply.status_code != 404:
                    reply.raise_for_status()
                    external = reply.json()
            if external is None:
                await lease.renew()
                try:
                    external = await self._submit(client, args, key)
                except httpx.HTTPStatusError as error:
                    if error.response.status_code != 409:
                        raise
                    failed = pending.model_copy(update={"status": "FAILED", "result": {"reason": "revision conflict"}})
                    if not await lease.store.save_receipt(failed, "PENDING"):
                        raise RuntimeError("receipt changed during rejection") from error
                    raise ApprovedActionFailed("target rejected the approved revision") from error
        if (external["idempotency_key"], external["service"], external["expected_revision"]) != (
            key, args.service, args.expected_revision
        ):
            raise RuntimeError("target receipt does not match approved action")
        result = await self.health(args.service)
        result["receipt"] = external
        committed = pending.model_copy(update={"status": "COMMITTED", "result": result})
        if not await lease.store.save_receipt(committed, "PENDING"):
            raise RuntimeError("receipt changed during commit")
        return self._verified_result(result)

    @staticmethod
    def _verified_result(result: dict) -> str:
        if not result["healthy"]:
            raise ApprovedActionFailed("target applied restore but health verification failed")
        return json.dumps(result)

    async def _submit(self, client: httpx.AsyncClient, args: Restore, key: str) -> dict:
        reply = await client.post(self.urls[args.service] + "/control/recover",
                                  params={"expected_revision": args.expected_revision, "idempotency_key": key})
        reply.raise_for_status()
        return reply.json()
