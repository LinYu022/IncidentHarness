from typing import Literal

from incident_harness.core.models import PermissionTier

Decision = Literal["ALLOW", "DENY", "WAITING_APPROVAL"]
ACTION_TIERS: dict[str, PermissionTier] = {
    "check_health": "read_only",
    "sandbox_exec": "sandbox_exec",
    "restore_service": "mutating_approval_required",
}


class PolicyGuard:
    async def evaluate(self, action: str, tier: PermissionTier, justification: str, evidence_ids: list[str]) -> Decision:
        if ACTION_TIERS.get(action) != tier:
            return "DENY"
        if tier == "mutating_approval_required":
            return "WAITING_APPROVAL" if justification.strip() and evidence_ids else "DENY"
        return "ALLOW"
