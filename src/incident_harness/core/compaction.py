"""Project an append-only event history into a cacheable model request."""
import json
from itertools import groupby
from uuid import uuid4

from openai.types.chat import ChatCompletionMessageParam


def _reminder(**payload):
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {"role": "user", "content": f"<system-reminder>{body}</system-reminder>"}


class StaticFirstCompactor:
    def __init__(self, threshold_bytes: int = 24_000, *, bust_prefix: bool = False):
        self.threshold_bytes = threshold_bytes
        self.bust_prefix = bust_prefix

    async def compact(self, messages: list[ChatCompletionMessageParam]) -> list[ChatCompletionMessageParam]:
        # Input is always the canonical event history, never a previous projection.
        projected = []
        constraints = []
        evidence = []
        prefix_end = 0
        for role, group in groupby(messages, key=lambda m: m["role"]):
            batch = list(group)
            if role == "user":
                for msg in batch:
                    if msg.get("name") == "evidence_review":
                        projected.append(msg)
                        evidence.append({"review": msg["content"]})
                        continue
                    constraint = {"constraint_id": f"C{len(constraints) + 1}", "text": msg["content"]}
                    constraints.append(constraint)
                    projected.extend([msg, _reminder(constraint=constraint)])
                    if len(constraints) == 1:
                        prefix_end = len(projected)
            else:
                projected.extend(batch)
                if role == "assistant":
                    for msg in batch:
                        evidence.append({"assistant": str(msg.get("content") or "")[:300],
                                         "calls": [{"id": c["id"], "name": c["function"]["name"],
                                                    "arguments": c["function"]["arguments"][:300]}
                                                   for c in msg.get("tool_calls", [])]})
                elif role == "tool":
                    for msg in batch:
                        # V1 handle envelopes place the handle ID first in the observation.
                        evidence.append({"tool_call_id": msg["tool_call_id"], "observation": msg["content"][:600]})
                elif role == "system" and not constraints:
                    prefix_end = len(projected)

            # Seal a summary at a complete turn boundary. Subsequent summaries
            # append after it; a tool request and its responses stay together.
            if role in ("tool", "user") or (role == "assistant" and not batch[-1].get("tool_calls")):
                size = len(json.dumps(projected, ensure_ascii=False).encode("utf-8"))
                if size > self.threshold_bytes and len(projected) > prefix_end:
                    projected = projected[:prefix_end] + [_reminder(constraints=constraints, summary=evidence)]
                    prefix_end = len(projected)
                    evidence = []
        if self.bust_prefix:
            system = projected[0]
            projected[0] = {**system, "content": f"[{uuid4().hex}]\n" + system["content"]}
        return projected
