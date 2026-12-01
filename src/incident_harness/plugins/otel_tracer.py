"""Deterministic GenAI span projection over the SQLite WAL event stream."""
from hashlib import sha256

from incident_harness.plugins.sqlite_store import SQLiteEventStore


def digest(value):
    return sha256(value.encode()).hexdigest()


class OTelTracer:
    def __init__(self, store: SQLiteEventStore):
        self.store = store

    async def record(self, run_id, span_id, parent_span_id, attributes):
        await self.store.append_trace(run_id, {"span_id": span_id, "parent_span_id": parent_span_id,
                                               "attributes": attributes})

    async def failures(self, run_id):
        return [s for s in await self.replay(run_id) if s["status"] == "ERROR"]

    async def replay(self, run_id):
        events = await self.store.events(run_id)
        if not events:
            return []
        trace = digest(run_id)[:32]
        root = digest(trace + "/run")[:16]
        spans = []
        agents = {}
        tools = {}

        def span(key, parent, name, attrs, error=None):
            attrs = dict(attrs)
            if error:
                attrs["error.type"] = error
            item = {"trace_id": trace, "span_id": key, "parent_span_id": parent, "name": name,
                    "attributes": attrs, "status": "ERROR" if error else "UNSET"}
            spans.append(item)
            return item

        run = span(root, None, "run", {"run_id": run_id})
        for e in events:
            p = e.payload
            agent = p.get("agent", "coordinator")
            if agent not in agents:
                agents[agent] = digest(trace + "/agent/" + agent)[:16]
                span(agents[agent], root, "invoke_agent " + agent,
                     {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": agent})
            op = e.event_type.lower()
            attrs = {"event.seq_id": e.seq_id, "event.type": e.event_type, "event.time": e.created_at.isoformat()}
            error = p.get("error_type")
            usage = None
            tool = p.get("tool_name")
            if e.event_type == "MODEL_COMPLETED":
                op = "chat"
                response = p["response"]
                usage = response["usage"]
                tools.update({c["id"]: c["name"] for c in response["tool_calls"]})
            elif e.event_type == "TOOL_COMPLETED":
                op = "execute_tool"
                tool = tools.get(p["tool_call_id"])
            elif e.event_type == "RUN_FINISHED":
                run["attributes"]["run.status"] = p["status"]
                if error:
                    run["status"] = "ERROR"
                    op = "budget" if error == "BudgetExceededError" else p.get("operation", "execute_tool")
            elif e.event_type == "APPROVAL_DECIDED" and not p["approved"]:
                op, error = "permission", "PermissionDenied"
            elif e.event_type == "TRACE_SPAN":
                if "span_id" in p:
                    attributes = p["attributes"]
                    span(p["span_id"], p["parent_span_id"], attributes.get("gen_ai.operation.name", op),
                         {**attrs, **attributes}, attributes.get("error.type"))
                    continue
                op = p["operation"]
                usage = p.get("usage")
            elif e.event_type == "EVIDENCE_REVIEWED":
                run["attributes"]["run.status"] = p["status"]
                for source, outcome in p["review"]["branches"].items():
                    if outcome["error"]:
                        parent = agents.setdefault(source, digest(trace + "/agent/" + source)[:16])
                        if not any(s["span_id"] == parent for s in spans):
                            span(parent, root, "invoke_agent " + source, {"gen_ai.agent.name": source})
                        span(digest(trace + str(e.seq_id) + source)[:16], parent, "branch_result",
                             attrs, outcome["error"])
            if tool:
                attrs.update({"tool.name": tool, "gen_ai.tool.name": tool})
            if usage:
                hit = usage["prompt_cache_hit_tokens"]
                attrs.update({"gen_ai.usage.input_tokens": hit + usage["prompt_cache_miss_tokens"],
                              "gen_ai.usage.cache_read.input_tokens": hit,
                              "gen_ai.usage.output_tokens": usage["completion_tokens"]})
            attrs["gen_ai.operation.name"] = op
            span(digest(trace + "/event/" + str(e.seq_id))[:16], agents[agent], op, attrs, error)
        return spans
