"""Case-scoped V0 raw reads and V1 preview/page reads."""
import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from incident_harness.core.loop import ToolExecutionError
from incident_harness.core.models import ToolCall


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Literal["metrics", "logs", "traces"]
    seconds: int = Field(description="Start relative to incident onset (negative for healthy baseline).")
    limit: int = Field(default=3, ge=1, le=50, description="Maximum number of raw observations.")
    service: str | None = Field(default=None, description="Optional exact service name.")


TOOLS = [{"type": "function", "function": {"name": "query_telemetry",
          "description": "Read raw observations at or after a time relative to incident onset. "
                         "Metrics without a service filter include every service's metric columns.",
          "parameters": Query.model_json_schema()}}]


class Page(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    handle_id: str
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=2, ge=1, le=50)
    keyword: str = ""


V1_TOOLS = [*TOOLS, {"type": "function", "function": {"name": "read_handle",
            "description": "Read original rows from a telemetry handle. Keyword filters rows before offset and limit.",
            "parameters": Page.model_json_schema()}}]


class Telemetry:
    def __init__(self, folder: Path, onset: int, *, handles: bool = False, handle_dir: Path | None = None):
        self.folder = folder
        self.onset = onset
        self.handles = handles
        self.handle_dir = folder / ".handles" if handle_dir is None else handle_dir
        self._rows = {}

    async def execute(self, call: ToolCall) -> str:
        try:
            if self.handles and call.name == "read_handle":
                return await asyncio.to_thread(self.read_handle, **Page.model_validate(call.arguments).model_dump())
            if call.name != "query_telemetry":
                raise ToolExecutionError("unknown telemetry tool")
            query = Query.model_validate(call.arguments)
        except ValidationError as error:
            raise ToolExecutionError(str(error)) from error
        return await asyncio.to_thread(self.read, query)

    def read(self, query: Query) -> str:
        path = self.folder / f"{query.source}.parquet"
        clock, scale = {"metrics": ("time", 1), "logs": ("timestamp", 1),
                        "traces": ("startTimeMillis", 1000)}[query.source]
        filters = [(clock, ">=", (self.onset + query.seconds) * scale)]
        columns = None
        if query.service:
            if query.source == "metrics":
                columns = [k for k in pq.read_schema(path).names if k.startswith(query.service + "_")]
                if not columns:
                    raise ToolExecutionError("no metric columns for that service")
                columns.insert(0, clock)
            else:
                field = "container_name" if query.source == "logs" else "serviceName"
                filters.append((field, "=", query.service))
        table = pq.read_table(path, columns=columns, filters=filters)
        rows = table.sort_by([(clock, "ascending")]).slice(0, query.limit).to_pylist()
        raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        if not self.handles or len(raw.encode("utf-8")) <= 2048:
            return raw
        handle = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
        self.handle_dir.mkdir(parents=True, exist_ok=True)
        dest = self.handle_dir / f"{handle}.json"
        if not dest.exists():
            pending = dest.with_suffix(f".{uuid4().hex}.tmp")
            try:
                pending.write_bytes(raw.encode("utf-8"))
                pending.replace(dest)
            finally:
                pending.unlink(missing_ok=True)
        self._rows[handle] = rows
        if query.source == "metrics":
            services = {col.split("_", 1)[0] for col in table.column_names if "_" in col}
        else:
            service_key = "container_name" if query.source == "logs" else "serviceName"
            services = {row[service_key] for row in rows}
        preview = {k: (v[:256] if isinstance(v, str) else v) for k, v in list(rows[0].items())[:16]}
        return json.dumps({"handle_id": handle, "total_rows": len(rows), "total_columns": table.num_columns,
                           "services": sorted(services), "preview": [preview]}, ensure_ascii=False)

    def read_handle(self, handle_id: str, offset: int, limit: int, keyword: str) -> str:
        if handle_id not in self._rows:
            if not re.fullmatch("[0-9a-f]{20}", handle_id):
                raise ToolExecutionError("unknown handle")
            try:
                data = (self.handle_dir / f"{handle_id}.json").read_bytes()
            except FileNotFoundError as error:
                raise ToolExecutionError("unknown handle in this directory") from error
            if hashlib.sha256(data).hexdigest()[:20] != handle_id:
                raise ValueError("stored telemetry does not match handle")
            self._rows[handle_id] = json.loads(data)
        rows = self._rows[handle_id]
        if keyword:
            needle = keyword.casefold()
            rows = [r for r in rows if needle in json.dumps(r, ensure_ascii=False).casefold()]
        return json.dumps({"matched_rows": len(rows), "offset": offset, "rows": rows[offset:offset + limit]},
                          ensure_ascii=False, separators=(",", ":"))
