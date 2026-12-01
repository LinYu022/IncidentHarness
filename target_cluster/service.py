"""One process per service. A stalled worker leaves the control plane responsive."""
import asyncio
import json
import os
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

app = FastAPI()
name = os.environ["SERVICE"]
downstream = os.environ.get("DEPENDENCY")
fault: str | None = None
revision = recoveries = 0
receipts: dict[str, dict] = {}


async def work():
    rate_limit = 0 if fault == "rate_limit" else 100
    if rate_limit < 1:
        raise HTTPException(429)
    if fault == "stalled":
        await asyncio.Event().wait()
    if fault == "unknown":
        raise HTTPException(503)
    await asyncio.sleep(.015)


def dependency_healthy():
    with urlopen(f"http://{downstream}:8000/health", timeout=.8) as response:
        return json.load(response)["healthy"]


@app.get("/health")
async def health():
    try:
        await asyncio.wait_for(work(), .002 if fault == "timeout" else .1)
        healthy = not downstream or await asyncio.to_thread(dependency_healthy)
    except (TimeoutError, HTTPException, URLError):
        healthy = False
    return JSONResponse({"service": name, "healthy": healthy, "revision": revision,
                         "recoveries": recoveries}, status_code=200 if healthy else 503)


@app.post("/control/fault/{kind}")
async def inject(kind: Literal["timeout", "rate_limit", "stalled", "unknown"]):
    global fault, revision
    fault = kind
    revision += 1
    return {"revision": revision}


@app.post("/control/recover")
async def recover(expected_revision: int, idempotency_key: str | None = None):
    global fault, revision, recoveries
    if idempotency_key in receipts:
        receipt = receipts[idempotency_key]
        if expected_revision != receipt["expected_revision"]:
            raise HTTPException(409, "key already used for another revision")
        return receipt
    if revision != expected_revision or fault is None:
        raise HTTPException(409, "target state changed or has no local fault")
    fault = None
    revision += 1
    recoveries += 1
    receipt = {"service": name, "revision": revision, "expected_revision": expected_revision,
               "recoveries": recoveries, "idempotency_key": idempotency_key}
    if idempotency_key is not None:
        receipts[idempotency_key] = receipt
    return receipt


@app.get("/control/receipt/{idempotency_key}")
async def read_receipt(idempotency_key: str):
    if idempotency_key not in receipts:
        raise HTTPException(404, "action has not been applied")
    return receipts[idempotency_key]
