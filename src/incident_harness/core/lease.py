import asyncio
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from .protocols import RecoveryStore
from .models import Event, Run


class LeaseUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Lease:
    store: RecoveryStore
    run_id: str
    owner: str
    ttl: float

    def expiry(self):
        return datetime.now(timezone.utc) + timedelta(seconds=self.ttl)

    async def renew(self):
        if not await self.store.renew_lease(self.run_id, self.owner, self.expiry()):
            raise LeaseUnavailable(f"lost lease for {self.run_id}")


current_lease: ContextVar[Lease | None] = ContextVar("current_lease", default=None)
approved_step: ContextVar[str] = ContextVar("approved_step")


@asynccontextmanager
async def holding(store: RecoveryStore, run_id: str, ttl: float, *, initial: tuple[Run, Event] | None = None):
    lease = Lease(store, run_id, uuid4().hex, ttl)
    if initial is None:
        acquired = await store.acquire_lease(run_id, lease.owner, lease.expiry())
    else:
        acquired = await store.start_leased(*initial, lease.owner, lease.expiry())
    if not acquired:
        raise LeaseUnavailable(f"could not acquire lease for {run_id}")
    token = current_lease.set(lease)
    driver = asyncio.current_task()

    async def heartbeat():
        try:
            while True:
                await asyncio.sleep(ttl / 3)
                await lease.renew()
        except Exception:
            driver.cancel()
            raise

    pulse = asyncio.create_task(heartbeat())
    try:
        yield lease
    finally:
        pulse.cancel()
        current_lease.reset(token)
        try:
            with suppress(asyncio.CancelledError):
                await pulse
        finally:
            await store.release_lease(run_id, lease.owner)
