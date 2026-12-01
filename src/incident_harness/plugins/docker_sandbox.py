"""Short-lived command containers on a trusted local Docker engine."""
import asyncio
from threading import Event
from time import monotonic

import docker
from docker.types import LogConfig

from incident_harness.core.models import Payload, PermissionTier


class DockerSandbox:
    def __init__(self, client: docker.DockerClient, image: str = "incident-harness-target:chunk5"):
        self.client = client
        self.image = image

    async def execute(self, argv: list[str], tier: PermissionTier, timeout_s: float) -> Payload:
        if tier != "sandbox_exec":
            raise PermissionError("sandbox_exec permission required")
        if not 0 < timeout_s <= 30:
            raise ValueError("timeout must be within (0, 30] seconds")
        stop = Event()
        work = asyncio.create_task(asyncio.to_thread(self._execute, argv, timeout_s, stop))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            stop.set()
            await work
            raise

    def _execute(self, argv: list[str], timeout: float, stop: Event) -> Payload:
        container = self.client.containers.create(
            self.image, command=argv, entrypoint=["/usr/bin/env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin"],
            user="65534:65534", read_only=True, network_mode="none", use_config_proxy=False,
            cap_drop=["ALL"], security_opt=["no-new-privileges:true"], pids_limit=32,
            nano_cpus=250_000_000, mem_limit="48m", memswap_limit="48m",
            log_config=LogConfig(type="json-file", config={"max-size": "128k", "max-file": "1"}),
            labels={"incident-harness.role": "sandbox"},
        )
        try:
            container.start()
            deadline = monotonic() + timeout
            while True:
                container.reload()
                if not container.attrs["State"]["Running"]:
                    break
                if stop.is_set() or monotonic() >= deadline:
                    raise TimeoutError(f"sandbox timeout: {container.id}")
                stop.wait(min(.05, max(0, deadline - monotonic())))
            return {"container_id": container.id, "exit_code": container.attrs["State"]["ExitCode"],
                    "output": container.logs(tail=64)[-8192:].decode("utf-8", errors="replace")}
        finally:
            # Docker force removal sends SIGKILL to a still-running container.
            container.remove(force=True, v=True)
