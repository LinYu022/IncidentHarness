"""Inject one fault into a loopback-published service of the selected Compose project."""
import argparse
import json
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

COMPOSE_FILE = Path(__file__).with_name("docker-compose.yml")
FAULTS = ("timeout", "rate_limit", "stalled", "unknown")
SERVICES = ("gateway", "order", "inventory")


def service_url(project: str, service: str) -> str:
    address = subprocess.check_output(["docker", "compose", "-f", str(COMPOSE_FILE), "-p", project,
                                       "port", service, "8000"], text=True).strip()
    return "http://" + address


def inject(url: str, kind: str) -> dict:
    with urlopen(Request(f"{url}/control/fault/{kind}", method="POST"), timeout=3) as reply:
        return json.load(reply)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("service", choices=SERVICES)
    parser.add_argument("fault", choices=FAULTS)
    args = parser.parse_args()
    print(inject(service_url(args.project, args.service), args.fault))
