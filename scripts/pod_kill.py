"""Kill a pod of the service several times and measure how long the Deployment takes to recover.

For each kill: one ready pod is deleted, and the clock runs until the Deployment has all its replicas ready again
with the killed pod gone (recovery time). Meanwhile a loop sends /api/health requests to the Service from outside the
cluster (through the kind NodePort, spread over the pods by kube-proxy) and counts the ones that fail, so the report
says both how long recovery took and whether anyone noticed. The median of the kills is reported; every kill is kept.

Usage (a kind cluster with k8s/ applied and the Deployment ready; see .github/workflows/kind.yml):
    python scripts/pod_kill.py [--kills 5] [--url http://127.0.0.1:30080] [--out results/deploy/kind_v1]

Output: <out>.json and <out>.md
"""

import argparse
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT = "heritagerec"
TIMEOUT_S = 300


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", *args], capture_output=True, text=True, check=True).stdout


def ready_pods() -> list[str]:
    pods = json.loads(kubectl("get", "pods", "-l", f"app={DEPLOYMENT}", "-o", "json"))["items"]
    out = []
    for p in pods:
        if p["metadata"].get("deletionTimestamp"):
            continue
        conditions = {c["type"]: c["status"] for c in p.get("status", {}).get("conditions", [])}
        if conditions.get("Ready") == "True":
            out.append(p["metadata"]["name"])
    return sorted(out)


def replicas() -> int:
    return int(json.loads(kubectl("get", "deployment", DEPLOYMENT, "-o", "json"))["spec"]["replicas"])


class Prober(threading.Thread):
    """Sends a request every 50 ms and records (time, ok) for each."""

    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url, self.samples, self.stop = url, [], threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            t = time.perf_counter()
            try:
                with urllib.request.urlopen(f"{self.url}/api/health", timeout=2) as r:
                    ok = r.status == 200
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                ok = False
            self.samples.append((t, ok))
            time.sleep(0.05)


def one_kill(prober: Prober) -> dict:
    want = replicas()
    before = ready_pods()
    if len(before) != want:
        raise SystemExit(f"expected {want} ready pods before the kill, found {before}")
    victim = before[0]
    t0 = time.perf_counter()
    kubectl("delete", "pod", victim, "--wait=false")
    while time.perf_counter() - t0 < TIMEOUT_S:
        now = ready_pods()
        if len(now) == want and victim not in now:
            recovery = time.perf_counter() - t0
            break
        time.sleep(0.2)
    else:
        raise SystemExit(f"the Deployment did not recover within {TIMEOUT_S} s")
    window = [ok for t, ok in prober.samples if t0 <= t <= t0 + recovery]
    return {
        "killed": victim,
        "replacement": sorted(set(now) - set(before)),
        "recovery_s": round(recovery, 2),
        "requests_during": len(window),
        "failed_during": window.count(False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kills", type=int, default=5)
    parser.add_argument("--url", default="http://127.0.0.1:30080")
    parser.add_argument("--out", type=Path, default=ROOT / "results/deploy/kind_v1")
    args = parser.parse_args()

    prober = Prober(args.url)
    prober.start()
    kills = []
    for i in range(args.kills):
        kills.append(one_kill(prober))
        print(f"kill {i + 1}: {kills[-1]}", flush=True)
        time.sleep(5)  # settle: the next kill starts from a steady state
    prober.stop.set()

    total = sum(k["requests_during"] for k in kills)
    failed = sum(k["failed_during"] for k in kills)
    server = json.loads(kubectl("version", "-o", "json")).get("serverVersion", {}).get("gitVersion", "unknown")
    report = {
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "cluster": f"kind, Kubernetes {server}",
        "replicas": replicas(),
        "probe": "GET /api/health every 50 ms through the NodePort",
        "kills": kills,
        "median_recovery_s": round(statistics.median(k["recovery_s"] for k in kills), 2),
        "max_recovery_s": max(k["recovery_s"] for k in kills),
        "requests_during_recovery": total,
        "failed_during_recovery": failed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = [
        f"Generated {report['built'][:10]} by `scripts/pod_kill.py` on {report['cluster']} "
        f"({report['replicas']} replicas; {report['probe']}); do not edit by hand.",
        "",
        "| Kill | Recovery (s) | Requests during | Failed |",
        "| --- | --- | --- | --- |",
        *[
            f"| {i} | {k['recovery_s']:.2f} | {k['requests_during']} | {k['failed_during']} |"
            for i, k in enumerate(kills, 1)
        ],
        "",
        f"Median recovery: **{report['median_recovery_s']:.2f} s** (max {report['max_recovery_s']:.2f} s). "
        f"Failed requests while recovering: {failed} of {total}.",
        "",
        "Recovery is the time from deleting a ready pod until the Deployment again has every replica ready, "
        "without the killed pod.",
        "",
    ]
    args.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
