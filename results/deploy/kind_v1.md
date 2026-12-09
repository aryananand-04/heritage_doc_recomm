Generated 2026-12-09 by `scripts/pod_kill.py` on kind, Kubernetes v1.35.0 (2 replicas; GET /api/health every 50 ms through the NodePort); do not edit by hand.

| Kill | Recovery (s) | Requests during | Failed |
| --- | --- | --- | --- |
| 1 | 3.76 | 68 | 0 |
| 2 | 3.99 | 72 | 0 |
| 3 | 2.70 | 48 | 0 |
| 4 | 4.00 | 73 | 0 |
| 5 | 3.75 | 67 | 0 |

Median recovery: **3.76 s** (max 4.00 s). Failed requests while recovering: 0 of 328.

Recovery is the time from deleting a ready pod until the Deployment again has every replica ready, without the killed pod.
