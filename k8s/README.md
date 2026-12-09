# k8s

The runtime image (root `Dockerfile`, target `runtime`) on a local kind cluster, for a resilience check: two
replicas behind a NodePort Service, readiness and liveness probes on `/api/health`, and a 5 s `preStop` pause so a
deleted pod keeps answering while the Service stops routing to it.

| File | What it holds |
| --- | --- |
| `kind-config.yaml` | One-node cluster; NodePort 30080 mapped to the host |
| `deployment.yaml` | Deployment (2 replicas) and Service |

The workflow `.github/workflows/kind.yml` builds the image, creates the cluster, deploys, and runs
`scripts/pod_kill.py`: one ready pod is deleted five times while a loop sends `/api/health` every 50 ms through the
NodePort; each recovery is timed until every replica is ready again without the killed pod. The result is
[`results/deploy/kind_v1.md`](../results/deploy/kind_v1.md) (every kill in `kind_v1.json`), copied unchanged from a
CI run; no figure is typed in by hand.

By hand, with Docker and kind:

    docker build --target runtime -t heritagerec:runtime .
    kind create cluster --name heritagerec --config k8s/kind-config.yaml
    kind load docker-image heritagerec:runtime --name heritagerec
    kubectl apply -f k8s/deployment.yaml && kubectl rollout status deployment/heritagerec
    python scripts/pod_kill.py --kills 5
    kind delete cluster --name heritagerec

The private data is not mounted here, so search answers 503; the check needs only `/api/health`.
