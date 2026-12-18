# Runbook: Docker and Kubernetes operations

Each command comes with trimmed real output and one line on what it shows.
Measured on 2026-12-16 on a Windows 11 laptop with Docker Desktop
(Engine 28.3.3) and the local kind cluster from `deploy/kind/bootstrap.sh`.

The Cloud Run section at the end lists commands only; CD runs them, and its
step summary records the output.

On a machine whose TLS is intercepted, builds need the CA bundle as a secret
(see the `Dockerfile` header): `--secret id=ca-bundle,src=$HOME/.ssl/cacert.pem`.
It is left out of the commands below for brevity.

## Docker

### Build context

```bash
docker builder prune -f --filter type=source.local   # forget the last context
docker build --target serve -t credit-scoring/api:local .
# #7 transferring context: 1.67MB 0.1s done
```

What `.dockerignore` keeps out of the context: `data/` (the 158 MB CSV),
`.venv/`, `models/` (196 MB of local bundles), `__pycache__` at any depth,
`.env` and the overlay `secret.env` files. The context is the 1.67 MB that is
left. Without the prune, BuildKit sends only what changed since the last build.

### Cold vs warm build

```bash
docker builder prune -af                 # the whole build cache, every project
time docker build --target serve -t credit-scoring/api:local .  # a cold build
# 56.6 s; the dependency install alone (`uv sync --no-install-project`) 15.2 s

echo "" >> src/api/__init__.py           # a source change
time docker build --progress=plain --target serve -t credit-scoring/api:local .
# 5 s (2 s on a repeat); 36 s before the project stage was split off (2026-12-17)
# #14 [serve 2/5] COPY --from=builder /opt/venv /opt/venv
# #14 CACHED
# #18 exporting layers 0.2s done
git checkout src/api/__init__.py

time docker build --target serve -t credit-scoring/api:local .
# 6.7 s with nothing changed
```

The dependencies live in the `builder` stage, which never sees `src/`; the
code is installed by the `project` stage into `/opt/project`, outside the
venv. A code change therefore leaves the 502 MB venv layer `CACHED` and
rewrites only the 1.7 MB project layer. Before the split, `uv sync
--no-editable` reinstalled the project into the venv, and 19.7 s of a 36 s
warm build went to exporting the rewritten venv layer.
`--no-cache` is not a warm-build test: it also bypasses the uv cache mount.

### Image size per stage

```bash
for t in builder project serve trainer nn-serve; do
  docker build --target $t -t credit-scoring/stage:$t .
done
docker image ls credit-scoring/stage
# REPOSITORY             TAG        SIZE
# credit-scoring/stage   nn-serve   2.07GB
# credit-scoring/stage   trainer    1.7GB
# credit-scoring/stage   serve      857MB
# credit-scoring/stage   project    936MB
# credit-scoring/stage   builder    927MB
```

`builder` and `project` re-measured on 2026-12-17 after the split; `trainer`
and `nn-serve` are from 2026-12-16.

`serve` is `project` without uv, the build tree and the build-only layers:
79 MB less for the same venv and code. `trainer` adds mlflow and kagglehub; `nn-serve`
adds CPU-only PyTorch.

### Layers

```bash
docker history --format '{{.Size}}\t{{.CreatedBy}}' credit-scoring/api:local
# 0B      CMD ["sh" "-c" "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT}"]
# 0B      ENV CS_MODEL_PATH=/models/pipeline.joblib
# 0B      USER app
# 73.7kB  RUN /bin/sh -c useradd --create-home --uid 1000 app && chown -R app:app /app
# 8.19kB  WORKDIR /app
# 0B      ENV PATH=/opt/venv/bin:...
# 1.68MB  COPY /opt/project /opt/project
# 502MB   COPY /opt/venv /opt/venv
# 0B      CMD ["python3"]                       <- python:3.12-slim from here down
# 41.4MB  RUN /bin/sh -c set -eux; ... apt-get install ...
```

One row per Dockerfile instruction, newest first. Only `RUN` and `COPY` add
bytes; `ENV`, `USER` and `CMD` change metadata. The venv copy is the image.

### Running containers

The stack below is the CI one: the serving image and a synthetic model.

```bash
docker build --target serve -t credit-scoring/api:ci .
export CS_MODEL_DIR="$PWD/tmp-models"
uv run cs-synthetic-artifact --output "$CS_MODEL_DIR/pipeline.joblib"
docker compose -f docker-compose.yml -f docker-compose.ci.yml --profile serve \
  up -d --wait --no-build
docker compose -f docker-compose.yml -f docker-compose.ci.yml --profile serve ps
# NAME                     STATUS                   PORTS
# credit-scoring-api-1     Up 9 minutes (healthy)   0.0.0.0:8080->8080/tcp
# credit-scoring-redis-1   Up 9 minutes (healthy)   6379/tcp
```

```bash
docker stats --no-stream
# NAME                     CPU %   MEM USAGE / LIMIT   MEM %    PIDS
# credit-scoring-api-1     0.11%   150.7MiB / 1GiB     14.72%   36
# credit-scoring-redis-1   0.33%   9.23MiB / 256MiB    3.61%    6
```

Live CPU and memory against the compose limits: the first check when a
container is slow or gets OOM-killed.

```bash
docker exec -it credit-scoring-api-1 sh          # an interactive shell
docker exec credit-scoring-api-1 python -c "import os; print(os.environ['CS_MODEL_PATH'], os.environ['CS_REDIS_URL'])"
# /models/pipeline.joblib redis://redis:6379/0
docker exec credit-scoring-api-1 id
# uid=1000(app) gid=1000(app) groups=1000(app)
```

A command inside the running container: what the process actually sees
(its environment from `deploy/compose/api.env`, the mounted model, the user).

```bash
docker cp credit-scoring-api-1:/opt/project/api/schemas.py /tmp/schemas.py
echo "hello from host" > note.txt
docker cp ./note.txt credit-scoring-api-1:/tmp/note.txt
docker exec credit-scoring-api-1 cat /tmp/note.txt
# hello from host
```

Out: compare the code the image really runs with the working tree. In: put a
file into a running container without rebuilding.

### Stop vs kill

```bash
time docker stop credit-scoring-api-1
# 5.74 s, exit code 0 (a bare `docker run` of the same image: 0.99 s)
docker logs --tail 3 credit-scoring-api-1
# INFO:     Waiting for application shutdown.
# INFO:     Application shutdown complete.
# INFO:     Finished server process [1]

docker start credit-scoring-api-1
time docker kill credit-scoring-api-1
# 0.67 s, exit code 137 (bare: 0.44 s)
```

`stop` sends SIGTERM and waits up to 10 s before SIGKILL: uvicorn finishes
its requests and shuts down cleanly (exit 0). `kill` sends SIGKILL at once:
no shutdown, exit 137 (128 + 9). The `exec` in the `Dockerfile` `CMD` is what
lets SIGTERM reach uvicorn. In the compose stack the clean stop took longer
than on a bare container, still well inside the 10 s grace period.

### Cleanup

```bash
docker system df
# TYPE            TOTAL   ACTIVE   SIZE      RECLAIMABLE
# Images          67      16       78.05GB   44.26GB (56%)
# Containers      28      3        250.4MB   191.9MB (76%)
docker container prune -f --filter label=com.docker.compose.project=credit-scoring
# Deleted Containers: 7be2eb2217...
docker rmi credit-scoring/stage:builder credit-scoring/stage:serve \
  credit-scoring/stage:trainer credit-scoring/stage:nn-serve
docker system df
# Images          63      15       73.87GB   40.81GB (55%)
docker compose -f docker-compose.yml -f docker-compose.ci.yml --profile serve down -v
```

`docker container prune`, `docker image prune` and `docker system prune`
without a filter remove every stopped container and dangling image on the
machine; the label filter limits it to this project. `down -v` also removes
the network and the volumes.

## Kubernetes (kind)

The cluster comes from `deploy/kind/bootstrap.sh` and the service from
`deploy/k8s/deploy.sh dev`. Namespaces are declared in YAML in
`deploy/k8s/overlays/*/namespace.yaml`; the commands below are the imperative
side.

### Namespaces

```bash
kubectl create namespace scratch
# namespace/scratch created
kubectl get ns scratch
# NAME      STATUS   AGE
# scratch   Active   0s
kubectl delete namespace scratch
# namespace "scratch" deleted
```

A namespace created by hand, for a quick experiment that must not touch
`credit-dev` or `credit-prod`. Deleting it deletes everything inside it.

### Reachability from inside and outside the cluster

```bash
kubectl run curl -it --rm --restart=Never -n credit-dev --image=curlimages/curl \
  -- curl -s -w '\n%{http_code}\n' http://api.credit-dev.svc.cluster.local/health
# {"status":"ok"}
# 200
# pod "curl" deleted
```

A temporary pod that is removed when it exits (`--rm`). It checks the Service
by its cluster DNS name, the path another pod takes. No Ingress is involved.
(Run without a terminal, use `-i` instead of `-it`.)

```bash
SMOKE_CACERT=deploy/k8s/tls/ca.crt \
  deploy/k8s/smoke.sh https://credit-dev.localtest.me credit-dev.localtest.me
# == waiting up to 120s for https://credit-dev.localtest.me/health
#    {"status":"ok"}
# == GET http://credit-dev.localtest.me/health expects a redirect to https
#    308 https://credit-dev.localtest.me/health
# == POST https://credit-dev.localtest.me/score
#    HTTP 200 {"probability":0.14004893600940704,"decision":true,"threshold":0.08375253528356552}
# == smoke test passed
```

The same service from outside, through the Ingress controller and the host
name, over HTTPS with the certificate `tls.sh` issued; plain HTTP answers with
a 308 redirect. When the inside check passes and this one fails, the fault is
in the Ingress, not in the pods. On this laptop Avast re-signs local HTTPS, so
the transcript above was recorded from a container on Docker's VM
(`docker run --rm --network host` with the repo mounted).

### Interactive access

```bash
kubectl exec -it deploy/api -n credit-dev -- sh
kubectl exec deploy/api -n credit-dev -- python -c "import os; print(os.environ['CS_MODEL_PATH'])"
# /models/pipeline.joblib
kubectl exec deploy/api -n credit-dev -- ls -la /models
# drwxr-xr-x 2 root root   4096 Dec  1 10:24 nn
# -rw-r--r-- 1 root root 795271 Nov 13 14:38 pipeline.joblib
```

A shell or a single command in a running pod: is the model mounted, what does
the process see in its environment.

```bash
kubectl port-forward svc/api 8081:80 -n credit-dev &
# Forwarding from 127.0.0.1:8081 -> 8080
curl -s localhost:8081/health
# {"status":"ok"}
kill %1
```

A tunnel from the laptop straight to the Service, bypassing the Ingress: for
debugging one service, or reaching one that has no Ingress (Redis).

### Copying files

```bash
kubectl cp credit-dev/api-7f9d4d99d9-fz9jj:/models/pipeline.joblib ./pipeline-from-pod.joblib
md5sum pipeline-from-pod.joblib
# bbff3d3023cc39a3c3feeefaf7a62d25    (the same as models/pipeline.joblib here)

echo "hello from host" > note.txt
kubectl cp ./note.txt credit-dev/api-7f9d4d99d9-fz9jj:/tmp/note.txt
# tar: note.txt: Cannot open: Read-only file system
```

Out of a pod: check which model a pod really serves. Into an api pod it fails
by design: the containers run with `readOnlyRootFilesystem: true` and the
model volume is read-only. To copy in, use a temporary debug pod:

```bash
kubectl run toolbox -n credit-dev --image=busybox:1.37 --restart=Never -- sleep 600
kubectl wait -n credit-dev --for=condition=Ready pod/toolbox --timeout=120s
kubectl cp ./pipeline-from-pod.joblib credit-dev/toolbox:/tmp/pipeline.joblib
kubectl exec -n credit-dev toolbox -- md5sum /tmp/pipeline.joblib
# bbff3d3023cc39a3c3feeefaf7a62d25  /tmp/pipeline.joblib
kubectl cp credit-dev/toolbox:/tmp/pipeline.joblib ./roundtrip.joblib
kubectl delete pod -n credit-dev toolbox --now
```

`kubectl cp` runs `tar` inside the container, so it needs `tar` in the image
and a writable target directory.

### Cleanup and teardown

Shown on a throwaway cluster, so the working one keeps running:

```bash
kind create cluster --name cs-scratch
kubectl apply -k deploy/k8s/overlays/dev --context kind-cs-scratch
kubectl delete -k deploy/k8s/overlays/dev --context kind-cs-scratch
# namespace "credit-dev" deleted
# resourcequota "namespace-quota" deleted
# configmap "api-config-k5ddd8gtgf" deleted
# ...
kubectl get ns credit-dev --context kind-cs-scratch
# Error from server (NotFound): namespaces "credit-dev" not found
kind delete cluster --name cs-scratch
# Deleted nodes: ["cs-scratch-control-plane"]
```

`delete -k` removes what the overlay declares. The overlay declares the
`credit-dev` namespace itself, so everything inside it goes too, including
pods the overlay never created. `kind delete cluster` removes the node container, and with it
every resource and side-loaded image. `kind create cluster` switches the
current kubectl context to the new cluster; switch back with
`kubectl config use-context kind-credit-scoring`.

## Cloud Run

### Rolling back by hand

CD does this by itself when the public smoke test fails after the traffic
move. By hand, from Cloud Shell:

```bash
gcloud run revisions list --service credit-scoring-api --region europe-central2
gcloud run services describe credit-scoring-api --region europe-central2 \
  --format='yaml(status.traffic)'
gcloud run services update-traffic credit-scoring-api --region europe-central2 \
  --to-revisions <previous-revision>=100
```

`revisions list` shows every revision and which one is serving. `describe`
shows the current split, including tag-only revisions at 0 percent.
`update-traffic` moves the whole split back in one call, and the new revision
stays deployed and reachable at its tag URL.
