"""Contract tests for the Kubernetes manifests, rendered without a cluster.

Each overlay is rendered from a copy in a temporary directory with a throwaway
`secret.env`: the real one is gitignored, so rendering in place would skip
every test in CI and in any fresh clone.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
K8S_DIR = PROJECT_ROOT / "deploy" / "k8s"

pytestmark = pytest.mark.skipif(
    shutil.which("kubectl") is None,
    reason="kubectl is not installed; manifest rendering is unavailable",
)

# SSL_CERT_FILE is removed for the same reason the deploy scripts remove it:
# on a machine with intercepted TLS it points Go clients at a CA bundle that
# breaks their verification, and kubectl checks for a cluster on start-up.
_ENV = {k: v for k, v in os.environ.items() if k != "SSL_CERT_FILE"}


OVERLAYS = sorted(p.name for p in (K8S_DIR / "overlays").iterdir() if p.is_dir())


@pytest.fixture(scope="module", params=OVERLAYS)
def overlay(request: pytest.FixtureRequest) -> str:
    """Return each overlay's name in turn."""
    return str(request.param)


@pytest.fixture(scope="module")
def rendered(
    overlay: str, tmp_path_factory: pytest.TempPathFactory
) -> list[dict[str, Any]]:
    """Render one overlay from a disposable copy of the manifests."""
    workdir = tmp_path_factory.mktemp(f"k8s-{overlay}") / "k8s"
    shutil.copytree(K8S_DIR, workdir)
    for env_dir in (workdir / "overlays").iterdir():
        (env_dir / "secret.env").write_text(
            "REDIS_PASSWORD=not-a-real-password\n", encoding="utf-8"
        )
        for name in ("tls.crt", "tls.key"):
            (env_dir / name).write_text("not-a-real-pem\n", encoding="utf-8")

    result = subprocess.run(
        ["kubectl", "kustomize", str(workdir / "overlays" / overlay)],
        capture_output=True,
        text=True,
        check=True,
        env=_ENV,
    )
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def _by_kind(objects: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Return every object of one kind."""
    return [obj for obj in objects if obj["kind"] == kind]


def _one(objects: list[dict[str, Any]], kind: str, name: str) -> dict[str, Any]:
    """Return the single object of a kind and name."""
    matches = [o for o in _by_kind(objects, kind) if o["metadata"]["name"] == name]
    assert len(matches) == 1, f"expected exactly one {kind}/{name}, got {len(matches)}"
    return matches[0]


def _containers(deployment: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a Deployment's containers."""
    return deployment["spec"]["template"]["spec"]["containers"]


def _quantity(value: str) -> float:
    """Parse the subset of Kubernetes quantity suffixes these manifests use."""
    text = str(value)
    if text.endswith("m"):
        return float(text[:-1]) / 1000
    if text.endswith("Mi"):
        return float(text[:-2])
    if text.endswith("Gi"):
        return float(text[:-2]) * 1024
    return float(text)


def test_the_limit_range_lets_an_unannotated_pod_schedule(
    rendered: list[dict[str, Any]],
) -> None:
    """A quota on requests rejects any pod that declares none."""
    quota = _by_kind(rendered, "ResourceQuota")[0]["spec"]["hard"]
    limits = _by_kind(rendered, "LimitRange")[0]["spec"]["limits"][0]

    for resource in ("cpu", "memory"):
        if f"requests.{resource}" in quota:
            assert resource in limits["defaultRequest"], (
                f"quota caps requests.{resource} but the LimitRange supplies "
                f"no default request for it"
            )
        assert _quantity(limits["defaultRequest"][resource]) <= _quantity(
            limits["default"][resource]
        )
        assert _quantity(limits["default"][resource]) <= _quantity(
            limits["max"][resource]
        )


def test_startup_probe_outlasts_a_cold_model_load(
    rendered: list[dict[str, Any]],
) -> None:
    """The startup budget covers a slow load, so liveness cannot kill it."""
    container = _containers(_one(rendered, "Deployment", "api"))[0]
    startup = container["startupProbe"]
    budget = startup["periodSeconds"] * startup["failureThreshold"]
    assert budget >= 60, f"only {budget}s to load the model before a restart"
    # Liveness must be the slower of the two to react, or it becomes the thing
    # that kills a pod the startup probe was still waiting for.
    liveness = container["livenessProbe"]
    assert liveness["periodSeconds"] > startup["periodSeconds"]


def test_api_deployment_leaves_replicas_to_the_autoscaler(
    rendered: list[dict[str, Any]],
) -> None:
    """A Deployment that declares replicas fights its HPA on every apply."""
    assert "replicas" not in _one(rendered, "Deployment", "api")["spec"]


def test_every_container_declares_requests_and_limits(
    rendered: list[dict[str, Any]],
) -> None:
    """Unbounded containers are what a ResourceQuota exists to prevent."""
    for deployment in _by_kind(rendered, "Deployment"):
        for container in _containers(deployment):
            resources = container.get("resources", {})
            for field in ("requests", "limits"):
                assert {"cpu", "memory"} <= set(resources.get(field, {})), (
                    f"{deployment['metadata']['name']}/{container['name']} "
                    f"has no {field}"
                )


def _peak_pods(deployment: dict[str, Any], rendered: list[dict[str, Any]]) -> int:
    """Pods a Deployment can run at once: its ceiling plus a rolling surge."""
    name = deployment["metadata"]["name"]
    autoscalers = [
        hpa
        for hpa in _by_kind(rendered, "HorizontalPodAutoscaler")
        if hpa["spec"]["scaleTargetRef"]["name"] == name
    ]
    if autoscalers:
        ceiling = autoscalers[0]["spec"]["maxReplicas"]
    else:
        ceiling = deployment["spec"].get("replicas", 1)
    strategy = deployment["spec"].get("strategy", {})
    if strategy.get("type") == "Recreate":
        return int(ceiling)
    surge = strategy["rollingUpdate"]["maxSurge"]
    assert isinstance(surge, int), f"{name}: a percentage maxSurge needs other maths"
    return int(ceiling) + surge


def test_quota_covers_a_full_scale_up_mid_rollout(
    rendered: list[dict[str, Any]],
) -> None:
    """The worst case is every Deployment at its ceiling plus its surge at once."""
    quota = _by_kind(rendered, "ResourceQuota")[0]["spec"]["hard"]

    worst: dict[str, float] = {"cpu": 0.0, "memory": 0.0}
    worst_requests: dict[str, float] = {"cpu": 0.0, "memory": 0.0}
    peak_pods = 0
    for deployment in _by_kind(rendered, "Deployment"):
        count = _peak_pods(deployment, rendered)
        peak_pods += count
        for container in _containers(deployment):
            for resource in ("cpu", "memory"):
                worst[resource] += (
                    _quantity(container["resources"]["limits"][resource]) * count
                )
                worst_requests[resource] += (
                    _quantity(container["resources"]["requests"][resource]) * count
                )

    assert int(quota["pods"]) >= peak_pods
    for resource in ("cpu", "memory"):
        key = f"requests.{resource}"
        if key in quota:
            assert _quantity(quota[key]) >= worst_requests[resource], (
                f"quota {key}={quota[key]} below worst case "
                f"{worst_requests[resource]:.2f} ({peak_pods} pods)"
            )
    assert _quantity(quota["limits.cpu"]) >= worst["cpu"], (
        f"quota limits.cpu={quota['limits.cpu']} below worst case "
        f"{worst['cpu']:.2f} cores ({peak_pods} pods)"
    )
    assert _quantity(quota["limits.memory"]) >= worst["memory"], (
        f"quota limits.memory={quota['limits.memory']} below worst case "
        f"{worst['memory']:.0f}Mi ({peak_pods} pods)"
    )


def test_quota_counts_every_deployment_and_service(
    rendered: list[dict[str, Any]],
) -> None:
    quota = _by_kind(rendered, "ResourceQuota")[0]["spec"]["hard"]
    assert int(quota["count/deployments.apps"]) >= len(_by_kind(rendered, "Deployment"))
    assert int(quota["count/services"]) >= len(_by_kind(rendered, "Service"))


def test_no_container_exceeds_the_limit_range(rendered: list[dict[str, Any]]) -> None:
    """A container above LimitRange.max is rejected at admission, not at apply."""
    maximum = _by_kind(rendered, "LimitRange")[0]["spec"]["limits"][0]["max"]
    for deployment in _by_kind(rendered, "Deployment"):
        for container in _containers(deployment):
            for resource in ("cpu", "memory"):
                limit = container["resources"]["limits"][resource]
                assert _quantity(limit) <= _quantity(maximum[resource]), (
                    f"{deployment['metadata']['name']} {resource} limit {limit} "
                    f"above LimitRange.max {maximum[resource]}"
                )


def test_redis_password_comes_from_a_secret_in_both_workloads(
    rendered: list[dict[str, Any]],
) -> None:
    """One generated Secret, found by both workloads through its name hash."""
    secrets = [s for s in _by_kind(rendered, "Secret") if "REDIS_PASSWORD" in s["data"]]
    assert len(secrets) == 1
    secret_name = secrets[0]["metadata"]["name"]
    assert secret_name != "api-secrets", "expected a content-hash suffix"

    for workload in ("api", "redis", "nn-api", "nn-worker"):
        container = _containers(_one(rendered, "Deployment", workload))[0]
        source = next(e for e in container["env"] if e["name"] == "REDIS_PASSWORD")[
            "valueFrom"
        ]["secretKeyRef"]
        assert source == {"name": secret_name, "key": "REDIS_PASSWORD"}


def test_no_image_can_float_or_be_pulled(rendered: list[dict[str, Any]]) -> None:
    """No `:latest`, whose default policy is `Always`, and no `Always`."""
    for deployment in _by_kind(rendered, "Deployment"):
        for container in _containers(deployment):
            image = container["image"]
            assert ":" in image, f"{image} has no tag"
            assert not image.endswith(":latest"), image
            assert container.get("imagePullPolicy") != "Always", image


def test_each_overlay_claims_its_own_ingress_host(
    rendered: list[dict[str, Any]], overlay: str
) -> None:
    """Every overlay replaces the base's placeholder with a host of its own."""
    rule = _one(rendered, "Ingress", "api")["spec"]["rules"][0]
    assert rule["host"] == f"credit-{overlay}.localtest.me"
    backend = rule["http"]["paths"][0]["backend"]["service"]
    assert backend["name"] == "api"


def test_overlays_do_not_share_a_namespace_or_an_image_tag() -> None:
    """Two environments that collide on either are one environment."""
    namespaces: set[str] = set()
    tags: set[str] = set()
    for name in OVERLAYS:
        spec = yaml.safe_load(
            (K8S_DIR / "overlays" / name / "kustomization.yaml").read_text(
                encoding="utf-8"
            )
        )
        namespaces.add(spec["namespace"])
        tags.add(spec["images"][0]["newTag"])
    assert len(namespaces) == len(OVERLAYS), namespaces
    assert len(tags) == len(OVERLAYS), tags


def test_the_generated_secret_is_ignored_and_untracked() -> None:
    """Only git can say whether a credential is committed."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    if inside.returncode != 0:
        pytest.skip("not a git work tree")

    for name in OVERLAYS:
        candidate = K8S_DIR / "overlays" / name / "secret.env"
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", str(candidate)],
            cwd=PROJECT_ROOT,
            capture_output=True,
        )
        assert ignored.returncode == 0, f"{name}/secret.env is not gitignored"

    tracked = subprocess.run(
        ["git", "ls-files", "deploy/"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    offenders = [
        line for line in tracked.stdout.splitlines() if line.endswith("secret.env")
    ]
    assert not offenders, f"a credential file is tracked: {offenders}"


def test_both_ingresses_serve_tls(rendered: list[dict[str, Any]]) -> None:
    secrets = [
        s for s in _by_kind(rendered, "Secret") if s.get("type") == "kubernetes.io/tls"
    ]
    assert len(secrets) == 1
    secret_name = secrets[0]["metadata"]["name"]
    assert secret_name.startswith("api-tls")
    for name in ("api", "nn-api"):
        spec = _one(rendered, "Ingress", name)["spec"]
        host = spec["rules"][0]["host"]
        assert spec["tls"] == [{"hosts": [host], "secretName": secret_name}]


def test_tls_material_is_gitignored() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    paths = [K8S_DIR / "tls" / "ca.key", K8S_DIR / "tls" / "ca.crt"]
    for name in OVERLAYS:
        paths += [K8S_DIR / "overlays" / name / f for f in ("tls.crt", "tls.key")]
    for path in paths:
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", str(path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
        )
        assert ignored.returncode == 0, f"{path} is not gitignored"


def test_every_overlay_ships_an_example_secret_file() -> None:
    """`secret.env.example` is the only guide a fresh clone gets."""
    for name in OVERLAYS:
        example = K8S_DIR / "overlays" / name / "secret.env.example"
        assert example.exists(), f"{name} has no secret.env.example"
        assert "REDIS_PASSWORD=" in example.read_text(encoding="utf-8")


def _env(container: dict[str, Any], rendered: list[dict[str, Any]]) -> dict[str, str]:
    """Literal env values, including those from referenced ConfigMaps."""
    values: dict[str, str] = {}
    for source in container.get("envFrom", []):
        name = source["configMapRef"]["name"]
        values.update(_one(rendered, "ConfigMap", name)["data"])
    for entry in container.get("env", []):
        if "value" in entry:
            values[entry["name"]] = entry["value"]
    return values


def _mounts(deployment: dict[str, Any]) -> dict[str, tuple[dict, dict]]:
    """Map each mount path to its (volumeMount, volume) pair."""
    volumes = {v["name"]: v for v in deployment["spec"]["template"]["spec"]["volumes"]}
    return {
        mount["mountPath"]: (mount, volumes[mount["name"]])
        for container in _containers(deployment)
        for mount in container.get("volumeMounts", [])
    }


def test_nn_api_liveness_does_not_depend_on_redis(
    rendered: list[dict[str, Any]],
) -> None:
    """A Redis outage must take the API out of the Service, not restart it."""
    container = _containers(_one(rendered, "Deployment", "nn-api"))[0]
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/livez"
    assert container["startupProbe"]["httpGet"]["path"] == "/livez"


def test_nn_api_runs_the_nn_image_and_command(rendered: list[dict[str, Any]]) -> None:
    for name in ("nn-api", "nn-worker"):
        container = _containers(_one(rendered, "Deployment", name))[0]
        assert container["image"].split(":")[0] == "credit-scoring/nn"
    worker = _containers(_one(rendered, "Deployment", "nn-worker"))[0]
    assert worker["command"] == ["cs-nn-worker"]
    assert "command" not in _containers(_one(rendered, "Deployment", "nn-api"))[0]


def test_nn_worker_reads_bundles_from_a_read_only_host_path(
    rendered: list[dict[str, Any]],
) -> None:
    worker = _one(rendered, "Deployment", "nn-worker")
    mount, volume = _mounts(worker)["/models/nn"]
    assert mount["readOnly"] is True
    assert volume["hostPath"]["path"] == "/opt/credit-scoring/models/nn"
    container = _containers(worker)[0]
    assert _env(container, rendered)["CS_NN_MODEL_DIR"] == "/models/nn"


@pytest.mark.parametrize("name", ["nn-api", "nn-worker"])
def test_nn_workloads_have_a_writable_tmp(
    rendered: list[dict[str, Any]], name: str
) -> None:
    """The root filesystem is read-only, but both processes need a temp dir.

    The API spools multipart parts over 1 MB to it, and importing torchvision
    makes torch resolve a cache directory under it at import time.
    """
    deployment = _one(rendered, "Deployment", name)
    security = _containers(deployment)[0]["securityContext"]
    assert security["readOnlyRootFilesystem"] is True
    _, volume = _mounts(deployment)["/tmp"]
    assert "sizeLimit" in volume["emptyDir"]


def test_nn_api_mounts_no_bundles(rendered: list[dict[str, Any]]) -> None:
    assert "/models/nn" not in _mounts(_one(rendered, "Deployment", "nn-api"))


def test_nn_worker_threads_match_its_cpu_limit(rendered: list[dict[str, Any]]) -> None:
    container = _containers(_one(rendered, "Deployment", "nn-worker"))[0]
    cpus = _quantity(container["resources"]["limits"]["cpu"])
    assert int(_env(container, rendered)["OMP_NUM_THREADS"]) == max(1, int(cpus))


def test_nn_workloads_use_the_shared_redis(rendered: list[dict[str, Any]]) -> None:
    for name in ("nn-api", "nn-worker"):
        container = _containers(_one(rendered, "Deployment", name))[0]
        url = _env(container, rendered)["CS_REDIS_URL"]
        assert url == "redis://:$(REDIS_PASSWORD)@redis:6379/0"


def test_nn_ingress_routes_its_own_host_and_admits_a_full_upload(
    rendered: list[dict[str, Any]], overlay: str
) -> None:
    """Above proxy-body-size the controller answers 413 before the API's own limit."""
    ingress = _one(rendered, "Ingress", "nn-api")
    rule = ingress["spec"]["rules"][0]
    assert rule["host"] == f"nn-{overlay}.localtest.me"
    assert rule["http"]["paths"][0]["backend"]["service"]["name"] == "nn-api"
    body_size = ingress["metadata"]["annotations"][
        "nginx.ingress.kubernetes.io/proxy-body-size"
    ]
    assert body_size.endswith("m")
    assert int(body_size[:-1]) * 1024 * 1024 > 5_000_000


def test_nn_service_targets_the_api_pods(rendered: list[dict[str, Any]]) -> None:
    service = _one(rendered, "Service", "nn-api")
    labels = _one(rendered, "Deployment", "nn-api")["spec"]["template"]["metadata"][
        "labels"
    ]
    assert service["spec"]["selector"].items() <= labels.items()
    assert service["spec"]["ports"][0]["targetPort"] == "http"


@pytest.mark.parametrize("script", ["kind/sync-artifact.sh", "k8s/deploy.sh"])
def test_deploy_scripts_name_the_bundles_the_worker_loads(script: str) -> None:
    """The worker joins CS_NN_MODEL_DIR with these names at startup."""
    from config import DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME

    text = (PROJECT_ROOT / "deploy" / script).read_text(encoding="utf-8")
    for name in (DOCUMENT_MODEL_FILENAME, TEXT_MODEL_FILENAME):
        assert name in text, f"{script} does not name {name}"


def test_sync_script_targets_the_worker_host_path() -> None:
    script = (PROJECT_ROOT / "deploy" / "kind" / "sync-artifact.sh").read_text(
        encoding="utf-8"
    )
    assert "/opt/credit-scoring/models/nn" in script


def test_nn_worker_is_ready_only_once_it_can_take_jobs(
    rendered: list[dict[str, Any]],
) -> None:
    """Otherwise a worker crashing at import is Ready and replaces good ones."""
    worker = _one(rendered, "Deployment", "nn-worker")
    container = _containers(worker)[0]
    ready_file = _env(container, rendered)["CS_READY_FILE"]
    assert ready_file.startswith("/tmp/"), "must be on the writable emptyDir"
    command = container["readinessProbe"]["exec"]["command"]
    assert command == ["test", "-f", ready_file]
    assert worker["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
