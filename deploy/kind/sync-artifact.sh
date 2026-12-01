#!/usr/bin/env bash
# Put the trained model artifact on the kind node, where the api pod's
# hostPath volume expects to find it, and the two network bundles where the
# nn-worker pods expect theirs.
#
# The cluster's equivalent of the compose stack's `model-artifact` volume:
# the images stay model-free.
#
# Usage: deploy/kind/sync-artifact.sh [ARTIFACT_PATH [NN_MODEL_DIR]]
#
# Missing network bundles are skipped with a warning, so a cluster without
# them still serves /score; nn-worker then exits at startup.
set -euo pipefail

CLUSTER="${KIND_CLUSTER:-credit-scoring}"
NODE="${CLUSTER}-control-plane"
NODE_DIR="/opt/credit-scoring/models"
NN_NODE_DIR="/opt/credit-scoring/models/nn"
NN_BUNDLES=(document_cnn.pt text_lstm.pt)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARTIFACT="${1:-$REPO_ROOT/models/pipeline.joblib}"
NN_DIR="${2:-$REPO_ROOT/models/nn}"

if [ ! -f "$ARTIFACT" ]; then
  echo "artifact not found: $ARTIFACT" >&2
  echo "run the training flow first, or pass the path as an argument" >&2
  exit 66
fi

echo ">> $ARTIFACT -> $NODE:$NODE_DIR/pipeline.joblib"

# Git Bash rewrites container-side paths: without this, `docker exec mkdir`
# creates `C:/Program Files/Git/opt/...` inside the node and the `docker cp`
# fails with "Could not find the file /opt/credit-scoring/models".
export MSYS_NO_PATHCONV=1

# With conversion off, the host path needs converting by hand: Docker for
# Windows cannot resolve Git Bash's `/h/AI kurs` form.
host_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -w "$1"
  else
    echo "$1"
  fi
}

# The hostPath volumes are type Directory, so both must exist even when a
# bundle is missing.
docker exec "$NODE" mkdir -p "$NODE_DIR" "$NN_NODE_DIR"
docker cp "$(host_path "$ARTIFACT")" "$NODE:$NODE_DIR/pipeline.joblib"
# The file arrives owned by root; the api container runs as uid 1000.
docker exec "$NODE" chmod 0644 "$NODE_DIR/pipeline.joblib"

for bundle in "${NN_BUNDLES[@]}"; do
  if [ ! -f "$NN_DIR/$bundle" ]; then
    echo "warning: $NN_DIR/$bundle not found; nn-worker will not start" >&2
    continue
  fi
  echo ">> $NN_DIR/$bundle -> $NODE:$NN_NODE_DIR/$bundle"
  docker cp "$(host_path "$NN_DIR/$bundle")" "$NODE:$NN_NODE_DIR/$bundle"
  docker exec "$NODE" chmod 0644 "$NN_NODE_DIR/$bundle"
done
docker exec "$NODE" ls -lR "$NODE_DIR"
