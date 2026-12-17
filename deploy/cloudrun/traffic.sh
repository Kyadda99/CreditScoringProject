#!/usr/bin/env bash
# Print the revisions of a Cloud Run service that currently receive traffic.
#
# Usage: deploy/cloudrun/traffic.sh serving
#
# Required env: CS_GCP_REGION, CS_RUN_SERVICE.
#
# Stdout is one line, REV=PCT[,REV=PCT...], ready for
# `gcloud run services update-traffic --to-revisions`. Entries at 0 percent,
# such as tag-only revisions, are left out. A service with no traffic prints
# an empty line.
set -euo pipefail

usage() {
  echo "usage: $0 serving" >&2
  echo "  env: CS_GCP_REGION CS_RUN_SERVICE" >&2
  exit 64
}

[ "$#" -eq 1 ] && [ "$1" = "serving" ] || usage
for name in CS_GCP_REGION CS_RUN_SERVICE; do
  if [ -z "${!name:-}" ]; then
    echo "missing env: $name" >&2
    usage
  fi
done

rows="$(gcloud run services describe "$CS_RUN_SERVICE" --region "$CS_GCP_REGION" \
  --flatten=status.traffic \
  --format='value(status.traffic.revisionName,status.traffic.percent)')"

awk -F'\t' '$1 != "" && $2 + 0 > 0 { printf "%s%s=%s", sep, $1, $2; sep = "," }
  END { print "" }' <<<"$rows"
