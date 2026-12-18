#!/usr/bin/env bash
# Smoke-test a running scoring service: /health, then one /score.
#
# Usage: deploy/k8s/smoke.sh BASE_URL [HOST]
#
#   deploy/k8s/smoke.sh http://localhost:8080
#   SMOKE_CACERT=deploy/k8s/tls/ca.crt \
#     deploy/k8s/smoke.sh https://credit-dev.localtest.me credit-dev.localtest.me
#
# With HOST, the name is pinned to 127.0.0.1 on the URL's port so the Ingress
# sees the right Host header without depending on DNS; over https it also
# checks that plain HTTP answers 308 to the same path on https. SMOKE_CACERT
# names a CA file to verify the server with. SMOKE_TIMEOUT (seconds, default
# 120) bounds the wait for /health.
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: $0 BASE_URL [HOST]" >&2
  exit 64
fi

BASE_URL="${1%/}"
HOST="${2:-}"
TIMEOUT="${SMOKE_TIMEOUT:-120}"

PORT=80
if [[ "$BASE_URL" == https://* ]]; then
  PORT=443
fi

curl_args=(--silent --show-error --max-time 5)
if [ -n "$HOST" ]; then
  curl_args+=(--resolve "$HOST:$PORT:127.0.0.1")
fi
if [ -n "${SMOKE_CACERT:-}" ]; then
  curl_args+=(--cacert "$SMOKE_CACERT")
fi

echo "== waiting up to ${TIMEOUT}s for $BASE_URL/health"
deadline=$((SECONDS + TIMEOUT))
body=""
while :; do
  body="$(curl "${curl_args[@]}" "$BASE_URL/health" 2>/dev/null || true)"
  if [ "$body" = '{"status":"ok"}' ]; then
    break
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "FAIL /health did not answer {\"status\":\"ok\"} within ${TIMEOUT}s" >&2
    echo "     last body: ${body:-<none>}" >&2
    exit 1
  fi
  sleep 3
done
echo "   $body"

if [ -n "$HOST" ] && [ "$PORT" = 443 ]; then
  echo "== GET http://$HOST/health expects a redirect to https"
  redirect="$(curl --silent --max-time 5 --resolve "$HOST:80:127.0.0.1" \
    --output /dev/null --write-out '%{http_code} %{redirect_url}' \
    "http://$HOST/health" || true)"
  echo "   $redirect"
  if [ "$redirect" != "308 https://$HOST/health" ]; then
    echo "FAIL plain HTTP did not redirect to https://$HOST/health with 308" >&2
    exit 1
  fi
fi

echo "== POST $BASE_URL/score"
response="$(curl "${curl_args[@]}" --write-out '\n%{http_code}' \
  -H 'Content-Type: application/json' \
  -d '{"AMT_INCOME_TOTAL": 202500.0, "AMT_CREDIT": 406597.5, "AMT_ANNUITY": 24700.5, "DAYS_BIRTH": -9461, "DAYS_EMPLOYED": -637, "CODE_GENDER": "M", "NAME_CONTRACT_TYPE": "Cash loans"}' \
  "$BASE_URL/score" || true)"
status="${response##*$'\n'}"
body="${response%$'\n'*}"
echo "   HTTP $status $body"
if [ "$status" != "200" ] || [[ "$body" != *'"probability"'* ]]; then
  echo "FAIL /score did not return 200 with a probability" >&2
  exit 1
fi

echo "== smoke test passed"
