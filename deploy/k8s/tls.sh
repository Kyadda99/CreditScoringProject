#!/usr/bin/env bash
# Issue the TLS certificate an overlay's Ingress serves, signed by a local CA.
#
# Usage: deploy/k8s/tls.sh OVERLAY
#
# Writes deploy/k8s/tls/ca.{crt,key} once, and overlays/OVERLAY/tls.{crt,key}
# for credit-OVERLAY.localtest.me and nn-OVERLAY.localtest.me. Existing files
# are kept, so a trust store set from ca.crt stays valid across deploys; a
# leaf the current CA does not verify is issued again. All four are
# gitignored. The CA may only sign names under localtest.me.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 OVERLAY" >&2
  exit 64
fi

OVERLAY="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OVERLAY_DIR="$HERE/overlays/$OVERLAY"
CA_DIR="$HERE/tls"

if [ ! -d "$OVERLAY_DIR" ]; then
  echo "no such overlay: $OVERLAY_DIR" >&2
  exit 64
fi

# Git Bash rewrites arguments that start with / into Windows paths; only
# the `-subj /CN=...` values are exempted, so file paths still convert.
export MSYS2_ARG_CONV_EXCL='/CN='

CA_CRT="$CA_DIR/ca.crt"
CA_KEY="$CA_DIR/ca.key"
if [ ! -f "$CA_CRT" ] || [ ! -f "$CA_KEY" ]; then
  echo "== creating the local CA in $CA_DIR"
  mkdir -p "$CA_DIR"
  openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 825 \
    -keyout "$CA_KEY" -out "$CA_CRT" \
    -subj "/CN=credit-scoring local CA" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "nameConstraints=critical,permitted;DNS:localtest.me" \
    2>/dev/null
fi

CRT="$OVERLAY_DIR/tls.crt"
KEY="$OVERLAY_DIR/tls.key"
if [ -f "$CRT" ] && [ -f "$KEY" ] \
   && openssl verify -CAfile "$CA_CRT" "$CRT" >/dev/null 2>&1; then
  echo "== $CRT already issued by the local CA"
  exit 0
fi

echo "== issuing $CRT"
API_HOST="credit-$OVERLAY.localtest.me"
NN_HOST="nn-$OVERLAY.localtest.me"
CSR="$(mktemp)"
EXT="$(mktemp)"
trap 'rm -f "$CSR" "$EXT"' EXIT
cat > "$EXT" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:$API_HOST,DNS:$NN_HOST
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
openssl req -newkey rsa:2048 -nodes -sha256 \
  -keyout "$KEY" -out "$CSR" -subj "/CN=$API_HOST" 2>/dev/null
openssl x509 -req -sha256 -days 397 -in "$CSR" \
  -CA "$CA_CRT" -CAkey "$CA_KEY" -set_serial "0x$(openssl rand -hex 16)" \
  -extfile "$EXT" -out "$CRT" 2>/dev/null
