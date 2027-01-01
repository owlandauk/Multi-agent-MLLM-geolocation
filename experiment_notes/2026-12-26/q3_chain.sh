#!/usr/bin/env bash
# The supervisor owns one loopback-only server. Run with --bare-only for recovery.
set -euo pipefail
cd "$(dirname "$0")"
# Inherit any Kerberos credential cache from the caller.
exec /srv/geo/vllm-blackwell-env/bin/python -Bu q3_supervisor.py "$@"
