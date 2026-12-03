#!/usr/bin/env bash
# Source this file from the repository root: `source scripts/env.sh`
#
# Paper mode reads the public mainnet feed by default so `s1` shows the same
# prices as the Bybit UI. Override with SYSTEM1_EXCHANGE__TESTNET=true.
export SYSTEM1_EXCHANGE__TESTNET="${SYSTEM1_EXCHANGE__TESTNET:-false}"

if [ -x ".venv/bin/python" ]; then
  alias s1='PYTHONPATH=src .venv/bin/python -u -m system1'
elif [ -x "venv/bin/python" ]; then
  alias s1='PYTHONPATH=src venv/bin/python -u -m system1'
else
  alias s1='PYTHONPATH=src python3 -u -m system1'
fi
