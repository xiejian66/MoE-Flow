#!/usr/bin/env bash
# Run from the project root in WSL after the layout and admission comparisons.
set -euo pipefail
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1

# Sequence the jobs explicitly. Separate flock waiters can wake out of order.
case ${1:-seal} in
    after-hw0)
        "$py" -u ops/dev_layouts.py after-hw0
        "$py" -u ops/dev_layouts.py after-s2
        ;;
    after-s2) "$py" -u ops/dev_layouts.py after-s2 ;;
    seal) ;;
    *) exit 2 ;;
esac

exec "$py" -u ops/prepare_frozen.py
