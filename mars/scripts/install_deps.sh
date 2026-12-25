#!/usr/bin/env bash
# deep-ep-mars dependency installer (offline-aware).
#
# The package has no standalone Python dependencies: runtime needs are the
# Mars torch stack (torch.distributed / HCCL backend) and the HTHPCC SDK,
# both expected to be present in the target environment. This script
# verifies the preconditions and installs the build toolchain into the
# active interpreter when a local wheelhouse is available.
#
# Usage:
#   bash mars/scripts/install_deps.sh            # verify + offline install if wheelhouse found
#   WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
set -eu

HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
WHEELHOUSE="${WHEELHOUSE:-$HOME/deep-ep-wheels}"

echo "== deep-ep-mars dependency check =="

# 1) SDK precondition
if [ ! -d "$HPCC_PATH" ]; then
    echo "WARN: HPCC_PATH=$HPCC_PATH not found (build/runtime SDK missing)" >&2
else
    echo "OK:   SDK at $HPCC_PATH"
    [ -f "$HPCC_PATH/include/hccl.h" ] && echo "OK:   hccl.h present" \
        || echo "WARN: hccl.h missing under $HPCC_PATH/include"
fi

# 2) torch precondition (mars build expected)
if python3 - <<'EOF' 2>/dev/null
import torch
print(f"OK:   torch {torch.__version__} (cuda available: {torch.cuda.is_available()})")
EOF
then :; else
    echo "WARN: python3 cannot import torch — activate the project venv first" >&2
fi

# 3) build toolchain (offline install when wheelhouse available)
if python3 -c "import setuptools, wheel" 2>/dev/null; then
    echo "OK:   setuptools + wheel present"
elif [ -d "$WHEELHOUSE" ]; then
    echo "INFO: installing build toolchain from $WHEELHOUSE (offline)"
    python3 -m pip install --no-index --find-links "$WHEELHOUSE" setuptools wheel ninja
else
    echo "WARN: build toolchain missing and no wheelhouse at $WHEELHOUSE" >&2
fi

echo "== done =="
