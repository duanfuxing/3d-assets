#!/usr/bin/env bash
# Run on the target Linux host from the unpacked release.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
role=${1:?api or worker}
case "$role" in api|worker|backup) ;; *) exit 2 ;; esac
python=${PYTHON:-python3.12}
venv_args=()
if [[ "$role" == worker && "${NATIVE_ENGINE:-0}" == 1 && "${USE_SYSTEM_TORCH:-0}" == 1 ]]; then
    venv_args+=(--system-site-packages)
fi
"$python" -m venv "${venv_args[@]}" .venv
pip=(.venv/bin/python -m pip)
"${pip[@]}" install --disable-pip-version-check -c deploy/constraints.txt -r deploy/requirements.txt
if [[ "$role" == worker && "${NATIVE_ENGINE:-0}" == 1 ]]; then
    if [[ "${USE_SYSTEM_TORCH:-0}" == 1 ]]; then
        .venv/bin/python -c 'import torch, torchvision
if (torch.__version__, torchvision.__version__) != ("2.5.1+cu124", "0.20.1+cu124"):
    raise SystemExit("Expected system PyTorch 2.5.1 and torchvision 0.20.1 with cu124")'
    else
        "${pip[@]}" install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
    fi
    "${pip[@]}" install -c deploy/constraints.txt -r deploy/gpu.txt
fi
"${pip[@]}" check
if [[ "$role" == worker && "${NATIVE_ENGINE:-0}" == 1 ]]; then
    export HY3D_ENGINE_ROOT="${HY3D_ENGINE_ROOT:-$PWD/var/engine}"
    if [[ ! -f "$HY3D_ENGINE_ROOT/engine.py" ]]; then
        .venv/bin/python deploy/prepare_engine.py
        .venv/bin/python scripts/download_models.py --mode "${HY3D_MODE:-all}"
    fi
fi
if [[ "$role" == api && -n "${LIBRARY_ORIGIN:-}" ]]; then
    .venv/bin/python scripts/index_library.py --origin "$LIBRARY_ORIGIN"
fi
bash deploy/systemd.sh "$role"
if [[ "$role" == backup ]]; then
    command -v pg_dump
else
    test -r var/runtime-assets/model-viewer.min.js && test -r var/runtime-assets/u2netp.onnx || { echo 'Install the runtime assets first' >&2;exit 1; }
fi
