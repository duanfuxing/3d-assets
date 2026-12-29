#!/usr/bin/env bash
# Run on the target Linux host from the unpacked release.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
role=${1:?api or worker}
case "$role" in api|worker|backup) ;; *) exit 2 ;; esac
python=${PYTHON:-python3.12}
"$python" -m venv .venv
pip=(.venv/bin/python -m pip)
"${pip[@]}" install --disable-pip-version-check -c deploy/constraints.txt -r deploy/requirements.txt
if [[ "$role" == worker && "${NATIVE_ENGINE:-0}" == 1 ]]; then
    "${pip[@]}" install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    "${pip[@]}" install -c deploy/constraints.txt -r deploy/gpu.txt
fi
"${pip[@]}" check
bash deploy/systemd.sh "$role"
if [[ "$role" == backup ]]; then
    command -v pg_dump
else
    test -r var/runtime-assets/model-viewer.min.js && test -r var/runtime-assets/u2netp.onnx || { echo 'Install the runtime assets first' >&2;exit 1; }
fi
