#!/bin/bash
set -eu
umask 077
mkdir -p var/log var/packages
/root/miniconda3/bin/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install --disable-pip-version-check -r deploy/requirements.txt > var/log/pip 2>&1 &
pid=$!
cat /etc/os-release | head -4
for p in 55432 56379 7100; do if (echo >/dev/tcp/127.0.0.1/$p) 2>/dev/null;then echo "busy $p";exit 1;fi;done
bash deploy/packages.sh >var/log/packages 2>&1
id postgres || true
id redis || true
wait "$pid"
echo installed
