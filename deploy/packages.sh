#!/bin/bash
set -eu
cd var/packages
mkdir -p lists/partial
printf '%s\n' 'deb https://repo.huaweicloud.com/ubuntu/ jammy main universe' 'deb https://repo.huaweicloud.com/ubuntu/ jammy-updates main universe' > ubuntu.list
opts=(-o Dir::Etc::sourcelist="$PWD/ubuntu.list" -o Dir::Etc::sourceparts=- -o Dir::State::lists="$PWD/lists" -o Acquire::Languages=none -o APT::Get::List-Cleanup=0)
apt-get "${opts[@]}" update
apt-get "${opts[@]}" download postgresql-14 postgresql-client-14 libpq5 redis-server redis-tools libjemalloc2 liblzf1 liblua5.1-0 lua-bitop lua-cjson libicu70 libxml2 libxslt1.1
for item in *.deb;do dpkg-deb -x "$item" ../runtime;done
cd ..
export LD_LIBRARY_PATH=$PWD/runtime/usr/lib/x86_64-linux-gnu
for f in runtime/usr/lib/postgresql/14/bin/{initdb,postgres,pg_ctl} runtime/usr/bin/redis-server;do ldd "$f"|grep 'not found' || true; "$f" --version;done
