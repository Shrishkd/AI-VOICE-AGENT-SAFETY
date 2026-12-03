#!/usr/bin/env sh
# One command, no make needed:  ./run.sh            -> end-to-end demo, report in out/
#                               ./run.sh audit data/sample --out /app/out/audit
set -eu
IMAGE="${IMAGE:-vaaniguard:local}"
cd "$(dirname "$0")"
docker build -t "$IMAGE" .
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd)/out:/app/out" "$IMAGE" "$@"
echo "open out/report.html"
