#!/bin/sh
# Push main's web/ folder to the droplet and restart. Run from the root of the main checkout:
#   sh web/deploy/deploy.sh            (first time on a new box: run setup.sh there first)
# The last step waits up to 30 s for the server to answer: it replays the match files before it listens.
# Restarting drops every running lobby (state is in memory); the script waits for running matches first.
set -eu
# The live site serves main: refuse to push a feature branch's web/ or src/ to the droplet.
branch=$(git rev-parse --abbrev-ref HEAD)
[ "$branch" = main ] || { echo "deploy from main only (this checkout is on $branch)" >&2; exit 1; }
HOST="${HOST:-root@146.190.149.92}"
# A restart drops every match in progress, so wait (up to WAIT seconds) for the server to be idle.
# FORCE=1 skips the wait. A server older than /status answers 404 and counts as idle.
WAIT="${WAIT:-900}"
while [ "${FORCE:-0}" != 1 ]; do
  n=$(ssh "$HOST" 'curl -fsS localhost:8080/status 2>/dev/null' | sed -n 's/.*"playing":\([0-9]*\).*/\1/p')
  [ "${n:-0}" = 0 ] && break
  [ "$WAIT" -le 0 ] && { echo "still $n match(es) in progress; rerun later or with FORCE=1" >&2; exit 1; }
  echo "$n match(es) in progress, waiting..."; sleep 30; WAIT=$((WAIT - 30))
done
npm ci --omit=dev --prefix web
# Back up the leaderboard before anything changes (first deploy: nothing there yet).
mkdir -p runs/leaderboard-backups
scp -q "$HOST:/var/lib/stackerbot/results.jsonl" "runs/leaderboard-backups/results-$(date +%Y%m%d-%H%M%S).jsonl" || echo "no leaderboard to back up yet"
sh web/app/bundle.sh
rsync -az --delete --exclude fixtures --exclude test --exclude app --exclude .venv --exclude __pycache__ --exclude .pytest_cache web "$HOST:/opt/stackerbot/"
# The net sidecar (web/net/net_bot.py) imports the research package from src/ and loads the .onnx files
# web/models.json names from runs/web/ (built on the laptop by web/net/export_onnx.py; gitignored).
ssh "$HOST" 'mkdir -p /opt/stackerbot/src /opt/stackerbot/runs/web'
rsync -az --delete --exclude __pycache__ src/stacker "$HOST:/opt/stackerbot/src/"
rsync -az --delete runs/web/ "$HOST:/opt/stackerbot/runs/web/"
# The sidecar's venv: runtime dependencies only (no torch). Its Python goes under /opt, not uv's default in
# /root, which the service user cannot read. A server whose venv or .onnx is missing just offers no net bot.
ssh "$HOST" 'cd /opt/stackerbot/web/net && UV_PYTHON_INSTALL_DIR=/opt/stackerbot/python /root/.local/bin/uv sync --no-dev --frozen --managed-python --quiet'
ssh "$HOST" 'cp /opt/stackerbot/web/deploy/stackerbot.service /etc/systemd/system/ &&
  cp /opt/stackerbot/web/deploy/Caddyfile /etc/caddy/Caddyfile &&
  systemctl daemon-reload && systemctl enable -q stackerbot && systemctl restart stackerbot &&
  systemctl reload caddy && curl -fsS --max-time 5 --retry 30 --retry-delay 1 --retry-max-time 30 --retry-connrefused -o /dev/null -w "app: %{http_code}\n" localhost:8080'
