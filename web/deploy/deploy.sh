#!/bin/sh
# Push the current web/ folder to the droplet and restart. Run from the repo root:
#   sh web/deploy/deploy.sh            (first time on a new box: run setup.sh there first)
# Restarting drops every running lobby (state is in memory).
set -eu
HOST="${HOST:-root@146.190.149.92}"
npm ci --omit=dev --prefix web
rsync -az --delete --exclude fixtures --exclude test web "$HOST:/opt/stackerbot/"
ssh "$HOST" 'cp /opt/stackerbot/web/deploy/stackerbot.service /etc/systemd/system/ &&
  cp /opt/stackerbot/web/deploy/Caddyfile /etc/caddy/Caddyfile &&
  systemctl daemon-reload && systemctl enable -q stackerbot && systemctl restart stackerbot &&
  systemctl reload caddy && sleep 2 && curl -fsS -o /dev/null -w "app: %{http_code}\n" localhost:8080'
