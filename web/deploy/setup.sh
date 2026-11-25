#!/bin/sh
# One-time droplet setup (Ubuntu 24.04, run as root). Then run deploy.sh from the laptop.
set -eu
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -yq caddy ufw rsync
snap install node --classic --channel=22
id stacker >/dev/null 2>&1 || useradd --system --shell /usr/sbin/nologin stacker
mkdir -p /opt/stackerbot
# Only SSH and web are reachable; the app's port 8080 stays behind Caddy.
ufw allow OpenSSH
ufw allow 80,443/tcp
ufw --force enable
