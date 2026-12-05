#!/bin/sh
# Build the app's copy of the site: www/ = web/client at the root + web/engine at /engine, the same
# layout the server serves. www/ is generated; never edit it. Run before every Xcode build:
#   sh web/app/sync.sh                                        # release: the app dials stackerbot.org
#   STACKER_SERVER=http://localhost:8080 sh web/app/sync.sh   # dev: dials a local `node web/server`
set -eu
cd "$(dirname "$0")"
rm -rf www
mkdir www
cp -R ../client/. www/
cp -R ../engine www/engine
if [ -n "${STACKER_SERVER:-}" ]; then
  sed -i '' "s|^const SITE = .*|const SITE = \"$STACKER_SERVER\";|" www/net.js
  grep -q "const SITE = \"$STACKER_SERVER\";" www/net.js
  echo "DEV BUILD: dials $STACKER_SERVER. Do not archive this for the App Store." >&2
fi
[ -d ios ] && npx cap copy ios
