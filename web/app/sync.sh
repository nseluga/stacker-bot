#!/bin/sh
# Build the app's copy of the site: www/ = web/client at the root + web/engine at /engine, the same
# layout the server serves, then copy it into both shells. www/ is generated; never edit it. Run before every
# Xcode or Gradle build:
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
  echo "DEV BUILD: dials $STACKER_SERVER. Do not archive this for a store." >&2
fi
[ -d ios ] && npx cap copy ios
if [ -d android ]; then
  npx cap sync android # copy, plus the plugin list (generated, not in git)
  # Firebase crashes the app if push registers without google-services.json, so leave the plugin out until it is there.
  [ -f android/app/google-services.json ] || node -e 'const fs = require("fs"), f = process.argv[1];
    fs.writeFileSync(f, JSON.stringify(JSON.parse(fs.readFileSync(f, "utf8")).filter((p) => p.pkg !== "@capacitor/push-notifications"), null, 2));' android/app/src/main/assets/capacitor.plugins.json
fi
# A dev build checks the dev server for over-the-air updates too (plain http allowed), never the live site.
for f in ios/App/App/capacitor.config.json android/app/src/main/assets/capacitor.config.json; do
  [ -n "${STACKER_SERVER:-}" ] && [ -f "$f" ] || continue
  node -e 'const f = process.argv[1], c = JSON.parse(require("fs").readFileSync(f, "utf8"));
    Object.assign(c.plugins.CapacitorUpdater, { updateUrl: process.argv[2] + "/app/update", httpsOnly: false });
    require("fs").writeFileSync(f, JSON.stringify(c, null, 2));' "$f" "$STACKER_SERVER"
done
