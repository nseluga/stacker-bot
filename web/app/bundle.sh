#!/bin/sh
# Build the over-the-air update for the phone apps (@capgo/capacitor-updater): the same www/ layout sync.sh
# makes, zipped into web/bundle/<version>.zip, plus web/bundle/latest.json, which the server returns from
# POST /app/update. The version is a hash of the files, so a deploy that changes no client code ships nothing new.
# Run by deploy.sh before the rsync. BUNDLE_SITE=http://localhost:8080 for a local simulator or emulator test.
set -eu
cd "$(dirname "$0")/.."
SITE="${BUNDLE_SITE:-https://stackerbot.org}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R client/. "$tmp/"
cp -R engine "$tmp/engine"
version=$(cd "$tmp" && find . -type f | LC_ALL=C sort | xargs shasum | shasum | cut -c1-12)
rm -rf bundle
mkdir bundle
(cd "$tmp" && zip -qrX "$OLDPWD/bundle/$version.zip" .)
checksum=$(shasum -a 256 "bundle/$version.zip" | cut -d' ' -f1)
printf '{"version":"%s","url":"%s/app/%s.zip","checksum":"%s"}\n' "$version" "$SITE" "$version" "$checksum" > bundle/latest.json
cat bundle/latest.json
