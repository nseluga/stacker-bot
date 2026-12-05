#!/bin/sh
# The release build, and the only way to make one: a fresh copy of the site (never a dev build),
# then a signed archive and an App Store .ipa in build/export. Uploading is a separate, manual step.
# (-packageAuthorizationProvider netrc: the default Keychain lookup can hang a command-line build.)
set -eu
cd "$(dirname "$0")"
unset STACKER_SERVER
sh sync.sh
TEAM=4HLSMZG9QC
xcodebuild -packageAuthorizationProvider netrc -project ios/App/App.xcodeproj -scheme App -configuration Release \
  -destination generic/platform=iOS -archivePath build/Stacker.xcarchive \
  DEVELOPMENT_TEAM=$TEAM CODE_SIGN_STYLE=Automatic -allowProvisioningUpdates archive
xcodebuild -exportArchive -archivePath build/Stacker.xcarchive \
  -exportOptionsPlist ExportOptions.plist -exportPath build/export -allowProvisioningUpdates
ls -lh build/export
