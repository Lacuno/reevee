#!/bin/zsh
# SPDX-License-Identifier: GPL-3.0-or-later
# Signs the renderer inside the add-on's zip and has Apple check it ("notarize"). Run by the owner only: it uses the keychain and uploads to Apple.
# Usage: zsh sign_and_notarize.sh IN.zip OUT.zip "Developer ID Application: NAME (TEAMID)" KEYCHAIN_PROFILE
#   IN.zip and OUT.zip must differ.
# Once before, in Terminal:
#   1. Certificate "Developer ID Application": Xcode, Settings, Accounts, Manage Certificates. "security find-identity -v -p codesigning" shows its name.
#   2. xcrun notarytool store-credentials KEYCHAIN_PROFILE   (asks for Apple ID, team ID and an app-specific password)
# The signed program carries your developer name; everybody can read it with codesign.
set -eu
(( $# == 4 )) || { sed -n '3,9p' $0; exit 2; }
IN=${1:A}; OUT=${2:A}; ID=$3; PROFILE=$4
[[ $IN != $OUT ]] || { echo "IN.zip and OUT.zip must differ."; exit 2; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
ditto -x -k $IN $T/x; P=$T/x/bin/reevee
[[ -f $P ]] || { echo "No bin/reevee in $IN"; exit 1; }
chmod 755 $P
codesign --force --options runtime --timestamp --identifier reevee --sign "$ID" $P
codesign --verify --strict --verbose=2 $P
# Blender's own packing again; an extension's zip has its files at the top
(cd $T/x && zip -q -r -X $T/signed.zip .)
xcrun notarytool submit $T/signed.zip --keychain-profile "$PROFILE" --wait | tee $T/log
grep -q "status: Accepted" $T/log || { echo "Apple did not accept it. See: xcrun notarytool log SUBMISSION_ID --keychain-profile $PROFILE"; exit 1; }
# A bare program cannot carry Apple's ticket (stapling works for apps, disk images and installers): macOS asks Apple online at the first start.
mv $T/signed.zip $OUT; echo "$OUT is signed and notarized."
