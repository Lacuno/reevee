#!/bin/zsh
# SPDX-License-Identifier: GPL-3.0-or-later
# Puts the add-on, the exporter, the renderer and the licence texts into one zip that Blender installs.
# Usage: zsh build_zip.sh [--exporter DIR] [--binary FILE] [--licences DIR] [--out DIR] [--allow-home-path]
#   --licences: a folder with the renderer's LICENSE and THIRD_PARTY_LICENSES.md
set -eu
HERE=${0:A:h}; R=${HERE:h}
EXPORTER=$R/exporter; BINARY=$R/target/release/reevee
LICENCES=$R; OUT=$R/target/addon; HOMEPATH=0
while (( $# )); do case $1 in
  --exporter) EXPORTER=$2; shift 2;; --binary) BINARY=$2; shift 2;; --licences) LICENCES=$2; shift 2;; --out) OUT=$2; shift 2;;
  --allow-home-path) HOMEPATH=1; shift;; *) echo "Unknown option $1"; exit 2;; esac; done
B=/Applications/Blender.app/Contents/MacOS/Blender; GPL=/Applications/Blender.app/Contents/Resources/text/license/spdx/GPL-3.0-or-later.txt
for f in $EXPORTER/export_scene.py $BINARY $LICENCES/LICENSE $LICENCES/THIRD_PARTY_LICENSES.md $GPL; do [[ -f $f ]] || { echo "Missing: $f"; exit 1; }; done
[[ $(lipo -archs $BINARY) == arm64 ]] || { echo "The renderer is not built for Apple chips."; exit 1; }
if strings -a $BINARY | grep -qF -e "$HOME" -e "/Users/$(id -un)"; then
  (( HOMEPATH )) || { echo "The renderer contains your home folder's name. Build it with tools/build_dist.sh, or add --allow-home-path for a test."; exit 1; }
  echo "TEST BUILD ONLY: the renderer contains the home folder's name."
fi
mkdir -p $OUT; T=$(mktemp -d $OUT/zip_XXXXXX); trap 'rm -rf "$T"' EXIT
S=$T/reevee; cp -R $HERE/reevee_addon $S; rm -rf $S/__pycache__
mkdir -p $S/bin $S/exporter $S/licenses
cp $EXPORTER/*.py $S/exporter/
cp $BINARY $S/bin/reevee; chmod 755 $S/bin/reevee
cp $GPL $S/licenses/GPL-3.0-or-later.txt
cp $LICENCES/LICENSE $S/licenses/reevee-program-MIT.txt
cp $LICENCES/THIRD_PARTY_LICENSES.md $S/licenses/THIRD_PARTY_LICENSES.md
cat > $S/licenses/README.txt <<'X'
The add-on and the folder exporter/: GPL-3.0-or-later (GPL-3.0-or-later.txt).
The program bin/reevee, a separate program that the add-on starts: MIT (reevee-program-MIT.txt),
built with the libraries listed in THIRD_PARTY_LICENSES.md.
X
# (the folder, never the bare user name: "sam" or "art" stand in many words)
if grep -rIlF -e "$HOME" -e "/Users/$(id -un)" --exclude-dir=bin $S; then echo "A file above names your home folder."; exit 1; fi
V=$(sed -n 's/^version = "\(.*\)"/\1/p' $S/blender_manifest.toml | head -1); Z=$OUT/reevee-$V-macos-arm64.zip
export BLENDER_USER_RESOURCES=$T/profile; mkdir -p $BLENDER_USER_RESOURCES
BL() { if [[ -n ${REEVEE_BL:-} ]]; then zsh $REEVEE_BL "$@"; else $B "$@"; fi }   # REEVEE_BL: a script that starts Blender, if yours needs one
BL -b --factory-startup --command extension build --source-dir $S --output-filepath $T/x.zip >$T/log 2>&1 && [[ -s $T/x.zip ]] || { cat $T/log; echo "Blender could not build the zip. No zip was written."; exit 1; }
grep -iE "error|warn" $T/log || true
BL -b --factory-startup --command extension validate $T/x.zip >$T/log 2>&1 || { cat $T/log; echo "Blender found a fault in the zip. No zip was written."; exit 1; }
echo "Blender found no fault in the zip."
mv -f $T/x.zip $Z; echo "$Z  $(du -h $Z | cut -f1)"
