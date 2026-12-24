#!/bin/zsh
# Writes the example scene (a small house) and renders it to examples/out.
#   ./render_example.sh         one frame, and opens it
#   ./render_example.sh 0-47    all 48 frames, a slow move round the house
cd ${0:A:h} || exit 1
B=target/release/reevee
[[ -x $B ]] || { echo "Reevee is not built yet. Run ./setup.sh first."; exit 1 }
$B testscene --out examples/house || exit 1
$B render --scene examples/house --frames ${1:-0} --out examples/out || exit 1
echo "The pictures are in examples/out"
(( $# )) || open examples/out/frame.0000.jpg
