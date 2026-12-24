#!/bin/sh
# A release build to hand on, for macOS 15 and later: rustc remaps the builder's home folder to "~", so the binary holds
# no /Users/<name>/... paths (the plain `cargo build --release` keeps the panic locations of the crates it compiled).
cd "$(dirname "$0")/.." && MACOSX_DEPLOYMENT_TARGET=15.0 RUSTFLAGS="--remap-path-prefix=$HOME=~" cargo build --release "$@"
