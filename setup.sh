#!/bin/zsh
# Checks this Mac, says what is missing, asks before it installs anything, then builds Reevee.
#   ./setup.sh           check, ask, build
#   ./setup.sh --check   check only
cd ${0:A:h} || exit 1
CHECK=0
case ${1:-} in
  "") ;;
  --check) CHECK=1 ;;
  *) echo "usage: ./setup.sh [--check]"; exit 2 ;;
esac
MISSING=0
ok()   { print -r -- "  ok       $1" }
miss() { print -r -- "  missing  $1"; shift; for l in "$@"; do print -r -- "           $l"; done; MISSING=1 }
ask()  { # ask QUESTION: yes only on y; no when only checking or when nobody can answer
  (( CHECK )) && return 1
  [[ -t 0 ]] || return 1
  local a; read "a?           $1 [y/N] "; [[ $a == [yY]* ]]
}
echo "Checking this Mac"

if [[ $(uname -s) != Darwin ]]; then miss "macOS" "Reevee runs only on a Mac."; exit 1; fi
if [[ $(sysctl -n hw.optional.arm64 2>/dev/null) == 1 ]]; then ok "Apple chip ($(sysctl -n machdep.cpu.brand_string))"
else miss "an Apple chip" "This Mac has an Intel processor. Reevee cannot run on it."; exit 1; fi

V=$(sw_vers -productVersion)
if (( ${V%%.*} >= 15 )); then ok "macOS $V"
else miss "macOS 15 or newer (this is $V)" "Update in System Settings > General > Software Update."; fi

XCODE=0
if X=$(xcodebuild -version 2>/dev/null); then ok "${X%%$'\n'*}"; XCODE=1
elif [[ -d /Applications/Xcode.app ]]; then
  miss "Xcode is installed but not selected or not set up" "Run:  sudo xcode-select -s /Applications/Xcode.app" "Then: sudo xcodebuild -license accept"
else miss "Xcode" "Install it from the App Store (free, several GB) and open it once." "The Command Line Tools alone are not enough."; fi

if (( XCODE )); then
  if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    if ask "The Metal Toolchain (Apple's shader compiler) is missing. Download it from Apple now?"; then
      xcodebuild -downloadComponent MetalToolchain
    fi
  fi
  if xcrun -sdk macosx metal --version >/dev/null 2>&1; then ok "Metal Toolchain"
  else miss "the Metal Toolchain (Apple's shader compiler)" "Run:  xcodebuild -downloadComponent MetalToolchain"; fi
fi

NEED=88 # Rust 1.88, the newest version one of our libraries asks for
[[ -f $HOME/.cargo/env ]] && source $HOME/.cargo/env
if ! command -v cargo >/dev/null; then
  if ask "Rust is missing. Install it with the official installer from https://rustup.rs now?"; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
    [[ -f $HOME/.cargo/env ]] && source $HOME/.cargo/env
  fi
fi
if command -v cargo >/dev/null && R=$(rustc --version 2>/dev/null); then
  M=${${R#rustc }%% *}; A=(${(s:.:)M})
  if (( A[1] > 1 || A[2] >= NEED )); then ok "Rust $M"
  else miss "Rust 1.$NEED or newer (this is $M)" "Run:  rustup update"; fi
else miss "Rust" "Install it from https://rustup.rs"; fi

if [[ -d /Applications/Blender.app ]] || command -v blender >/dev/null; then ok "Blender (optional, Reevee runs without it)"
else echo "  note     Blender not found. It is optional: Reevee runs without it."; fi

if (( MISSING )); then echo; echo "Get what is missing, then run ./setup.sh again."; exit 1; fi
(( CHECK )) && { echo; echo "Everything is there."; exit 0 }

echo; echo "Building Reevee (the first time downloads its Rust libraries from crates.io)"
cargo build --release --locked || { echo; echo "The build failed. The message above says why."; exit 1 }
echo; echo "Done. Now try:  ./render_example.sh"
