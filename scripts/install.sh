#!/usr/bin/env bash
# Build and install the two Suqu executables:
#   suquc       - OCaml compiler (circuit JSON -> IR JSON)
#   suqu_engine - C++/Eigen numerical engine (IR JSON -> results JSON)
#
# Both are copied into <prefix>/bin (default: ~/.local/bin).
#
# Usage:
#   scripts/install.sh                 # build both, install to ~/.local
#   scripts/install.sh --prefix /opt/suqu
#   scripts/install.sh --bindir ~/bin
#   scripts/install.sh --skip-build    # install existing build artifacts
#
# `dune install` remains available and installs only `suquc` into the active
# opam switch; this script is the one that also installs the C++ engine.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

prefix="${PREFIX:-$HOME/.local}"
bindir=""
skip_build=0

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) prefix="${2:?--prefix needs a value}"; shift 2 ;;
    --prefix=*) prefix="${1#*=}"; shift ;;
    --bindir) bindir="${2:?--bindir needs a value}"; shift 2 ;;
    --bindir=*) bindir="${1#*=}"; shift ;;
    --skip-build) skip_build=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$bindir" ]]; then
  bindir="$prefix/bin"
fi

die() { echo "install.sh: $*" >&2; exit 1; }

compiler_artifact="_build/default/suqu/bin/suquc.exe"
engine_artifact="_build_cpp/suqu_engine"

if [[ "$skip_build" -eq 0 ]]; then
  command -v dune >/dev/null 2>&1 || die "dune not found; run 'eval \$(opam env)' first"
  echo "==> building suquc (dune)"
  dune build @all

  echo "==> building suqu_engine (cmake)"
  command -v cmake >/dev/null 2>&1 || die "cmake not found (needed for suqu_engine)"
  ./scripts/build_cpp.sh
fi

[[ -x "$compiler_artifact" ]] || die "missing $compiler_artifact (build first or drop --skip-build)"
[[ -x "$engine_artifact" ]] || die "missing $engine_artifact (build first or drop --skip-build)"

mkdir -p "$bindir"
[[ -w "$bindir" ]] || die "cannot write to $bindir (try sudo, or --bindir/--prefix)"

echo "==> installing into $bindir"
install -m 0755 "$compiler_artifact" "$bindir/suquc"
install -m 0755 "$engine_artifact" "$bindir/suqu_engine"

echo "==> installed:"
echo "    $bindir/suquc        ($("$bindir/suquc" --version))"
echo "    $bindir/suqu_engine"

# Smoke test: compile an example and run the engine over the generated IR.
tmp_ir="$(mktemp "${TMPDIR:-/tmp}/suqu-install-smoke.XXXXXX.json")"
trap 'rm -f "$tmp_ir"' EXIT
"$bindir/suquc" examples/single_qubit.json -o "$tmp_ir"
"$bindir/suqu_engine" "$tmp_ir" >/dev/null
echo "==> smoke test passed (compile -> engine)"

case ":$PATH:" in
  *":$bindir:"*) ;;
  *)
    echo
    echo "WARNING: $bindir is not on your PATH. Add it, e.g.:"
    echo "    export PATH=\"$bindir:\$PATH\""
    ;;
esac
