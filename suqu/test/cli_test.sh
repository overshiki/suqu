#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf 'usage: cli_test.sh <suquc>\n' >&2
  exit 2
fi

suquc=$1
fixture_dir=$(mktemp -d)
trap 'rm -rf "$fixture_dir"' EXIT

fail() {
  printf 'cli_test: %s\n' "$1" >&2
  exit 1
}

cat > "$fixture_dir/valid.json" <<'JSON'
{
  "structure_index": [1],
  "capacitance": [[80e-15]],
  "inductance": [[1.2e-9]],
  "resistance": [[1000.0]],
  "flux": [[]],
  "trunc_ener_level": [5],
  "junc_ratio": [[1.0]]
}
JSON

cat > "$fixture_dir/missing-field.json" <<'JSON'
{"structure_index":[1],"capacitance":[[80e-15]],"inductance":[[1.2e-9]],
 "resistance":[[1000]],"flux":[[]],"trunc_ener_level":[5]}
JSON

cat > "$fixture_dir/ragged.json" <<'JSON'
{"structure_index":[1],"capacitance":[[80e-15,1]],"inductance":[[1.2e-9]],
 "resistance":[[1000]],"flux":[[]],"trunc_ener_level":[5],"junc_ratio":[[1]]}
JSON

cat > "$fixture_dir/malformed.json" <<'JSON'
{"structure_index":[1],"capacitance":[[80e-15]],"inductance":[[1.2e-9]],
 "resistance":[[1000]],"flux":[[]],"trunc_ener_level":[5],"junc_ratio":[[1]]
JSON

cat > "$fixture_dir/invalid-structure.json" <<'JSON'
{"structure_index":[3],"capacitance":[[80e-15]],"inductance":[[1.2e-9]],
 "resistance":[[1000]],"flux":[[]],"trunc_ener_level":[5],"junc_ratio":[[1]]}
JSON

"$suquc" "$fixture_dir/valid.json" > "$fixture_dir/stdout.ir.json" \
  2> "$fixture_dir/stdout.err"
[[ ! -s "$fixture_dir/stdout.err" ]] || fail 'successful stdout compilation wrote stderr'
"$suquc" "$fixture_dir/valid.json" -o "$fixture_dir/short.ir.json" \
  > "$fixture_dir/short.out" 2> "$fixture_dir/short.err"
[[ ! -s "$fixture_dir/short.out" ]] || fail '-o wrote IR to stdout'
[[ ! -s "$fixture_dir/short.err" ]] || fail '-o wrote stderr'
cmp -s "$fixture_dir/stdout.ir.json" "$fixture_dir/short.ir.json" \
  || fail '-o output differs from stdout'
"$suquc" --output "$fixture_dir/long.ir.json" "$fixture_dir/valid.json" \
  > "$fixture_dir/long.out" 2> "$fixture_dir/long.err"
cmp -s "$fixture_dir/stdout.ir.json" "$fixture_dir/long.ir.json" \
  || fail '--output output differs from stdout'
"$suquc" "$fixture_dir/valid.json" --static-demo -o "$fixture_dir/static.ir.json" \
  > "$fixture_dir/static.out" 2> "$fixture_dir/static.err"
[[ ! -s "$fixture_dir/static.out" ]] || fail '--static-demo wrote IR to stdout'
[[ ! -s "$fixture_dir/static.err" ]] || fail '--static-demo wrote stderr'
grep -q '"op": "build_operator"' "$fixture_dir/static.ir.json" \
  || fail '--static-demo did not emit static operators'
grep -q '"op": "truncate"' "$fixture_dir/static.ir.json" \
  || fail '--static-demo did not emit truncation'
sed 's/"flux": \[\[\]\]/"flux": [[0.125]]/' "$fixture_dir/valid.json" > "$fixture_dir/hamiltonian.json"
"$suquc" "$fixture_dir/hamiltonian.json" --hamiltonian --charge-offsets 0.2 \
  -o "$fixture_dir/hamiltonian.ir.json" > "$fixture_dir/hamiltonian.out" 2> "$fixture_dir/hamiltonian.err"
[[ ! -s "$fixture_dir/hamiltonian.out" ]] || fail '--hamiltonian wrote IR to stdout'
[[ ! -s "$fixture_dir/hamiltonian.err" ]] || fail '--hamiltonian wrote stderr'
grep -q '"label": "hamiltonian_2pi_GHz"' "$fixture_dir/hamiltonian.ir.json" \
  || fail '--hamiltonian lacks final matrix result'
grep -q '"label": "hamiltonian_workspace_2pi_GHz"' "$fixture_dir/hamiltonian.ir.json" \
  || fail '--hamiltonian lacks workspace matrix result'
sed 's/"trunc_ener_level": \[5\]/"trunc_ener_level": [3]/' "$fixture_dir/hamiltonian.json" > "$fixture_dir/spectrum.json"
"$suquc" "$fixture_dir/spectrum.json" --hamiltonian --spectrum \
  -o "$fixture_dir/spectrum.ir.json" > "$fixture_dir/spectrum.out" 2> "$fixture_dir/spectrum.err"
[[ ! -s "$fixture_dir/spectrum.out" ]] || fail '--spectrum wrote IR to stdout'
grep -q '"op": "analyze_spectrum"' "$fixture_dir/spectrum.ir.json" \
  || fail '--spectrum lacks analysis operation'
grep -q '"op": "diagonalize_operand"' "$fixture_dir/spectrum.ir.json" \
  || fail '--spectrum lacks Hamiltonian operand diagonalization'
printf '{"flux":[[0.125]]}\n' > "$fixture_dir/patch.json"
"$suquc" "$fixture_dir/hamiltonian.json" --patch "$fixture_dir/patch.json" \
  -o "$fixture_dir/patch.ir.json" > "$fixture_dir/patch.out" 2> "$fixture_dir/patch.err"
[[ ! -s "$fixture_dir/patch.out" ]] || fail '--patch wrote IR to stdout'
grep -q '"label": "ec_2pi_GHz"' "$fixture_dir/patch.ir.json" \
  || fail '--patch lacks rebuilt Ec result'
printf '[{"flux":[[0.0]]},{"flux":[[0.125]]}]\n' > "$fixture_dir/sweep.json"
"$suquc" "$fixture_dir/hamiltonian.json" --sweep "$fixture_dir/sweep.json" \
  -o "$fixture_dir/sweep-programs.json" > "$fixture_dir/sweep.out" 2> "$fixture_dir/sweep.err"
[[ ! -s "$fixture_dir/sweep.out" ]] || fail '--sweep wrote programs to stdout'
grep -q '"programs"' "$fixture_dir/sweep-programs.json" \
  || fail '--sweep lacks program list'
"$suquc" --help > "$fixture_dir/help.out" 2> "$fixture_dir/help.err"
grep -q 'Usage: suquc' "$fixture_dir/help.out" || fail '--help lacks usage text'
[[ ! -s "$fixture_dir/help.err" ]] || fail '--help wrote stderr'
"$suquc" --version > "$fixture_dir/version.out" 2> "$fixture_dir/version.err"
grep -q 'IR schema 1' "$fixture_dir/version.out" || fail '--version lacks schema version'

expect_error() {
  local expected_status=$1
  local expected_text=$2
  shift 2
  set +e
  "$suquc" "$@" > "$fixture_dir/error.out" 2> "$fixture_dir/error.err"
  local status=$?
  set -e
  [[ $status -eq $expected_status ]] \
    || fail "expected exit $expected_status for $*, got $status"
  grep -Fq -- "$expected_text" "$fixture_dir/error.err" \
    || fail "missing error text '$expected_text' for $*"
  [[ ! -s "$fixture_dir/error.out" ]] || fail "error for $* wrote stdout"
}

expect_error 2 'missing input file'
expect_error 2 'unknown option: --unknown' --unknown
expect_error 2 'more than one input file specified' "$fixture_dir/valid.json" extra.json
expect_error 2 'output file specified more than once' "$fixture_dir/valid.json" -o a -o b
expect_error 2 'missing path after output option' "$fixture_dir/valid.json" -o
expect_error 2 '--static-demo specified more than once' "$fixture_dir/valid.json" --static-demo --static-demo
expect_error 2 'compile modes are mutually exclusive' "$fixture_dir/valid.json" --static-demo --hamiltonian
expect_error 2 'missing values after --charge-offsets' "$fixture_dir/valid.json" --hamiltonian --charge-offsets
expect_error 1 '--charge-offsets requires --hamiltonian' "$fixture_dir/valid.json" --charge-offsets 0.2
expect_error 2 'invalid charge offset: nope' "$fixture_dir/valid.json" --hamiltonian --charge-offsets nope
expect_error 2 '--spectrum specified more than once' "$fixture_dir/spectrum.json" --hamiltonian --spectrum --spectrum
expect_error 1 '--spectrum requires --hamiltonian' "$fixture_dir/spectrum.json" --spectrum
expect_error 2 'compile modes are mutually exclusive' "$fixture_dir/hamiltonian.json" --patch "$fixture_dir/patch.json" --sweep "$fixture_dir/sweep.json"
printf '{"unknown":1}\n' > "$fixture_dir/unknown-patch.json"
expect_error 1 'Unknown parameter name: unknown' "$fixture_dir/hamiltonian.json" --patch "$fixture_dir/unknown-patch.json"
printf '[{"flux":[[0.1]],"charges":[0.2]}]\n' > "$fixture_dir/multi-sweep.json"
expect_error 1 'sweep entries may only change flux' "$fixture_dir/hamiltonian.json" --sweep "$fixture_dir/multi-sweep.json"
printf '{"capac":[[1,2]]}\n' > "$fixture_dir/invalid-patch.json"
expect_error 1 'capacitance must be a square matrix' "$fixture_dir/hamiltonian.json" --patch "$fixture_dir/invalid-patch.json"
expect_error 2 '--version cannot be combined with other arguments' "$fixture_dir/valid.json" --version
expect_error 1 'No such file or directory' "$fixture_dir/does-not-exist.json"
expect_error 1 'failed to parse input JSON' "$fixture_dir/malformed.json"
expect_error 1 'missing required field "junc_ratio"' "$fixture_dir/missing-field.json"
expect_error 1 'field "capacitance" row 0 must have 1 columns' "$fixture_dir/ragged.json"
expect_error 1 'entry 0 must be 1 (grounded) or 2 (floating)' "$fixture_dir/invalid-structure.json"
expect_error 1 'output error:' "$fixture_dir/valid.json" -o "$fixture_dir"

[[ ! -e "$fixture_dir/failed.ir.json" ]] || fail 'unexpected pre-existing output fixture'
expect_error 1 'missing required field "junc_ratio"' \
  "$fixture_dir/missing-field.json" -o "$fixture_dir/failed.ir.json"
[[ ! -e "$fixture_dir/failed.ir.json" ]] || fail 'failed compilation created an output file'
