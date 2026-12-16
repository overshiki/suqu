# Dependencies

## Build-time (OCaml compiler + tools)

| Dependency | Required | Used by | Notes |
|---|---|---|---|
| OCaml | ≥ 5.x | `suqu/` | standard library `Float`, `List` helpers |
| dune | ≥ 3.14 | whole build | `dune-project` declares `(lang dune 3.14)` |
| yojson | ≥ 2.0 | `suqu/lib` | JSON IR serialization/parsing |
| ounit2 | (test only) | `suqu/test`, `tests/` | unit test framework |
| odoc | (doc only) | — | API docs |

`zarith` was previously declared but is unused and has been removed.

## Build-time (C++ engine)

| Dependency | Required | Notes |
|---|---|---|
| CMake | ≥ 3.14 | `cpp/CMakeLists.txt` |
| C++20 compiler | — | `-std=c++20`; `-static-libstdc++` on engine/test targets |
| Eigen3 | ≥ 3.3 | dense `MatrixXcd` + `SparseMatrix`; `find_package(Eigen3 3.3)` |
| CUDA Toolkit | optional | ≥ 12.8 (developed/tested with 13.1); only for `./scripts/build_cuda.sh` (`suqu_engine_cuda`), links `cudart`, `cusolver`, `cublas` |

The engine uses a small self-contained JSON parser in `cpp/include/json.hpp`,
so no external JSON library is required for C++. (A vendored copy of
`nlohmann/json` v3.12.0 also sits under `cpp/include/nlohmann/` but is currently
unused.)

## Test-time (Python, optional for CI parity checks)

Python 3 with NumPy and SciPy is needed to **regenerate** trusted fixtures
(`scripts/export_p*.py`) and to run the Python-driven parity tests registered in
CTest (`cpp/tests/*.py`). The checked-in fixtures let `dune test` run without
Python except for the integration rules, which also require `suquc` and the
engine.

Real **QuTiP is optional and not currently used**: all golden values are
independent NumPy/SciPy references (see `docs/known-differences.md`). QuTiP was
not installable in the development environment; the fixture audit
(`scripts/audit_fixtures.py`) would tag any real-QuTiP fixture with
`reference_class: real_qutip`.

## Runtime

No OCaml or Python runtime is required by `suqu_engine` itself; it is a
standalone statically-linked-binary (libstdc++ static) reading an IR JSON file.

`suquc` is a native OCaml executable (needs no OCaml runtime at run time) that
reads circuit JSON and writes IR JSON. To put **both** `suquc` and
`suqu_engine` on `PATH`, run `./scripts/install.sh` (default prefix
`~/.local`, i.e. `~/.local/bin`). `dune install` installs only `suquc`, into the
active opam switch's `bin/`.

`suqu_engine_cuda` (built by `./scripts/build_cuda.sh`) additionally requires an
NVIDIA GPU with FP64 support and the CUDA runtime libraries (`libcudart`,
`libcusolver`, `libcublas`) at run time. It is single-GPU; select the device
with `CUDA_VISIBLE_DEVICES` or `SUQU_CUDA_DEVICE`.
