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

The engine vendors `nlohmann/json` (header-only, v3.12.0) under
`cpp/include/nlohmann/`, so no external JSON library is required for C++.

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
