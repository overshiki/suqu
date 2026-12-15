#pragma once

#include <ostream>
#include <string>
#include <vector>

#include "engine.hpp"

namespace suqu::cuda {

enum class Backend { Cuda, Cpu };

// Executes an IR v1 program. With Backend::Cuda, evolve/gate_fidelity and
// large Hermitian diagonalizations run on the selected CUDA device
// ($SUQU_CUDA_DEVICE, default 0) and fall back to the CPU engine for small
// eigensolves or dimensions beyond the GPU kernels' shared-memory budget.
std::vector<Value> execute_program(const Json& program, Backend backend = Backend::Cuda);

// Executes either a single IR v1 program ({"version":1,"operations":[...]}) or
// a multi-program envelope ({"version":1,"programs":[...]}) and writes the
// result JSON object to `out`. Envelope output is
// {"version":1,"results":[...]}.
void execute_to_json(const Json& input, Backend backend, std::ostream& out);

// JSON description of backend capabilities for compiler target registration.
std::string capabilities_json();

// Releases cached device buffers held by the current thread's buffer pool.
void clear_device_pool();

// Summary of the most recent execution on this thread, for optional --stats
// diagnostics on stderr.
std::string last_run_summary();

} // namespace suqu::cuda
