#pragma once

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

// Summary of the most recent execute_program call on this thread, for
// optional --stats diagnostics on stderr.
std::string last_run_summary();

} // namespace suqu::cuda
