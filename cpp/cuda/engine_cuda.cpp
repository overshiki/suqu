#include "engine_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <tuple>
#include <unordered_set>

#include "kernels.cuh"

namespace suqu::cuda {
namespace {

struct RunStats {
  int ket_cases_gpu = 0;
  int ket_cases_cpu = 0;
  int density_cases_gpu = 0;
  int density_cases_cpu = 0;
  int lindblad_structured = 0;
  int eig_gpu = 0;
  int eig_jacobi_gpu = 0;
  int gate_gpu = 0;
  double gpu_seconds = 0.0;
};

thread_local RunStats g_stats;

double finite_number(const Json& json) {
  double value = json.as_number();
  if (!std::isfinite(value)) throw std::runtime_error("IR scalars must be finite");
  return value;
}

std::size_t index_from_json(const Json& json, std::string_view field) {
  double value = finite_number(json);
  if (value < 0 || value != std::floor(value) ||
      value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(std::string(field) + " must be a nonnegative integer");
  }
  return static_cast<std::size_t>(value);
}

const Value& previous_operand(const std::vector<Value>& values, const Json& json,
                              std::string_view operation) {
  std::size_t operand = index_from_json(json, "operand");
  if (operand >= values.size()) {
    throw std::runtime_error(std::string(operation) + " operand must refer to an earlier slot");
  }
  return values[operand];
}

long env_long(const char* name, long fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  char* end = nullptr;
  long value = std::strtol(raw, &end, 10);
  return (end != nullptr && *end == '\0') ? value : fallback;
}

// Multi-GPU configuration (docs/parallel-execution-design.md). Ordinals refer
// to devices visible to the process (after CUDA_VISIBLE_DEVICES filtering).
// SUQU_CUDA_DEVICES is a comma-separated list; otherwise
// SUQU_CUDA_DEVICE_COUNT devices starting at SUQU_CUDA_DEVICE (default 1).
std::vector<int> active_devices() {
  static const std::vector<int> devices = [] {
    const int total = device_count();
    std::vector<int> picked;
    if (const char* list = std::getenv("SUQU_CUDA_DEVICES")) {
      std::stringstream stream(list);
      std::string token;
      while (std::getline(stream, token, ',')) {
        char* end = nullptr;
        const long value = std::strtol(token.c_str(), &end, 10);
        while (end != nullptr && *end == ' ') ++end;
        if (end == token.c_str() || (end != nullptr && *end != '\0')) continue;
        if (value < 0 || value >= total) continue;
        if (std::find(picked.begin(), picked.end(), static_cast<int>(value)) == picked.end()) {
          picked.push_back(static_cast<int>(value));
        }
      }
    }
    if (picked.empty()) {
      const long count = std::clamp(env_long("SUQU_CUDA_DEVICE_COUNT", 1), 1L, 64L);
      const int base = static_cast<int>(env_long("SUQU_CUDA_DEVICE", 0));
      for (long i = 0; i < count; ++i) {
        const int ordinal = base + static_cast<int>(i);
        if (ordinal >= 0 && ordinal < total &&
            std::find(picked.begin(), picked.end(), ordinal) == picked.end()) {
          picked.push_back(ordinal);
        }
      }
    }
    if (picked.empty()) picked.push_back(static_cast<int>(env_long("SUQU_CUDA_DEVICE", 0)));
    return picked;
  }();
  return devices;
}

// One persistent worker thread per device; each worker owns its CUDA context
// (contexts are thread-local, and the DeviceBuffer pool is thread_local too).
class DeviceWorkerPool {
 public:
  DeviceWorkerPool() = default;
  DeviceWorkerPool(const DeviceWorkerPool&) = delete;
  DeviceWorkerPool& operator=(const DeviceWorkerPool&) = delete;
  ~DeviceWorkerPool() { shutdown(); }

  void configure(const std::vector<int>& ordinals) {
    shutdown();
    std::lock_guard<std::mutex> lock(mutex_);
    ordinals_ = ordinals;
    device_ready_.assign(ordinals_.size(), false);
    stop_ = false;
    for (std::size_t g = 0; g < ordinals_.size(); ++g) {
      // Start each worker at the current generation: shutdown() bumped the
      // generation above, and workers must not act on pre-spawn generations.
      const std::size_t start_generation = generation_;
      workers_.emplace_back([this, g, start_generation] {
        worker_loop(g, start_generation);
      });
    }
  }

  bool matches(const std::vector<int>& ordinals) const {
    return ordinals_ == ordinals;
  }

  std::size_t size() const { return ordinals_.size(); }

  // Runs task(g) on the worker owning device g, for every g, concurrently;
  // blocks until all complete and rethrows the first worker exception.
  void run_all(const std::function<void(std::size_t)>& task) {
    if (ordinals_.empty()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = &task;
      remaining_ = ordinals_.size();
      first_error_ = nullptr;
      ++generation_;
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return remaining_ == 0; });
    task_ = nullptr;
    if (first_error_) std::rethrow_exception(first_error_);
  }

 private:
  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    cv_.notify_all();
    for (auto& worker : workers_) worker.join();
    workers_.clear();
  }

  void worker_loop(std::size_t g, std::size_t seen_generation) {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      cv_.wait(lock, [&] { return stop_ || generation_ != seen_generation; });
      if (stop_) return;
      seen_generation = generation_;
      const std::function<void(std::size_t)>* task = task_;
      lock.unlock();
      try {
        if (!device_ready_[g]) {
          std::string error;
          if (!select_device(ordinals_[g], error)) throw std::runtime_error(error);
          device_ready_[g] = true;
        }
        (*task)(g);
      } catch (...) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!first_error_) first_error_ = std::current_exception();
      }
      lock.lock();
      if (--remaining_ == 0) done_cv_.notify_all();
    }
  }

  std::vector<std::thread> workers_;
  std::vector<int> ordinals_;
  std::vector<char> device_ready_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  bool stop_ = false;
  std::size_t generation_ = 0;
  const std::function<void(std::size_t)>* task_ = nullptr;  // guarded by mutex_
  std::size_t remaining_ = 0;                               // guarded by mutex_
  std::exception_ptr first_error_;                          // guarded by mutex_
};

DeviceWorkerPool& device_pool() {
  static DeviceWorkerPool pool;
  return pool;
}

DeviceWorkerPool& configured_device_pool() {
  const std::vector<int> devices = active_devices();
  DeviceWorkerPool& pool = device_pool();
  if (pool.size() != devices.size() || !pool.matches(devices)) pool.configure(devices);
  return pool;
}

// Shards a case batch across devices and launches concurrently. Cases are
// sorted by descending trajectory length and dealt round-robin (LPT
// scheduling, docs/parallel-execution-design.md). Outputs are reassembled in
// the original case order with a global max_T stride. Returns false with an
// "exceeds GPU"-style error when the caller should fall back to CPU; throws
// on hard launch errors.
template <typename CaseInput, typename Launch>
bool launch_sharded(const std::vector<CaseInput>& inputs,
                    const std::vector<int>& lengths,
                    const std::vector<int>& devices,
                    DeviceWorkerPool& pool,
                    const Launch& launch,
                    std::size_t value_per_time,
                    std::vector<Complex>& output,
                    std::string& error) {
  const std::size_t B = inputs.size();
  const std::vector<int> order = descending_work_order(lengths);
  const std::size_t G = devices.size();
  std::vector<std::vector<CaseInput>> shards(G);
  std::vector<std::vector<int>> shard_orig(G);
  std::vector<int> shard_max_T(G, 1);
  for (std::size_t rank = 0; rank < B; ++rank) {
    const std::size_t g = rank % G;
    const int orig = order[rank];
    shards[g].push_back(inputs[orig]);
    shard_orig[g].push_back(orig);
    shard_max_T[g] = std::max(shard_max_T[g], lengths[orig]);
  }
  std::vector<std::vector<Complex>> shard_out(G);
  std::vector<std::string> shard_error(G);
  std::vector<char> shard_ok(G, 0);
  pool.run_all([&](std::size_t g) {
    shard_ok[g] = launch(g, shards[g], shard_out[g], shard_error[g]) ? 1 : 0;
  });
  for (std::size_t g = 0; g < G; ++g) {
    if (!shard_ok[g]) {
      if (shard_error[g].find("exceeds GPU") != std::string::npos) {
        error = shard_error[g];
        return false;
      }
      throw std::runtime_error(shard_error[g]);
    }
  }
  const std::size_t max_T =
      static_cast<std::size_t>(*std::max_element(lengths.begin(), lengths.end()));
  output.assign(B * max_T * value_per_time, Complex(0.0, 0.0));
  for (std::size_t g = 0; g < G; ++g) {
    for (std::size_t b = 0; b < shards[g].size(); ++b) {
      const int orig = shard_orig[g][b];
      const std::size_t T = static_cast<std::size_t>(lengths[orig]);
      const Complex* src = shard_out[g].data() +
                           b * static_cast<std::size_t>(shard_max_T[g]) * value_per_time;
      Complex* dst = output.data() +
                     static_cast<std::size_t>(orig) * max_T * value_per_time;
      std::copy_n(src, T * value_per_time, dst);
    }
  }
  return true;
}

int eig_min_dim() {
  // Measured crossover on RTX 5090 vs AVX-512 Xeon is between d=1024 and
  // d=2048; below that, CPU Eigen avoids CUDA/cuSOLVER startup and FP64 limits.
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_EIG_MIN_DIM", 1536)));
  return value;
}

int evolve_min_dim() {
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_EVOLVE_MIN_DIM", 1)));
  return value;
}

thread_local int g_max_batch_override = 0;

int max_batch_cases() {
  if (g_max_batch_override > 0) return g_max_batch_override;
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_MAX_BATCH", 65536)));
  return value;
}

int max_ket_dim() {
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_MAX_KET_DIM", 512)));
  return value;
}

int jacobi_min_batch() {
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_JACOBI_MIN_BATCH", 8)));
  return value;
}

int jacobi_max_dim() {
  static const int value = std::clamp(static_cast<int>(env_long("SUQU_CUDA_JACOBI_MAX_DIM", 32)), 1, 32);
  return value;
}

Matrix validate_hermitian(const Matrix& matrix) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.cols()) {
    throw std::runtime_error("diagonalize requires a nonempty square matrix");
  }
  double scale = matrix.cwiseAbs().maxCoeff();
  double asymmetry = (matrix - matrix.adjoint()).cwiseAbs().maxCoeff();
  if (asymmetry > tolerance(1e-14, 1e-13, scale)) {
    throw std::runtime_error("diagonalize requires a Hermitian matrix");
  }
  return (matrix + matrix.adjoint()) * 0.5;
}

Spectrum diagonalize_host(const Matrix& matrix) {
  Matrix hermitian = validate_hermitian(matrix);
  Eigen::SelfAdjointEigenSolver<Matrix> solver;
  solver.compute(hermitian, Eigen::ComputeEigenvectors);
  if (solver.info() != Eigen::Success) throw std::runtime_error("eigensolver failed");
  if (!solver.eigenvalues().allFinite() || !solver.eigenvectors().allFinite()) {
    throw std::runtime_error("eigensolver produced non-finite results");
  }
  return Spectrum{solver.eigenvalues(), solver.eigenvectors()};
}

Value diagonalize_gpu(const Matrix& matrix) {
  Matrix hermitian = validate_hermitian(matrix);
  const int d = static_cast<int>(hermitian.rows());
  Eigen::VectorXd eigenvalues(d);
  Matrix eigenvectors(d, d);
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  if (!launch_diagonalize(d, reinterpret_cast<const Complex*>(hermitian.data()),
                          eigenvalues.data(), reinterpret_cast<Complex*>(eigenvectors.data()), error)) {
    throw std::runtime_error(error);
  }
  auto t1 = std::chrono::steady_clock::now();
  g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();
  ++g_stats.eig_gpu;
  if (!eigenvalues.allFinite() || !eigenvectors.allFinite()) {
    throw std::runtime_error("eigensolver produced non-finite results");
  }
  return Spectrum{std::move(eigenvalues), std::move(eigenvectors)};
}

void solve_hermitian_batch(const std::vector<Matrix>& inputs, bool use_cuda,
                           std::vector<Spectrum>& outputs) {
  outputs.clear();
  outputs.reserve(inputs.size());
  if (inputs.empty()) return;
  const int d = static_cast<int>(inputs.front().rows());
  if (!use_cuda || static_cast<int>(inputs.size()) < jacobi_min_batch() || d > jacobi_max_dim()) {
    for (const auto& m : inputs) outputs.push_back(diagonalize_host(m));
    return;
  }

  std::vector<Matrix> symmetrized;
  symmetrized.reserve(inputs.size());
  std::vector<Complex> flat;
  flat.reserve(static_cast<std::size_t>(inputs.size()) * d * d);
  for (const auto& m : inputs) {
    symmetrized.push_back(validate_hermitian(m));
    const auto* ptr = reinterpret_cast<const Complex*>(symmetrized.back().data());
    flat.insert(flat.end(), ptr, ptr + static_cast<std::size_t>(d) * d);
  }
  std::vector<double> evals(static_cast<std::size_t>(inputs.size()) * d);
  std::vector<Complex> evecs(static_cast<std::size_t>(inputs.size()) * d * d);
  std::vector<int> converged;
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  if (!launch_jacobi_batch(d, static_cast<int>(inputs.size()), flat.data(),
                           evals.data(), evecs.data(), converged, error)) {
    throw std::runtime_error(error);
  }
  auto t1 = std::chrono::steady_clock::now();
  g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();

  for (std::size_t b = 0; b < inputs.size(); ++b) {
    if (converged[b] == 0) {
      outputs.push_back(diagonalize_host(inputs[b]));
      continue;
    }
    ++g_stats.eig_jacobi_gpu;
    Eigen::VectorXd ev(d);
    Matrix evec(d, d);
    std::copy_n(evals.data() + b * d, d, ev.data());
    std::copy_n(evecs.data() + b * d * d, static_cast<std::size_t>(d) * d,
                reinterpret_cast<Complex*>(evec.data()));
    if (!ev.allFinite() || !evec.allFinite()) {
      throw std::runtime_error("eigensolver produced non-finite results");
    }
    outputs.push_back(Spectrum{std::move(ev), std::move(evec)});
  }
}

struct ParsedEvolve {
  std::size_t slot = 0;
  const Json* source = nullptr;
  Matrix static_hamiltonian;
  std::vector<Matrix> drive_operators;
  std::vector<std::vector<Complex>> drive_samples;
  std::vector<double> time_points;
  Vector initial_state;
  bool needs_ground_state = false;
  std::vector<Matrix> collapse_operators;
  std::vector<Matrix> collapse_ldl;
  LindbladStructure structure;

  bool lindblad() const { return !collapse_operators.empty(); }
  std::tuple<int, int, int, bool> key() const {
    return {static_cast<int>(static_hamiltonian.rows()),
            static_cast<int>(drive_operators.size()),
            static_cast<int>(collapse_operators.size()), lindblad()};
  }
};

bool is_diagonal_matrix(const Matrix& m) {
  for (Eigen::Index c = 0; c < m.cols(); ++c)
    for (Eigen::Index r = 0; r < m.rows(); ++r)
      if (r != c && m(r, c) != Complex(0.0, 0.0)) return false;
  return true;
}

void analyze_lindblad_structure(ParsedEvolve& out) {
  const Eigen::Index d = out.static_hamiltonian.rows();
  out.structure = LindbladStructure{};
  out.structure.h0_diagonal = is_diagonal_matrix(out.static_hamiltonian) ? 1 : 0;
  for (const auto& drv : out.drive_operators)
    out.structure.drive_diagonal.push_back(is_diagonal_matrix(drv) ? 1 : 0);

  for (std::size_t k = 0; k < out.collapse_operators.size(); ++k) {
    const auto& L = out.collapse_operators[k];
    const auto& Ldl = out.collapse_ldl[k];
    int nonzero = 0;
    Eigen::Index p = 0, q = 0;
    for (Eigen::Index c = 0; c < d; ++c) {
      for (Eigen::Index r = 0; r < d; ++r) {
        if (L(r, c) != Complex(0.0, 0.0)) {
          ++nonzero;
          p = r;
          q = c;
        }
      }
    }
    if (nonzero <= 1) {
      out.structure.collapse_kind.push_back(static_cast<int>(CollapseKind::SingleEntry));
      out.structure.collapse_p.push_back(static_cast<int>(p));
      out.structure.collapse_q.push_back(static_cast<int>(q));
      out.structure.collapse_w.push_back(nonzero == 1 ? std::norm(L(p, q)) : 0.0);
      out.structure.diag_coeff.insert(out.structure.diag_coeff.end(),
                                      static_cast<std::size_t>(d) * d, Complex(0.0, 0.0));
    } else if (is_diagonal_matrix(L)) {
      out.structure.collapse_kind.push_back(static_cast<int>(CollapseKind::Diagonal));
      out.structure.collapse_p.push_back(0);
      out.structure.collapse_q.push_back(0);
      out.structure.collapse_w.push_back(0.0);
      for (Eigen::Index c = 0; c < d; ++c) {
        for (Eigen::Index r = 0; r < d; ++r) {
          out.structure.diag_coeff.push_back(
              L(r, r) * std::conj(L(c, c)) - 0.5 * (Ldl(r, r) + Ldl(c, c)));
        }
      }
    } else {
      out.structure.collapse_kind.push_back(static_cast<int>(CollapseKind::Dense));
      out.structure.collapse_p.push_back(0);
      out.structure.collapse_q.push_back(0);
      out.structure.collapse_w.push_back(0.0);
      out.structure.diag_coeff.insert(out.structure.diag_coeff.end(),
                                      static_cast<std::size_t>(d) * d, Complex(0.0, 0.0));
    }
  }
}

ParsedEvolve parse_evolve(const Json& operation, const std::vector<Value>& values, std::size_t slot) {
  ParsedEvolve out;
  out.slot = slot;
  out.source = &operation;
  if (operation["static_hamiltonian"].is_object() || operation["static_hamiltonian"].is_array()) {
    out.static_hamiltonian = matrix_from_json(operation["static_hamiltonian"]);
  } else if (operation["static_hamiltonian_operand"].is_number()) {
    std::size_t operand = index_from_json(operation["static_hamiltonian_operand"], "static_hamiltonian_operand");
    if (operand >= values.size()) {
      throw std::runtime_error("evolve static_hamiltonian_operand must refer to an earlier slot");
    }
    out.static_hamiltonian = as_dense(values[operand], "evolve");
  } else {
    throw std::runtime_error("evolve requires a static_hamiltonian");
  }
  if (out.static_hamiltonian.rows() == 0 || out.static_hamiltonian.rows() != out.static_hamiltonian.cols()) {
    throw std::runtime_error("evolve static_hamiltonian must be a nonempty square matrix");
  }

  const auto& time_json = operation["time_points"].as_array();
  const std::size_t num_times = time_json.size();
  if (num_times < 2) throw std::runtime_error("evolve requires at least two time points");
  out.time_points.resize(num_times);
  for (std::size_t i = 0; i < num_times; ++i) out.time_points[i] = finite_number(time_json[i]);
  for (std::size_t i = 1; i < num_times; ++i) {
    if (out.time_points[i] <= out.time_points[i - 1]) {
      throw std::runtime_error("evolve time_points must be strictly increasing");
    }
  }

  const auto& operators_json = operation["drive_operators"].as_array();
  const auto& samples_json = operation["drive_samples"].as_array();
  for (const auto& op_json : operators_json) {
    out.drive_operators.push_back(matrix_from_json(op_json));
  }
  bool has_drive_operands = operation.as_object().count("drive_operands") > 0 &&
                            !operation["drive_operands"].is_null();
  if (has_drive_operands) {
    for (const auto& operand_json : operation["drive_operands"].as_array()) {
      std::size_t operand = index_from_json(operand_json, "drive_operands");
      if (operand >= values.size()) {
        throw std::runtime_error("evolve drive_operands must refer to earlier slots");
      }
      out.drive_operators.push_back(as_dense(values[operand], "evolve"));
    }
  }
  if (out.drive_operators.size() != samples_json.size()) {
    throw std::runtime_error("evolve drive operator/sample counts differ");
  }
  for (std::size_t k = 0; k < out.drive_operators.size(); ++k) {
    if (out.drive_operators[k].rows() != out.static_hamiltonian.rows() ||
        out.drive_operators[k].cols() != out.static_hamiltonian.cols()) {
      throw std::runtime_error("evolve drive operator dimension must match static_hamiltonian");
    }
    const auto& row = samples_json[k].as_array();
    if (row.size() != num_times) {
      throw std::runtime_error("each drive_samples row must match time_points length");
    }
    std::vector<Complex> samples(num_times);
    for (std::size_t i = 0; i < num_times; ++i) samples[i] = scalar_from_json(row[i]);
    out.drive_samples.push_back(std::move(samples));
  }

  if (operation.as_object().count("collapse_operators") > 0 && !operation["collapse_operators"].is_null()) {
    for (const auto& op_json : operation["collapse_operators"].as_array()) {
      out.collapse_operators.push_back(matrix_from_json(op_json));
    }
  }
  if (operation.as_object().count("collapse_operands") > 0 && !operation["collapse_operands"].is_null()) {
    for (const auto& operand_json : operation["collapse_operands"].as_array()) {
      std::size_t operand = index_from_json(operand_json, "collapse_operands");
      if (operand >= values.size()) {
        throw std::runtime_error("evolve collapse_operands must refer to earlier slots");
      }
      out.collapse_operators.push_back(as_dense(values[operand], "evolve"));
    }
  }
  for (const auto& c : out.collapse_operators) {
    if (c.rows() != out.static_hamiltonian.rows() || c.cols() != out.static_hamiltonian.cols()) {
      throw std::runtime_error("evolve collapse operator dimension must match static_hamiltonian");
    }
  }
  for (const auto& l : out.collapse_operators) {
    out.collapse_ldl.push_back(l.adjoint() * l);
  }

  const Eigen::Index dimension = out.static_hamiltonian.rows();
  const auto& fields = operation.as_object();
  const auto state_operand_it = fields.find("initial_state_operand");
  const bool has_state_operand =
      state_operand_it != fields.end() && state_operand_it->second.is_number();
  const bool has_literal_state = operation["initial_state"].is_array();
  if (has_literal_state && has_state_operand) {
    throw std::runtime_error("evolve cannot specify both initial_state and initial_state_operand");
  }
  if (has_literal_state) {
    const auto& init = operation["initial_state"].as_array();
    if (static_cast<Eigen::Index>(init.size()) != dimension) {
      throw std::runtime_error("evolve initial_state dimension must match static_hamiltonian");
    }
    out.initial_state.resize(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) out.initial_state(i) = scalar_from_json(init[i]);
  } else if (has_state_operand) {
    std::size_t operand = index_from_json(state_operand_it->second, "initial_state_operand");
    if (operand >= values.size()) {
      throw std::runtime_error("evolve initial_state_operand must refer to an earlier slot");
    }
    if (!std::holds_alternative<Vector>(values[operand])) {
      throw std::runtime_error("evolve initial_state_operand requires a vector operand");
    }
    out.initial_state = std::get<Vector>(values[operand]);
    if (out.initial_state.size() != dimension) {
      throw std::runtime_error("evolve initial_state_operand dimension must match static_hamiltonian");
    }
  } else {
    (void)validate_hermitian(out.static_hamiltonian);
    out.initial_state = Vector::Zero(dimension);
    out.needs_ground_state = true;
  }
  if (out.lindblad()) analyze_lindblad_structure(out);
  return out;
}

struct ProgramState {
  const JsonArray* operations = nullptr;
  std::vector<Value> values;
  std::vector<bool> unready;
  std::unordered_set<std::string> labels;
  std::vector<std::size_t> deferred_ops;

  void ensure_slot(std::size_t slot) {
    if (values.size() <= slot) {
      values.resize(slot + 1);
      unready.resize(slot + 1, false);
    }
  }

  bool is_unready(std::size_t slot) const {
    return slot < unready.size() && unready[slot];
  }
};

struct PendingEvolve {
  ProgramState* state = nullptr;
  std::size_t slot = 0;
  ParsedEvolve parsed;
};

void resolve_ground_states(std::vector<PendingEvolve>& group, bool use_cuda) {
  std::vector<Matrix> mats;
  std::vector<ParsedEvolve*> targets;
  for (auto& entry : group) {
    if (entry.parsed.needs_ground_state) {
      mats.push_back(entry.parsed.static_hamiltonian);
      targets.push_back(&entry.parsed);
    }
  }
  if (mats.empty()) return;
  std::vector<Spectrum> spectra;
  solve_hermitian_batch(mats, use_cuda, spectra);
  for (std::size_t i = 0; i < targets.size(); ++i) {
    targets[i]->initial_state = spectra[i].eigenvectors.col(0);
    targets[i]->needs_ground_state = false;
  }
}

void flush_ket_group(std::vector<PendingEvolve>& group, bool use_cuda) {
  resolve_ground_states(group, use_cuda);
  const int d = static_cast<int>(group.front().parsed.static_hamiltonian.rows());
  std::vector<KetCaseInput> inputs;
  inputs.reserve(group.size());
  for (const auto& entry : group) {
    const auto& item = entry.parsed;
    KetCaseInput in;
    in.h0 = reinterpret_cast<const Complex*>(item.static_hamiltonian.data());
    in.drives.reserve(item.drive_operators.size());
    in.samples.reserve(item.drive_samples.size());
    for (std::size_t k = 0; k < item.drive_operators.size(); ++k) {
      in.drives.push_back(reinterpret_cast<const Complex*>(item.drive_operators[k].data()));
      in.samples.push_back(reinterpret_cast<const Complex*>(item.drive_samples[k].data()));
    }
    in.time_points = item.time_points.data();
    in.initial_state = reinterpret_cast<const Complex*>(item.initial_state.data());
    in.num_times = static_cast<int>(item.time_points.size());
    inputs.push_back(in);
  }

  int max_T = 1;
  std::vector<int> lengths;
  lengths.reserve(inputs.size());
  for (const auto& in : inputs) {
    max_T = std::max(max_T, in.num_times);
    lengths.push_back(in.num_times);
  }
  std::vector<Complex> output;
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = false;
  const std::vector<int> devices = active_devices();
  if (use_cuda && devices.size() > 1 && inputs.size() >= 2 * devices.size()) {
    DeviceWorkerPool& pool = configured_device_pool();
    auto launch = [&](std::size_t, const std::vector<KetCaseInput>& shard,
                      std::vector<Complex>& out, std::string& err) {
      return launch_ket_batch(d, shard, true, true, out, err);
    };
    ok = launch_sharded(inputs, lengths, devices, pool, launch,
                        static_cast<std::size_t>(d), output, error);
  } else {
    ok = use_cuda && launch_ket_batch(d, inputs, true, true, output, error);
  }
  auto t1 = std::chrono::steady_clock::now();
  if (use_cuda && !ok && error.find("exceeds GPU") == std::string::npos) {
    throw std::runtime_error(error);
  }
  if (ok) {
    g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();
    g_stats.ket_cases_gpu += static_cast<int>(group.size());
    for (std::size_t b = 0; b < group.size(); ++b) {
      const int T = inputs[b].num_times;
      Evolution evo;
      evo.time_points.resize(T);
      for (int t = 0; t < T; ++t) evo.time_points(t) = group[b].parsed.time_points[t];
      evo.states.resize(d, T);
      const Complex* src = output.data() + b * static_cast<std::size_t>(max_T) * d;
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < d; ++i) evo.states(i, t) = src[t * d + i];
      group[b].state->values[group[b].slot] = std::move(evo);
      group[b].state->unready[group[b].slot] = false;
    }
    return;
  }

  g_stats.ket_cases_cpu += static_cast<int>(group.size());
  for (const auto& entry : group) {
    auto& values = entry.state->values;
    values[entry.slot] = execute_static_operation(*entry.parsed.source, entry.slot, values);
    entry.state->unready[entry.slot] = false;
  }
}

void flush_density_group(std::vector<PendingEvolve>& group, bool use_cuda) {
  resolve_ground_states(group, use_cuda);
  const int d = static_cast<int>(group.front().parsed.static_hamiltonian.rows());
  std::vector<DensityCaseInput> inputs;
  inputs.reserve(group.size());
  int max_T = 1;
  std::vector<int> lengths;
  lengths.reserve(group.size());
  for (const auto& entry : group) {
    const auto& item = entry.parsed;
    DensityCaseInput in;
    in.h0 = reinterpret_cast<const Complex*>(item.static_hamiltonian.data());
    for (std::size_t k = 0; k < item.drive_operators.size(); ++k) {
      in.drives.push_back(reinterpret_cast<const Complex*>(item.drive_operators[k].data()));
      in.samples.push_back(reinterpret_cast<const Complex*>(item.drive_samples[k].data()));
    }
    for (std::size_t k = 0; k < item.collapse_operators.size(); ++k) {
      in.collapse.push_back(reinterpret_cast<const Complex*>(item.collapse_operators[k].data()));
      in.collapse_ldl.push_back(reinterpret_cast<const Complex*>(item.collapse_ldl[k].data()));
    }
    in.time_points = item.time_points.data();
    in.initial_state = reinterpret_cast<const Complex*>(item.initial_state.data());
    in.num_times = static_cast<int>(item.time_points.size());
    in.structure = item.structure;
    max_T = std::max(max_T, in.num_times);
    lengths.push_back(in.num_times);
    inputs.push_back(in);
  }

  std::vector<Complex> output;
  std::string error;
  int structured_cases = 0;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = false;
  // launch_density_batch rejects d > kMaxDensityDim with an "exceeds GPU"
  // error so the fallback below routes oversize cases to the CPU engine.
  const std::vector<int> devices = active_devices();
  if (use_cuda && devices.size() > 1 && inputs.size() >= 2 * devices.size()) {
    DeviceWorkerPool& pool = configured_device_pool();
    std::vector<int> shard_structured(devices.size(), 0);
    auto launch = [&](std::size_t g, const std::vector<DensityCaseInput>& shard,
                      std::vector<Complex>& out, std::string& err) {
      return launch_density_batch(d, shard, out, err, &shard_structured[g]);
    };
    ok = launch_sharded(inputs, lengths, devices, pool, launch,
                        static_cast<std::size_t>(d) * static_cast<std::size_t>(d), output, error);
    for (const int count : shard_structured) structured_cases += count;
  } else {
    ok = use_cuda && launch_density_batch(d, inputs, output, error, &structured_cases);
  }
  auto t1 = std::chrono::steady_clock::now();
  if (use_cuda && !ok && error.find("exceeds GPU") == std::string::npos) {
    throw std::runtime_error(error);
  }
  if (ok) {
    g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();
    g_stats.density_cases_gpu += static_cast<int>(group.size());
    g_stats.lindblad_structured += structured_cases;
    const std::size_t n2 = static_cast<std::size_t>(d) * d;
    for (std::size_t b = 0; b < group.size(); ++b) {
      const int T = inputs[b].num_times;
      DensityEvolution evo;
      evo.time_points.resize(T);
      for (int t = 0; t < T; ++t) evo.time_points(t) = group[b].parsed.time_points[t];
      evo.densities.resize(T);
      const Complex* src = output.data() + b * static_cast<std::size_t>(max_T) * n2;
      for (int t = 0; t < T; ++t) {
        evo.densities[t].resize(d, d);
        std::copy_n(src + t * n2, n2, evo.densities[t].data());
      }
      group[b].state->values[group[b].slot] = std::move(evo);
      group[b].state->unready[group[b].slot] = false;
    }
    return;
  }

  g_stats.density_cases_cpu += static_cast<int>(group.size());
  for (const auto& entry : group) {
    auto& values = entry.state->values;
    values[entry.slot] = execute_static_operation(*entry.parsed.source, entry.slot, values);
    entry.state->unready[entry.slot] = false;
  }
}

void flush_pending(std::vector<PendingEvolve>& pending, bool use_cuda) {
  const std::size_t limit = static_cast<std::size_t>(max_batch_cases());
  std::size_t pos = 0;
  while (pos < pending.size()) {
    auto key = pending[pos].parsed.key();
    std::size_t end = pos + 1;
    while (end < pending.size() && end - pos < limit && pending[end].parsed.key() == key) ++end;
    std::vector<PendingEvolve> group(
        std::make_move_iterator(pending.begin() + pos),
        std::make_move_iterator(pending.begin() + end));
    const int d = std::get<0>(key);
    const bool lindblad = std::get<3>(key);
    const bool eligible = use_cuda && d >= evolve_min_dim() && d <= max_ket_dim();
    if (lindblad) {
      flush_density_group(group, eligible);
    } else {
      flush_ket_group(group, eligible);
    }
    pos = end;
  }
  pending.clear();
}

Value execute_gate_fidelity_gpu(const Json& operation, const std::vector<Value>& values, bool& handled) {
  handled = false;
  std::size_t ham_operand = index_from_json(operation["static_hamiltonian_operand"], "static_hamiltonian_operand");
  std::size_t drive_operand = index_from_json(operation["drive_operand"], "drive_operand");
  if (ham_operand >= values.size() || drive_operand >= values.size()) {
    throw std::runtime_error("gate_fidelity operands must refer to earlier slots");
  }
  Matrix static_hamiltonian = as_dense(values[ham_operand], "gate_fidelity");
  Matrix drive_matrix = as_dense(values[drive_operand], "gate_fidelity");
  const Eigen::Index dimension = static_hamiltonian.rows();
  if (dimension < evolve_min_dim() || dimension > max_ket_dim() ||
      dimension != static_hamiltonian.cols()) {
    return {};
  }
  const auto& time_json = operation["time_points"].as_array();
  const std::size_t num_times = time_json.size();
  if (num_times < 2) return {};
  std::vector<double> time_points(num_times);
  for (std::size_t i = 0; i < num_times; ++i) time_points[i] = finite_number(time_json[i]);
  const auto& samples_json = operation["drive_samples"].as_array();
  if (samples_json.size() != num_times) {
    throw std::runtime_error("gate_fidelity drive_samples must match time_points length");
  }
  std::vector<Complex> samples(num_times);
  for (std::size_t i = 0; i < num_times; ++i) samples[i] = scalar_from_json(samples_json[i]);

  const auto& basis_fields = operation.as_object();
  const auto basis_it = basis_fields.find("basis");
  const JsonArray empty_basis;
  const JsonArray& basis_json =
      (basis_it != basis_fields.end() && basis_it->second.is_array()) ? basis_it->second.as_array()
                                                                     : empty_basis;
  const auto basis_operands_it = basis_fields.find("basis_operands");
  const bool has_basis_operands =
      basis_operands_it != basis_fields.end() && basis_operands_it->second.is_array() &&
      !basis_operands_it->second.as_array().empty();
  const bool has_literal_basis = !basis_json.empty();
  if (has_literal_basis && has_basis_operands) {
    throw std::runtime_error("gate_fidelity cannot specify both basis and basis_operands");
  }
  std::vector<Vector> basis;
  if (has_basis_operands) {
    for (const auto& operand_json : basis_operands_it->second.as_array()) {
      std::size_t operand = index_from_json(operand_json, "basis_operands");
      if (operand >= values.size()) {
        throw std::runtime_error("gate_fidelity basis_operands must refer to earlier slots");
      }
      if (!std::holds_alternative<Vector>(values[operand])) {
        throw std::runtime_error("gate_fidelity basis_operands requires vector operands");
      }
      Vector ket = std::get<Vector>(values[operand]);
      if (ket.size() != dimension) {
        throw std::runtime_error("gate_fidelity basis ket dimension mismatch");
      }
      basis.push_back(ket);
    }
  } else {
    for (const auto& ket_json : basis_json) {
      const auto& entries = ket_json.as_array();
      if (static_cast<Eigen::Index>(entries.size()) != dimension) {
        throw std::runtime_error("gate_fidelity basis ket dimension mismatch");
      }
      Vector ket(dimension);
      for (Eigen::Index i = 0; i < dimension; ++i) ket(i) = scalar_from_json(entries[i]);
      basis.push_back(ket);
    }
  }
  if (basis.size() != 2) throw std::runtime_error("gate_fidelity requires two basis kets");
  Matrix target = matrix_from_json(operation["target_unitary"]);
  double phase_shift_rad = finite_number(operation["phase_shift_rad"]);
  std::vector<KetCaseInput> inputs(2);
  std::vector<Vector> evolved(2);
  for (std::size_t b = 0; b < 2; ++b) {
    auto& in = inputs[b];
    in.h0 = reinterpret_cast<const Complex*>(static_hamiltonian.data());
    in.drives.push_back(reinterpret_cast<const Complex*>(drive_matrix.data()));
    in.samples.push_back(reinterpret_cast<const Complex*>(samples.data()));
    in.time_points = time_points.data();
    in.initial_state = reinterpret_cast<const Complex*>(basis[b].data());
    in.num_times = static_cast<int>(num_times);
  }
  std::vector<Complex> output;
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  if (!launch_ket_batch(static_cast<int>(dimension), inputs, false, false, output, error)) {
    if (error.find("exceeds GPU") != std::string::npos) return {};
    throw std::runtime_error(error);
  }
  auto t1 = std::chrono::steady_clock::now();
  g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();
  ++g_stats.gate_gpu;
  handled = true;

  for (std::size_t b = 0; b < 2; ++b) {
    evolved[b].resize(dimension);
    std::copy_n(output.data() + b * num_times * static_cast<std::size_t>(dimension),
                dimension, evolved[b].data());
  }

  Matrix raw(2, 2);
  for (std::size_t col = 0; col < 2; ++col)
    for (std::size_t row = 0; row < 2; ++row) raw(row, col) = basis[row].dot(evolved[col]);
  if (phase_shift_rad != 0.0) {
    Complex phase = std::exp(Complex(0.0, phase_shift_rad));
    raw(0, 0) *= phase;
    raw(1, 1) *= phase;
  }
  Complex trace = target.adjoint().cwiseProduct(raw).sum();
  double process_fidelity = std::norm(trace) / 4.0;
  double survival = 0.0, leakage_total = 0.0;
  std::vector<double> leakage(2, 0.0);
  for (std::size_t b = 0; b < 2; ++b) {
    double projected = std::norm(basis[0].dot(evolved[b])) + std::norm(basis[1].dot(evolved[b]));
    survival += projected;
    leakage[b] = 1.0 - projected;
    leakage_total += leakage[b];
  }
  survival /= 2.0;
  double average_leakage = leakage_total / 2.0;
  Eigen::JacobiSVD<Matrix> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Matrix unitary = svd.matrixU() * svd.matrixV().adjoint();
  Complex det = unitary.determinant();
  unitary /= std::sqrt(det);
  Matrix delta = unitary.adjoint() * target;
  double unitarity_error = std::norm(Complex(delta.trace()) / 2.0);
  double average_gate_fidelity = (unitarity_error + process_fidelity) / 2.0;

  GateMetrics metrics;
  metrics.raw_unitary = raw;
  metrics.unitary = unitary;
  metrics.process_fidelity = process_fidelity;
  metrics.average_gate_fidelity = average_gate_fidelity;
  metrics.average_leakage = average_leakage;
  metrics.unitarity_error = unitarity_error;
  metrics.survival_probability = survival;
  metrics.leakage0 = leakage[0];
  metrics.leakage1 = leakage[1];
  return metrics;
}

Value densify_copy(const Value& stored) {
  if (std::holds_alternative<SpMatrix>(stored)) {
    return Matrix(std::get<SpMatrix>(stored));
  }
  return stored;
}

void execute_deferred(ProgramState& st) {
  const auto& operations = *st.operations;
  for (std::size_t slot : st.deferred_ops) {
    st.ensure_slot(slot);
    const auto& op = operations[slot];
    if (op["op"].as_string() == "store_result") {
      const std::size_t operand = index_from_json(op["operand"], "operand");
      st.values[slot] = densify_copy(st.values[operand]);
    } else {
      st.values[slot] = execute_static_operation(op, slot, st.values);
    }
    st.unready[slot] = false;
  }
  st.deferred_ops.clear();
}

struct PendingDiag {
  ProgramState* state = nullptr;
  std::size_t slot = 0;
  Matrix matrix;
};

void flush_diags(std::vector<PendingDiag>& diags, bool use_cuda) {
  const std::size_t limit = static_cast<std::size_t>(max_batch_cases());
  std::size_t pos = 0;
  while (pos < diags.size()) {
    const Eigen::Index d = diags[pos].matrix.rows();
    std::size_t end = pos + 1;
    while (end < diags.size() && end - pos < limit && diags[end].matrix.rows() == d) ++end;
    std::vector<Matrix> mats;
    mats.reserve(end - pos);
    for (std::size_t k = pos; k < end; ++k) mats.push_back(std::move(diags[k].matrix));
    std::vector<Spectrum> spectra;
    solve_hermitian_batch(mats, use_cuda, spectra);
    for (std::size_t k = pos; k < end; ++k) {
      const std::size_t idx = k - pos;
      diags[k].state->values[diags[k].slot] = std::move(spectra[idx]);
      diags[k].state->unready[diags[k].slot] = false;
    }
    pos = end;
  }
  diags.clear();
}

void flush_all(ProgramState& st, bool use_cuda, std::vector<PendingEvolve>& pending,
               std::vector<PendingDiag>& diags) {
  if (!diags.empty()) flush_diags(diags, use_cuda);
  if (!pending.empty()) flush_pending(pending, use_cuda);
  if (!st.deferred_ops.empty()) execute_deferred(st);
}

bool any_operand_unready(const ProgramState& st, const Json& operation) {
  const auto& fields = operation.as_object();
  auto is_unready_index = [&](const Json& j) {
    return j.is_number() && st.is_unready(index_from_json(j, "operand"));
  };
  if (fields.count("operand") > 0 && is_unready_index(operation["operand"])) return true;
  if (fields.count("matrix") > 0 && is_unready_index(operation["matrix"])) return true;
  for (const char* single_key : {"static_hamiltonian_operand", "initial_state_operand",
                                 "spectrum", "operator"}) {
    if (fields.count(single_key) > 0 && is_unready_index(operation[single_key])) return true;
  }
  for (const char* list_key : {"operands", "drive_operands", "collapse_operands",
                               "basis_operands"}) {
    if (fields.count(list_key) > 0 && operation[list_key].is_array()) {
      for (const auto& j : operation[list_key].as_array()) {
        if (is_unready_index(j)) return true;
      }
    }
  }
  return false;
}

void process_program_ops(ProgramState& st, bool use_cuda, std::vector<PendingEvolve>& pending,
                         std::vector<PendingDiag>& diags) {
  const auto& operations = *st.operations;
  st.values.reserve(operations.size());
  auto& values = st.values;
  auto& result_labels = st.labels;

  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto& operation = operations[i];
    if (!operation.is_object()) throw std::runtime_error("operation must be an object");
    if (index_from_json(operation["index"], "index") != i) {
      throw std::runtime_error("operation index must equal its array position");
    }
    const std::string_view type = operation["op"].as_string();

    if (use_cuda && type == "evolve") {
      if (any_operand_unready(st, operation)) flush_all(st, true, pending, diags);
      st.ensure_slot(i);
      ParsedEvolve parsed = parse_evolve(operation, values, i);
      if (!pending.empty() && parsed.key() != pending.back().parsed.key()) {
        flush_all(st, true, pending, diags);
      }
      pending.push_back(PendingEvolve{&st, i, std::move(parsed)});
      st.unready[i] = true;
      continue;
    }

    if (type == "store_result") {
      const std::string& label = operation["label"].as_string();
      if (!result_labels.insert(label).second) {
        throw std::runtime_error("duplicate store_result label: " + label);
      }
      std::size_t operand = index_from_json(operation["operand"], "operand");
      if (operand >= i) {
        throw std::runtime_error("store_result operand must refer to an earlier slot");
      }
      if (use_cuda && st.is_unready(operand)) {
        st.ensure_slot(i);
        st.unready[i] = true;
        st.deferred_ops.push_back(i);
      } else {
        st.ensure_slot(i);
        st.values[i] = densify_copy(values[operand]);
      }
      continue;
    }

    if (use_cuda && (type == "expectation" || type == "analyze_spectrum" ||
                     type == "coupling_metrics")) {
      bool needs_wait = false;
      if (type == "expectation") {
        const std::size_t state_slot = index_from_json(operation["state"], "state");
        const std::size_t op_slot = index_from_json(operation["operator"], "operator");
        if (state_slot >= i || op_slot >= i) {
          throw std::runtime_error("expectation operands must refer to earlier slots");
        }
        needs_wait = st.is_unready(state_slot) || st.is_unready(op_slot);
      } else if (type == "analyze_spectrum") {
        const std::size_t spec_slot = index_from_json(operation["spectrum"], "spectrum");
        if (spec_slot >= i) {
          throw std::runtime_error("analyze_spectrum operand must refer to an earlier slot");
        }
        needs_wait = st.is_unready(spec_slot);
      } else {
        const std::size_t spec_slot = index_from_json(operation["spectrum"], "spectrum");
        const std::size_t ham_slot = index_from_json(operation["hamiltonian"], "hamiltonian");
        if (spec_slot >= i || ham_slot >= i) {
          throw std::runtime_error("coupling_metrics operands must refer to earlier slots");
        }
        needs_wait = st.is_unready(spec_slot) || st.is_unready(ham_slot);
      }
      if (needs_wait) {
        st.ensure_slot(i);
        st.unready[i] = true;
        st.deferred_ops.push_back(i);
        continue;
      }
    }

    if (type == "literal_matrix" || type == "build_operator" || type == "identity") {
      st.ensure_slot(i);
      st.values[i] = execute_static_operation(operation, i, values);
      continue;
    }

    if (use_cuda && any_operand_unready(st, operation)) {
      flush_all(st, true, pending, diags);
    }

    if (use_cuda && type == "diagonalize") {
      Matrix m = matrix_from_json(operation["matrix"]);
      if (m.rows() <= jacobi_max_dim()) {
        (void)validate_hermitian(m);
        st.ensure_slot(i);
        st.unready[i] = true;
        diags.push_back(PendingDiag{&st, i, std::move(m)});
        continue;
      }
    }
    if (use_cuda && type == "diagonalize_operand") {
      const auto& operand = previous_operand(values, operation["matrix"], type);
      if (std::holds_alternative<Matrix>(operand)) {
        const auto& m = std::get<Matrix>(operand);
        if (m.rows() <= jacobi_max_dim()) {
          (void)validate_hermitian(m);
          st.ensure_slot(i);
          st.unready[i] = true;
          diags.push_back(PendingDiag{&st, i, m});
          continue;
        }
      }
    }

    // Any remaining op only waits if it actually reads an unready slot.
    st.ensure_slot(i);

    if (use_cuda && type == "diagonalize") {
      Matrix m = matrix_from_json(operation["matrix"]);
      if (m.rows() >= eig_min_dim() && m.rows() == m.cols()) {
        st.values[i] = diagonalize_gpu(m);
        continue;
      }
    }
    if (use_cuda && type == "diagonalize_operand") {
      const auto& operand = previous_operand(values, operation["matrix"], type);
      if (std::holds_alternative<Matrix>(operand)) {
        const auto& m = std::get<Matrix>(operand);
        if (m.rows() >= eig_min_dim() && m.rows() == m.cols()) {
          st.values[i] = diagonalize_gpu(m);
          continue;
        }
      }
    }
    if (use_cuda && type == "gate_fidelity") {
      bool handled = false;
      Value result = execute_gate_fidelity_gpu(operation, values, handled);
      if (handled) {
        st.values[i] = std::move(result);
        continue;
      }
    }
    st.values[i] = execute_static_operation(operation, i, values);
  }
}

void finalize_program(ProgramState& st, std::ostream& out) {
  const auto& operations = *st.operations;
  out << '{';
  bool first = true;
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const auto& operation = operations[index];
    if (operation["op"].as_string() != "store_result") continue;
    if (!first) out << ',';
    first = false;
    print_json_string(out, operation["label"].as_string());
    out << ':';
    print_value(out, st.values[index]);
  }
  out << '}';
}

void ensure_backend(bool use_cuda) {
  if (use_cuda) {
    std::string error;
    if (!select_device(active_devices().front(), error)) {
      throw std::runtime_error(error);
    }
  }
}

} // namespace

void set_max_batch_override(int max_batch) {
  g_max_batch_override = max_batch > 0 ? max_batch : 0;
}

std::vector<Value> execute_program(const Json& program, Backend backend) {
  g_stats = RunStats{};
  if (index_from_json(program["version"], "version") != 1) {
    throw std::runtime_error("unsupported IR version");
  }
  const bool use_cuda = (backend == Backend::Cuda);
  ensure_backend(use_cuda);
  ProgramState st;
  st.operations = &program["operations"].as_array();
  std::vector<PendingEvolve> pending;
  std::vector<PendingDiag> diags;
  process_program_ops(st, use_cuda, pending, diags);
  flush_all(st, use_cuda, pending, diags);
  return std::move(st.values);
}

void execute_to_json(const Json& input, Backend backend, std::ostream& out) {
  g_stats = RunStats{};
  if (index_from_json(input["version"], "version") != 1) {
    throw std::runtime_error("unsupported IR version");
  }
  const bool use_cuda = (backend == Backend::Cuda);
  const auto& fields = input.as_object();
  if (fields.count("programs") == 0) {
    ensure_backend(use_cuda);
    ProgramState st;
    st.operations = &input["operations"].as_array();
    std::vector<PendingEvolve> pending;
    std::vector<PendingDiag> diags;
    process_program_ops(st, use_cuda, pending, diags);
    flush_all(st, use_cuda, pending, diags);
    finalize_program(st, out);
    return;
  }

  const auto& programs = input["programs"].as_array();
  std::vector<ProgramState> states;
  states.reserve(programs.size());
  std::vector<PendingEvolve> pending;
  std::vector<PendingDiag> diags;
  for (const auto& sub : programs) {
    if (!sub.is_object()) throw std::runtime_error("envelope program must be an object");
    const auto& sub_fields = sub.as_object();
    if (sub_fields.count("version") > 0 && index_from_json(sub["version"], "version") != 1) {
      throw std::runtime_error("unsupported IR version in envelope program");
    }
    if (sub_fields.count("operations") == 0) {
      throw std::runtime_error("envelope program requires operations");
    }
    if (use_cuda && states.empty()) ensure_backend(true);
    states.push_back(ProgramState{&sub["operations"].as_array(), {}, {}, {}, {}});
    process_program_ops(states.back(), use_cuda, pending, diags);
  }
  flush_diags(diags, use_cuda);
  flush_pending(pending, use_cuda);
  for (auto& st : states) {
    if (!st.deferred_ops.empty()) execute_deferred(st);
  }

  out << "{\"version\":1,\"results\":[";
  for (std::size_t i = 0; i < states.size(); ++i) {
    if (i > 0) out << ',';
    finalize_program(states[i], out);
  }
  out << "]}";
}

std::string capabilities_json() {
  const DeviceInfo info = query_device_info();
  const long max_dim = std::numeric_limits<int>::max();
  std::ostringstream os;
  os << "{\n"
     << "  \"target_name\": \"";
  if (info.available) {
    for (const char* p = info.name.c_str(); *p != '\0'; ++p) {
      if (*p == '"' || *p == '\\') os << '\\';
      os << *p;
    }
    os << "\"";
  } else {
    os << "cuda-generic\"";
  }
  os << ",\n"
     << "  \"ir_version\": 1,\n"
     << "  \"supported_ops\": [\"diagonalize\", \"diagonalize_operand\", \"literal_matrix\", "
        "\"build_operator\", \"identity\", \"kronecker_product\", \"matmul\", \"scale\", "
        "\"add\", \"truncate\", \"eigenvectors\", \"eigenvalues\", \"adjoint\", \"band\", "
        "\"apply_matrix\", \"evolve\", \"analyze_spectrum\", \"coupling_metrics\", "
        "\"expectation\", \"gate_fidelity\", \"store_result\"],\n"
     << "  \"precision\": \"fp64\",\n"
     << "  \"device_count\": " << active_devices().size() << ",\n"
     << "  \"visible_device_count\": " << device_count() << ",\n"
     << "  \"max_ket_dim\": " << max_ket_dim() << ",\n"
     << "  \"max_lindblad_dim\": " << max_density_dimension() << ",\n"
     << "  \"max_drives\": " << max_dim << ",\n"
     << "  \"max_collapse_ops\": 3,\n"
     << "  \"eig_gpu_min_dim\": " << eig_min_dim() << ",\n"
     << "  \"max_batch_cases\": " << max_batch_cases() << ",\n"
     << "  \"device_memory_budget_bytes\": " << info.memory_budget_bytes << ",\n"
     << "  \"sm_count\": ";
  if (info.available) os << info.sm_count;
  else os << "null";
  os << "\n}\n";
  return os.str();
}

std::string last_run_summary() {
  std::ostringstream os;
  os << "gpu_ket_cases=" << g_stats.ket_cases_gpu
     << " cpu_ket_cases=" << g_stats.ket_cases_cpu
     << " gpu_density_cases=" << g_stats.density_cases_gpu
     << " cpu_density_cases=" << g_stats.density_cases_cpu
     << " lindblad_structured_cases=" << g_stats.lindblad_structured
     << " gpu_diagonalize=" << g_stats.eig_gpu
     << " gpu_jacobi_eig=" << g_stats.eig_jacobi_gpu
     << " gpu_gate_fidelity=" << g_stats.gate_gpu
     << " gpu_devices=" << active_devices().size()
     << " gpu_kernel_time_s=" << g_stats.gpu_seconds;
  return os.str();
}

} // namespace suqu::cuda
