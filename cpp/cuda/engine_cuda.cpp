#include "engine_cuda.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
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
  int eig_gpu = 0;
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

int max_ket_dim() {
  static const int value = static_cast<int>(std::max(1L, env_long("SUQU_CUDA_MAX_KET_DIM", 512)));
  return value;
}

Spectrum diagonalize_host(const Matrix& matrix) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.cols()) {
    throw std::runtime_error("diagonalize requires a nonempty square matrix");
  }
  double scale = matrix.cwiseAbs().maxCoeff();
  double asymmetry = (matrix - matrix.adjoint()).cwiseAbs().maxCoeff();
  if (asymmetry > tolerance(1e-14, 1e-13, scale)) {
    throw std::runtime_error("diagonalize requires a Hermitian matrix");
  }
  Matrix hermitian = (matrix + matrix.adjoint()) * 0.5;
  Eigen::SelfAdjointEigenSolver<Matrix> solver;
  solver.compute(hermitian, Eigen::ComputeEigenvectors);
  if (solver.info() != Eigen::Success) throw std::runtime_error("eigensolver failed");
  if (!solver.eigenvalues().allFinite() || !solver.eigenvectors().allFinite()) {
    throw std::runtime_error("eigensolver produced non-finite results");
  }
  return Spectrum{solver.eigenvalues(), solver.eigenvectors()};
}

Value diagonalize_gpu(const Matrix& matrix) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.cols()) {
    throw std::runtime_error("diagonalize requires a nonempty square matrix");
  }
  double scale = matrix.cwiseAbs().maxCoeff();
  double asymmetry = (matrix - matrix.adjoint()).cwiseAbs().maxCoeff();
  if (asymmetry > tolerance(1e-14, 1e-13, scale)) {
    throw std::runtime_error("diagonalize requires a Hermitian matrix");
  }
  Matrix hermitian = (matrix + matrix.adjoint()) * 0.5;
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

struct ParsedEvolve {
  std::size_t slot = 0;
  const Json* source = nullptr;
  Matrix static_hamiltonian;
  std::vector<Matrix> drive_operators;
  std::vector<std::vector<Complex>> drive_samples;
  std::vector<double> time_points;
  Vector initial_state;
  std::vector<Matrix> collapse_operators;
  std::vector<Matrix> collapse_ldl;

  bool lindblad() const { return !collapse_operators.empty(); }
  std::tuple<int, int, int, bool> key() const {
    return {static_cast<int>(static_hamiltonian.rows()),
            static_cast<int>(drive_operators.size()),
            static_cast<int>(collapse_operators.size()), lindblad()};
  }
};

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
  if (operation["initial_state"].is_array()) {
    const auto& init = operation["initial_state"].as_array();
    if (static_cast<Eigen::Index>(init.size()) != dimension) {
      throw std::runtime_error("evolve initial_state dimension must match static_hamiltonian");
    }
    out.initial_state.resize(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) out.initial_state(i) = scalar_from_json(init[i]);
  } else {
    Spectrum spectrum = diagonalize_host(out.static_hamiltonian);
    out.initial_state = spectrum.eigenvectors.col(0);
  }
  return out;
}

void flush_ket_group(const std::vector<std::pair<std::size_t, ParsedEvolve>>& group,
                     bool use_cuda, std::vector<Value>& values) {
  const int d = static_cast<int>(group.front().second.static_hamiltonian.rows());
  std::vector<KetCaseInput> inputs;
  inputs.reserve(group.size());
  for (const auto& [slot, item] : group) {
    (void)slot;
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
  for (const auto& in : inputs) max_T = std::max(max_T, in.num_times);
  std::vector<Complex> output;
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = use_cuda && launch_ket_batch(d, inputs, true, true, output, error);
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
      for (int t = 0; t < T; ++t) evo.time_points(t) = group[b].second.time_points[t];
      evo.states.resize(d, T);
      const Complex* src = output.data() + b * static_cast<std::size_t>(max_T) * d;
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < d; ++i) evo.states(i, t) = src[t * d + i];
      values[group[b].first] = std::move(evo);
    }
    return;
  }

  g_stats.ket_cases_cpu += static_cast<int>(group.size());
  for (const auto& [slot, item] : group) {
    values[slot] = execute_static_operation(*item.source, slot, values);
  }
}

void flush_density_group(const std::vector<std::pair<std::size_t, ParsedEvolve>>& group,
                         bool use_cuda, std::vector<Value>& values) {
  const int d = static_cast<int>(group.front().second.static_hamiltonian.rows());
  std::vector<DensityCaseInput> inputs;
  inputs.reserve(group.size());
  int max_T = 1;
  for (const auto& [slot, item] : group) {
    (void)slot;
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
    max_T = std::max(max_T, in.num_times);
    inputs.push_back(in);
  }

  std::vector<Complex> output;
  std::string error;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = use_cuda && d <= max_density_dimension() &&
            launch_density_batch(d, inputs, output, error);
  auto t1 = std::chrono::steady_clock::now();
  if (use_cuda && !ok && error.find("exceeds GPU") == std::string::npos) {
    throw std::runtime_error(error);
  }
  if (ok) {
    g_stats.gpu_seconds += std::chrono::duration<double>(t1 - t0).count();
    g_stats.density_cases_gpu += static_cast<int>(group.size());
    const std::size_t n2 = static_cast<std::size_t>(d) * d;
    for (std::size_t b = 0; b < group.size(); ++b) {
      const int T = inputs[b].num_times;
      DensityEvolution evo;
      evo.time_points.resize(T);
      for (int t = 0; t < T; ++t) evo.time_points(t) = group[b].second.time_points[t];
      evo.densities.resize(T);
      const Complex* src = output.data() + b * static_cast<std::size_t>(max_T) * n2;
      for (int t = 0; t < T; ++t) {
        evo.densities[t].resize(d, d);
        std::copy_n(src + t * n2, n2, evo.densities[t].data());
      }
      values[group[b].first] = std::move(evo);
    }
    return;
  }

  g_stats.density_cases_cpu += static_cast<int>(group.size());
  for (const auto& [slot, item] : group) {
    values[slot] = execute_static_operation(*item.source, slot, values);
  }
}

void flush_pending(std::vector<std::pair<std::size_t, ParsedEvolve>>& pending,
                   bool use_cuda, std::vector<Value>& values) {
  std::size_t pos = 0;
  while (pos < pending.size()) {
    auto key = pending[pos].second.key();
    std::size_t end = pos + 1;
    while (end < pending.size() && pending[end].second.key() == key) ++end;
    std::vector<std::pair<std::size_t, ParsedEvolve>> group(
        std::make_move_iterator(pending.begin() + pos),
        std::make_move_iterator(pending.begin() + end));
    const int d = std::get<0>(key);
    const bool lindblad = std::get<3>(key);
    const bool eligible = use_cuda && d >= evolve_min_dim() && d <= max_ket_dim();
    if (lindblad) {
      flush_density_group(group, eligible, values);
    } else {
      flush_ket_group(group, eligible, values);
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

  const auto& basis_json = operation["basis"].as_array();
  if (basis_json.size() != 2) throw std::runtime_error("gate_fidelity requires two basis kets");
  std::vector<Vector> basis;
  for (const auto& ket_json : basis_json) {
    const auto& entries = ket_json.as_array();
    if (static_cast<Eigen::Index>(entries.size()) != dimension) {
      throw std::runtime_error("gate_fidelity basis ket dimension mismatch");
    }
    Vector ket(dimension);
    for (Eigen::Index i = 0; i < dimension; ++i) ket(i) = scalar_from_json(entries[i]);
    basis.push_back(ket);
  }
  Matrix target = matrix_from_json(operation["target_unitary"]);
  double f01 = finite_number(operation["f01_ghz"]);
  std::string frame = operation["frame"].as_string();
  double duration = time_points[num_times - 1] - time_points[0];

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
  if (frame == "rotating") {
    const double two_pi = 6.283185307179586476925286766559;
    Complex phase = std::exp(Complex(0.0, two_pi * f01 * duration));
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

} // namespace

std::vector<Value> execute_program(const Json& program, Backend backend) {
  g_stats = RunStats{};
  if (index_from_json(program["version"], "version") != 1) {
    throw std::runtime_error("unsupported IR version");
  }
  const bool use_cuda = (backend == Backend::Cuda);
  if (use_cuda) {
    std::string error;
    if (!select_device(static_cast<int>(env_long("SUQU_CUDA_DEVICE", 0)), error)) {
      throw std::runtime_error(error);
    }
  }

  const auto& operations = program["operations"].as_array();
  std::vector<Value> values;
  values.reserve(operations.size());
  std::unordered_set<std::string> result_labels;

  for (std::size_t i = 0; i < operations.size(); ++i) {
    const auto& operation = operations[i];
    if (!operation.is_object()) throw std::runtime_error("operation must be an object");
    if (index_from_json(operation["index"], "index") != i) {
      throw std::runtime_error("operation index must equal its array position");
    }
    const std::string_view type = operation["op"].as_string();

    if (use_cuda && type == "evolve") {
      // A contiguous run of evolve/literal_matrix/store_result ops is independent:
      // none of these ops can consume an Evolution or DensityEvolution operand.
      std::size_t run_end = i;
      while (run_end < operations.size()) {
        if (!operations[run_end].is_object()) break;
        const std::string_view t = operations[run_end]["op"].as_string();
        if (t != "evolve" && t != "literal_matrix" && t != "store_result") break;
        ++run_end;
      }
      values.resize(run_end);
      std::vector<std::pair<std::size_t, ParsedEvolve>> pending;
      std::vector<std::size_t> deferred_stores;

      for (std::size_t j = i; j < run_end; ++j) {
        const auto& op_j = operations[j];
        if (!op_j.is_object()) throw std::runtime_error("operation must be an object");
        if (index_from_json(op_j["index"], "index") != j) {
          throw std::runtime_error("operation index must equal its array position");
        }
        const std::string_view tj = op_j["op"].as_string();
        if (tj == "evolve") {
          ParsedEvolve parsed = parse_evolve(op_j, values, j);
          if (!pending.empty() && parsed.key() != pending.front().second.key()) {
            flush_pending(pending, true, values);
          }
          pending.emplace_back(j, std::move(parsed));
        } else if (tj == "literal_matrix") {
          values[j] = matrix_from_json(op_j["matrix"]);
        } else if (tj == "store_result") {
          const std::string& label = op_j["label"].as_string();
          if (!result_labels.insert(label).second) {
            throw std::runtime_error("duplicate store_result label: " + label);
          }
          std::size_t operand = index_from_json(op_j["operand"], "operand");
          if (operand >= j) {
            throw std::runtime_error("store_result operand must refer to an earlier slot");
          }
          deferred_stores.push_back(j);
        } else {
          throw std::runtime_error("unsupported operation in evolve batch: " + std::string(tj));
        }
      }
      flush_pending(pending, true, values);
      for (std::size_t slot : deferred_stores) {
        const std::size_t operand = index_from_json(operations[slot]["operand"], "operand");
        values[slot] = densify_copy(values[operand]);
      }
      i = run_end - 1;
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
      values.push_back(densify_copy(values[operand]));
      continue;
    }

    if (use_cuda && type == "diagonalize") {
      Matrix m = matrix_from_json(operation["matrix"]);
      if (m.rows() >= eig_min_dim() && m.rows() == m.cols()) {
        values.push_back(diagonalize_gpu(m));
        continue;
      }
    }
    if (use_cuda && type == "diagonalize_operand") {
      const auto& operand = previous_operand(values, operation["matrix"], type);
      if (std::holds_alternative<Matrix>(operand)) {
        const auto& m = std::get<Matrix>(operand);
        if (m.rows() >= eig_min_dim() && m.rows() == m.cols()) {
          values.push_back(diagonalize_gpu(m));
          continue;
        }
      }
    }
    if (use_cuda && type == "gate_fidelity") {
      bool handled = false;
      Value result = execute_gate_fidelity_gpu(operation, values, handled);
      if (handled) {
        values.push_back(std::move(result));
        continue;
      }
    }
    values.push_back(execute_static_operation(operation, i, values));
  }
  return values;
}

std::string last_run_summary() {
  std::ostringstream os;
  os << "gpu_ket_cases=" << g_stats.ket_cases_gpu
     << " cpu_ket_cases=" << g_stats.ket_cases_cpu
     << " gpu_density_cases=" << g_stats.density_cases_gpu
     << " cpu_density_cases=" << g_stats.density_cases_cpu
     << " gpu_diagonalize=" << g_stats.eig_gpu
     << " gpu_gate_fidelity=" << g_stats.gate_gpu
     << " gpu_kernel_time_s=" << g_stats.gpu_seconds;
  return os.str();
}

} // namespace suqu::cuda
