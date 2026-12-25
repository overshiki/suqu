// IR v1 evaluator: literal, stateless execution of compiler-emitted programs.
// See cpp/include/engine.hpp for the value/result model and docs/ir-schema.md
// for operation semantics.
#include "engine.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>

// IR v1 evaluator.  The operation array is a straight-line dataflow: each
// entry produces one Value, operands reference earlier indices only, and no
// execution state is shared between operations except those values.  Helpers
// below validate JSON shapes once and then work in Eigen types.
namespace suqu {
namespace {

// Parallel execution configuration (docs/parallel-execution-design.md).
// SUQU_CPU_THREADS selects the total executor count for case-group flushes;
// 1 (the default) reproduces the historical strictly sequential engine.
std::size_t cpu_executor_count() {
  static const std::size_t count = [] {
    const std::size_t fallback = 1;
    const std::size_t maximum =
        std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const char* raw = std::getenv("SUQU_CPU_THREADS");
    if (raw == nullptr) return fallback;
    char* end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || value == 0) return fallback;
    return std::clamp<std::size_t>(static_cast<std::size_t>(value), 1, maximum);
  }();
  return count;
}

// The calling thread also executes work, so N executors need N-1 pool workers.
ThreadPool& cpu_pool() {
  static ThreadPool pool(cpu_executor_count() - 1);
  return pool;
}

// True when any operand field of the operation refers to a slot whose case is
// still pending. Only operand-bearing fields are scanned: physics parameters
// (initial_state entries, time points, matrix elements) may hold small
// integers that collide with slot numbers and would cause spurious flushes.
bool json_references_pending(const Json& value, const std::vector<char>& pending,
                             std::size_t limit) {
  if (value.is_number()) {
    const double raw = value.as_number();
    if (raw >= 0.0 && raw == std::floor(raw) && raw < static_cast<double>(limit)) {
      return pending[static_cast<std::size_t>(raw)] != 0;
    }
    return false;
  }
  if (value.is_array()) {
    for (const Json& item : value.as_array()) {
      if (json_references_pending(item, pending, limit)) return true;
    }
    return false;
  }
  return false;
}

// Operand-bearing fields per operation type (docs/ir-schema.md). Ops without
// operands (literal_matrix, build_operator, identity, diagonalize) never
// reference a pending slot.
bool operation_references_pending(const Json& operation, const std::vector<char>& pending,
                                  std::size_t limit) {
  const std::string_view type = operation["op"].as_string();
  auto field = [&](const char* name) {
    const auto& object = operation.as_object();
    const auto it = object.find(name);
    return it != object.end() && json_references_pending(it->second, pending, limit);
  };
  if (type == "evolve") {
    return field("static_hamiltonian_operand") || field("drive_operands") ||
           field("collapse_operands") || field("initial_state_operand");
  }
  if (type == "gate_fidelity") {
    return field("static_hamiltonian_operand") || field("drive_operand") ||
           field("basis_operands");
  }
  if (type == "store_result") return field("operand");
  if (type == "expectation") return field("state") || field("operator");
  if (type == "analyze_spectrum") return field("spectrum");
  if (type == "coupling_metrics") return field("spectrum") || field("hamiltonian");
  if (type == "diagonalize_operand") return field("matrix");
  if (type == "eigenvectors" || type == "eigenvalues") return field("spectrum");
  if (type == "adjoint" || type == "band" || type == "truncate" || type == "scale") {
    return field("operand");
  }
  if (type == "apply_matrix") return field("operator");
  if (type == "matmul" || type == "add" || type == "kronecker_product") {
    return field("operands");
  }
  return false;
}

// Strict JSON number decode: rejects non-finite values and non-numbers.
double finite_number(const Json& json) {
  double value = json.as_number();
  if (!std::isfinite(value)) throw std::runtime_error("IR scalars must be finite");
  return value;
}

// Convert a host size to Eigen::Index and reject overflow of the IR int range.
Eigen::Index checked_size(std::size_t size, std::string_view description) {
  if (size > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error(std::string(description) + " exceeds engine dimension limits");
  }
  return static_cast<Eigen::Index>(size);
}

// Parse a non-negative integer slot/level index from JSON.
std::size_t index_from_json(const Json& json, std::string_view field) {
  double value = finite_number(json);
  if (value < 0 || value != std::floor(value) ||
      value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(std::string(field) + " must be a nonnegative integer");
  }
  return static_cast<std::size_t>(value);
}

// Parse a tensor-dimension field: a single number or array of per-mode
// dimensions, then compute the checked total Hilbert-space size.
Eigen::Index tensor_dimension(const Json& json, std::string_view field,
                              std::vector<Eigen::Index>* levels = nullptr) {
  const auto& dimensions = json.as_array();
  if (dimensions.empty()) throw std::runtime_error(std::string(field) + " must not be empty");
  Eigen::Index total = 1;
  std::vector<Eigen::Index> parsed_levels;
  parsed_levels.reserve(dimensions.size());
  for (const auto& dimension : dimensions) {
    std::size_t value = index_from_json(dimension, field);
    if (value == 0 || value > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) ||
        total > std::numeric_limits<Eigen::Index>::max() / static_cast<Eigen::Index>(value)) {
      throw std::runtime_error(std::string(field) + " entries must be positive and their product must fit the engine");
    }
    total *= static_cast<Eigen::Index>(value);
    parsed_levels.push_back(static_cast<Eigen::Index>(value));
  }
  if (levels != nullptr) *levels = std::move(parsed_levels);
  return total;
}

// Fetch a dense matrix operand; sparse operands are rejected here because
// this helper is used only by dense-only operations (e.g. evolve inputs).
const Matrix& matrix_operand(const Value& value, std::string_view operation) {
  if (!std::holds_alternative<Matrix>(value)) {
    throw std::runtime_error(std::string(operation) + " requires matrix operands");
  }
  return std::get<Matrix>(value);
}

// is_matrix_like / as_dense / as_sparse are declared in engine.hpp (defined in
// namespace suqu below, out of this anonymous namespace).

// Resolve an operand index against already-executed values; forward or
// out-of-range references are invalid programs. `logical_size` is the current
// operation's index: value slots are pre-sized for parallel case flushes, so
// the vector's physical size is not the dataflow bound.
const Value& previous_operand(const std::vector<Value>& values, std::size_t logical_size,
                              const Json& json, std::string_view operation) {
  std::size_t operand = index_from_json(json, "operand");
  if (operand >= logical_size) {
    throw std::runtime_error(std::string(operation) + " operand must refer to an earlier slot");
  }
  return values[operand];
}

// Decode an operation's operand list and enforce the dataflow invariant that
// every operand points to an earlier slot (< current_index).
std::vector<std::size_t> operand_indices(const Json& json, std::size_t current_index) {
  const auto& operands = json["operands"].as_array();
  if (operands.empty()) throw std::runtime_error("operation requires at least one operand");
  std::vector<std::size_t> indices;
  indices.reserve(operands.size());
  for (const auto& operand : operands) {
    std::size_t index = index_from_json(operand, "operand");
    if (index >= current_index) throw std::runtime_error("operand must refer to an earlier slot");
    indices.push_back(index);
  }
  return indices;
}

// Sparse local operators: phase/charge/annihilation/creation/number/identity are
// all banded (O(d) nonzeros), so building them sparsely avoids O(d^2) dense work.
SpMatrix sparse_local_operator(std::string_view kind, Eigen::Index dimension) {
  std::vector<Eigen::Triplet<Complex>> triplets;
  auto push = [&](Eigen::Index r, Eigen::Index c, Complex v) {
    if (v != Complex(0.0, 0.0)) triplets.emplace_back(r, c, v);
  };
  if (kind == "identity") {
    for (Eigen::Index i = 0; i < dimension; ++i) push(i, i, 1.0);
  } else if (kind == "number") {
    for (Eigen::Index i = 0; i < dimension; ++i) push(i, i, static_cast<double>(i));
  } else {
    // annihilation / creation / phase / charge share the sqrt ladder
    for (Eigen::Index i = 1; i < dimension; ++i) {
      double s = std::sqrt(static_cast<double>(i));
      if (kind == "annihilation") push(i - 1, i, s);
      else if (kind == "creation") push(i, i - 1, s);
      else if (kind == "phase") { push(i - 1, i, s); push(i, i - 1, s); }
      else if (kind == "charge") { push(i - 1, i, Complex(0.0, -0.5) * s); push(i, i - 1, Complex(0.0, 0.5) * s); }
      else throw std::runtime_error("unknown operator kind: " + std::string(kind));
    }
  }
  SpMatrix result(dimension, dimension);
  result.setFromTriplets(triplets.begin(), triplets.end());
  return result;
}

// Embedded local operator as a sparse Kronecker product across all modes.
SpMatrix sparse_identity(Eigen::Index dimension) {
  SpMatrix result(dimension, dimension);
  result.setIdentity();
  return result;
}

SpMatrix sparse_embedded_operator(std::string_view kind, const std::vector<Eigen::Index>& levels,
                                  std::size_t mode_index) {
  if (mode_index >= levels.size()) {
    throw std::runtime_error("build_operator qubit_index is outside nlevel");
  }
  SpMatrix result(1, 1);
  result.insert(0, 0) = 1.0;
  result.makeCompressed();
  for (std::size_t index = 0; index < levels.size(); ++index) {
    SpMatrix factor = index == mode_index ? sparse_local_operator(kind, levels[index])
                                          : sparse_identity(levels[index]);
    // Evaluate into a temporary: sparse kroneckerProduct is not alias-safe when
    // the output aliases an input (result appears on both sides).
    SpMatrix next = Eigen::kroneckerProduct(result, factor);
    result = std::move(next);
  }
  return result;
}

// Dense local operator in one mode (same definitions as sparse counterpart).
Matrix local_operator(std::string_view kind, Eigen::Index dimension) {
  return Matrix(sparse_local_operator(kind, dimension));
}

// Dense Kronecker embedding of a local mode operator; identity on all other
// modes (subsystem order matches the IR: mode 0 is leftmost/slowest).
Matrix embedded_operator(std::string_view kind, const std::vector<Eigen::Index>& levels,
                         std::size_t mode_index) {
  if (mode_index >= levels.size()) {
    throw std::runtime_error("build_operator qubit_index is outside nlevel");
  }
  // Place the local operator at its true tensor position: identities before
  // the mode, the operator, then identities after (subsystem 0 is leftmost).
  Matrix result = Matrix::Identity(1, 1);
  for (std::size_t index = 0; index < levels.size(); ++index) {
    Matrix factor = index == mode_index ? local_operator(kind, levels[index])
                                        : Matrix::Identity(levels[index], levels[index]);
    result = Eigen::kroneckerProduct(result, factor).eval();
  }
  return result;
}

// Map the kept multi-index entries (leading rectangle new_levels <=
// old_levels) from old row-major order to their indices in the flattened
// old basis; used for both sparse and dense truncation.
std::vector<Eigen::Index> truncation_indices(const std::vector<Eigen::Index>& old_levels,
                                             const std::vector<Eigen::Index>& new_levels,
                                             Eigen::Index new_dimension) {
  std::vector<Eigen::Index> retained;
  retained.reserve(static_cast<std::size_t>(new_dimension));
  for (Eigen::Index linear = 0; linear < new_dimension; ++linear) {
    Eigen::Index encoded = linear;
    Eigen::Index old_linear = 0;
    // Decode the new index with the last subsystem fastest, then re-encode the
    // same local occupations using the old strides.
    for (std::size_t mode = 0; mode < old_levels.size(); ++mode) {
      Eigen::Index stride = 1;
      for (std::size_t later = mode + 1; later < old_levels.size(); ++later) {
        stride *= new_levels[later];
      }
      Eigen::Index occupation = encoded / stride;
      encoded %= stride;
      Eigen::Index old_stride = 1;
      for (std::size_t later = mode + 1; later < old_levels.size(); ++later) {
        old_stride *= old_levels[later];
      }
      old_linear += occupation * old_stride;
    }
    retained.push_back(old_linear);
  }
  return retained;
}

// Checked product of per-mode dimensions; rejects empty, non-positive or
// overflowed Hilbert-space sizes before allocation.
Eigen::Index checked_level_product(const std::vector<Eigen::Index>& levels) {
  if (levels.empty()) throw std::runtime_error("nlevel must not be empty");
  Eigen::Index total = 1;
  for (Eigen::Index level : levels) {
    if (level <= 0 || total > std::numeric_limits<Eigen::Index>::max() / level) {
      throw std::runtime_error("nlevel entries must be positive and their product must fit the engine");
    }
    total *= level;
  }
  return total;
}

// Truncate matrix-like values (dense/sparse) to a leading rectangular block;
// vectors are accepted as single-column matrices and returned as vectors.
Value truncate_value(const Value& value, const std::vector<Eigen::Index>& old_levels,
                     const std::vector<Eigen::Index>& new_levels) {
  Eigen::Index old_dimension = checked_level_product(old_levels);
  Eigen::Index new_dimension = checked_level_product(new_levels);
  if (old_levels.size() != new_levels.size()) {
    throw std::runtime_error("truncate old_nlevel and new_nlevel must have equal lengths");
  }
  for (std::size_t index = 0; index < old_levels.size(); ++index) {
    if (new_levels[index] > old_levels[index]) {
      throw std::runtime_error("truncate cannot increase a mode dimension");
    }
  }
  auto indices = truncation_indices(old_levels, new_levels, new_dimension);
  // Accept dense or sparse input; always return dense (the truncated subspace is
  // small, and downstream eigensolver/coupling operations expect dense).
  if (is_matrix_like(value)) {
    Matrix dense = as_dense(value, "truncate");
    if (dense.rows() != old_dimension || dense.cols() != old_dimension) {
      throw std::runtime_error("truncate matrix shape must equal old_nlevel squared");
    }
    Matrix result(new_dimension, new_dimension);
    for (Eigen::Index row = 0; row < new_dimension; ++row) {
      for (Eigen::Index column = 0; column < new_dimension; ++column) {
        result(row, column) = dense(indices[row], indices[column]);
      }
    }
    return result;
  }
  if (std::holds_alternative<Vector>(value)) {
    const auto& vector = std::get<Vector>(value);
    if (vector.size() != old_dimension) {
      throw std::runtime_error("truncate vector length must equal old_nlevel product");
    }
    Vector result(new_dimension);
    for (Eigen::Index index = 0; index < new_dimension; ++index) result(index) = vector(indices[index]);
    return result;
  }
  throw std::runtime_error("truncate requires a matrix or vector operand");
}

} // namespace

bool is_matrix_like(const Value& value) {
  return std::holds_alternative<Matrix>(value) || std::holds_alternative<SpMatrix>(value);
}

// Explicit dense/sparse conversion helpers used at operation boundaries;
// mismatches fail with an error naming the operation.
Matrix as_dense(const Value& value, std::string_view operation) {
  if (std::holds_alternative<Matrix>(value)) return std::get<Matrix>(value);
  if (std::holds_alternative<SpMatrix>(value)) return Matrix(std::get<SpMatrix>(value));
  throw std::runtime_error(std::string(operation) + " requires a matrix operand");
}

SpMatrix as_sparse(const Value& value, std::string_view operation) {
  if (std::holds_alternative<SpMatrix>(value)) return std::get<SpMatrix>(value);
  if (std::holds_alternative<Matrix>(value)) {
    const auto& dense = std::get<Matrix>(value);
    SpMatrix result(dense.rows(), dense.cols());
    std::vector<Eigen::Triplet<Complex>> triplets;
    for (Eigen::Index c = 0; c < dense.cols(); ++c) {
      for (Eigen::Index r = 0; r < dense.rows(); ++r) {
        if (dense(r, c) != Complex(0.0, 0.0)) triplets.emplace_back(r, c, dense(r, c));
      }
    }
    result.setFromTriplets(triplets.begin(), triplets.end());
    return result;
  }
  throw std::runtime_error(std::string(operation) + " requires a matrix operand");
}

Matrix build_operator(const std::string& kind, const std::vector<Eigen::Index>& nlevel,
                      std::size_t mode_index) {
  (void)checked_level_product(nlevel);
  return Matrix(sparse_embedded_operator(kind, nlevel, mode_index));
}

SpMatrix sparse_build_operator(const std::string& kind, const std::vector<Eigen::Index>& nlevel,
                               std::size_t mode_index) {
  (void)checked_level_product(nlevel);
  // Sparse: operator terms are banded, so avoid O(d^2) dense allocation.
  return sparse_embedded_operator(kind, nlevel, mode_index);
}

// Sparse matrix chain product; dimension mismatches are reported.
SpMatrix sparse_matmul(const std::vector<SpMatrix>& operands) {
  if (operands.empty()) throw std::runtime_error("matmul requires at least one operand");
  SpMatrix result = operands.front();
  for (std::size_t position = 1; position < operands.size(); ++position) {
    if (result.cols() != operands[position].rows()) {
      throw std::runtime_error("matmul adjacent matrix dimensions do not agree");
    }
    // Evaluate into a temporary to avoid sparse aliasing on reassignment.
    SpMatrix next = result * operands[position];
    result = std::move(next);
  }
  return result;
}

Matrix matmul(const std::vector<Matrix>& operands) {
  if (operands.empty()) throw std::runtime_error("matmul requires at least one operand");
  Matrix result = operands.front();
  for (std::size_t position = 1; position < operands.size(); ++position) {
    if (result.cols() != operands[position].rows()) {
      throw std::runtime_error("matmul adjacent matrix dimensions do not agree");
    }
    result = (result * operands[position]).eval();
  }
  return result;
}

// Left-to-right Kronecker product (mode 0 is the leftmost/slowest factor).
Matrix kronecker_product(const std::vector<Matrix>& operands) {
  if (operands.empty()) throw std::runtime_error("kronecker_product requires at least one operand");
  Matrix result = operands.front();
  for (std::size_t position = 1; position < operands.size(); ++position) {
    const auto& right = operands[position];
    if (right.rows() == 0 || right.cols() == 0 ||
        result.rows() > std::numeric_limits<Eigen::Index>::max() / right.rows() ||
        result.cols() > std::numeric_limits<Eigen::Index>::max() / right.cols()) {
      throw std::runtime_error("kronecker_product dimension overflow");
    }
    result = Eigen::kroneckerProduct(result, right).eval();
  }
  return result;
}

Value scale(const Value& operand, const Complex& factor) {
  if (std::holds_alternative<Matrix>(operand)) return Matrix(std::get<Matrix>(operand) * factor);
  if (std::holds_alternative<SpMatrix>(operand)) {
    SpMatrix next = std::get<SpMatrix>(operand) * factor;
    return SpMatrix(std::move(next));
  }
  if (std::holds_alternative<Vector>(operand)) return Vector(std::get<Vector>(operand) * factor);
  throw std::runtime_error("scale requires a matrix or vector operand");
}

// Sum of matrix-like operands, preserving sparse representation when all
// operands are sparse; shape must match exactly.
Value add(const std::vector<Value>& operands) {
  if (operands.empty()) throw std::runtime_error("add requires at least one operand");
  const auto& first = operands.front();
  // Preserve sparsity when all operands are sparse matrices.
  if (std::holds_alternative<SpMatrix>(first) &&
      std::all_of(operands.begin(), operands.end(),
                  [](const Value& v) { return std::holds_alternative<SpMatrix>(v); })) {
    SpMatrix result = std::get<SpMatrix>(first);
    for (std::size_t position = 1; position < operands.size(); ++position) {
      const auto& right = std::get<SpMatrix>(operands[position]);
      if (result.rows() != right.rows() || result.cols() != right.cols()) {
        throw std::runtime_error("add matrix shapes must agree");
      }
      SpMatrix next = result + right;
      result = std::move(next);
    }
    return result;
  }
  if (std::holds_alternative<Matrix>(first) || std::holds_alternative<SpMatrix>(first)) {
    Matrix result = as_dense(first, "add");
    for (std::size_t position = 1; position < operands.size(); ++position) {
      Matrix right = as_dense(operands[position], "add");
      if (result.rows() != right.rows() || result.cols() != right.cols()) {
        throw std::runtime_error("add matrix shapes must agree");
      }
      result += right;
    }
    return result;
  }
  if (std::holds_alternative<Vector>(first)) {
    Vector result = std::get<Vector>(first);
    for (std::size_t position = 1; position < operands.size(); ++position) {
      if (!std::holds_alternative<Vector>(operands[position])) {
        throw std::runtime_error("add operands must have the same category");
      }
      const auto& right = std::get<Vector>(operands[position]);
      if (result.size() != right.size()) throw std::runtime_error("add vector lengths must agree");
      result += right;
    }
    return result;
  }
  throw std::runtime_error("add requires matrix or vector operands");
}

Value truncate(const Value& operand, const std::vector<Eigen::Index>& old_nlevel,
               const std::vector<Eigen::Index>& new_nlevel) {
  return truncate_value(operand, old_nlevel, new_nlevel);
}

// Canonical scalar decode: plain real number or {"re","im"} object.
Complex scalar_from_json(const Json& json) {
  if (json.is_number()) return Complex(finite_number(json), 0.0);
  if (!json.is_object()) throw std::runtime_error("complex scalar must be a number or re/im object");
  return Complex(finite_number(json["re"]), finite_number(json["im"]));
}

// Decode a rectangular matrix from a nested JSON array (empty array = 0x0).
Matrix matrix_from_json(const Json& json) {
  const auto& rows = json.as_array();
  if (rows.empty()) return Matrix(0, 0);
  const auto& first_row = rows.front().as_array();
  const std::size_t column_count = first_row.size();
  Matrix matrix(checked_size(rows.size(), "matrix rows"), checked_size(column_count, "matrix columns"));
  for (std::size_t row = 0; row < rows.size(); ++row) {
    const auto& columns = rows[row].as_array();
    if (columns.size() != column_count) throw std::runtime_error("ragged matrix");
    for (std::size_t column = 0; column < column_count; ++column) {
      matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
          scalar_from_json(columns[column]);
    }
  }
  return matrix;
}

// Validate conjugate symmetry, then diagonalize a Hermitian matrix with
// Eigen's SelfAdjointEigenSolver (eigenvalues ascending, eigenvectors as
// columns).
Value diagonalize_matrix(const Matrix& matrix) {
  if (matrix.rows() == 0 || matrix.rows() != matrix.cols()) {
    throw std::runtime_error("diagonalize requires a nonempty square matrix");
  }
  // SelfAdjointEigenSolver reads only one triangle. Validate the other one
  // instead of silently accepting an arbitrary non-Hermitian matrix.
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

// Diagonalize a literal or referenced Hermitian matrix; returns Spectrum.
Value execute_diagonalize(const Json& operation) {
  return diagonalize_matrix(matrix_from_json(operation["matrix"]));
}

// Linear interpolation of a complex drive sample series at time t. Samples are
// indexed by time_points; values outside the range are clamped to the endpoints.
// Linear interpolation of a complex drive sample series at time t.  Sample
// times come from the IR's time_points; values outside the range clamp to the
// endpoint samples (zero outside a spike envelope is the compiler's job).
static Complex interpolate_drive(const std::vector<Complex>& samples,
                                 const Eigen::VectorXd& time_points, double t) {
  std::ptrdiff_t n = static_cast<std::ptrdiff_t>(samples.size());
  if (n == 1) return samples[0];
  if (t <= time_points(0)) return samples[0];
  if (t >= time_points(n - 1)) return samples[n - 1];
  // Binary search for the bracketing interval.
  std::ptrdiff_t lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    std::ptrdiff_t mid = (lo + hi) / 2;
    if (time_points(mid) <= t) lo = mid; else hi = mid;
  }
  double t0 = time_points(lo), t1 = time_points(hi);
  double frac = (t1 - t0) > 0.0 ? (t - t0) / (t1 - t0) : 0.0;
  return samples[lo] * (1.0 - frac) + samples[hi] * frac;
}

// Build H(t) = static_hamiltonian + sum_k drive_coeff_k(t) * drive_operator_k.
// Build H(t) = static_hamiltonian + sum_k drive_coeff_k(t) * drive_operator_k.
static Matrix hamiltonian_at(const Matrix& static_hamiltonian,
                             const std::vector<Matrix>& drive_operators,
                             const std::vector<std::vector<Complex>>& drive_samples,
                             const Eigen::VectorXd& time_points, double t) {
  Matrix result = static_hamiltonian;
  for (std::size_t k = 0; k < drive_operators.size(); ++k) {
    Complex coeff = interpolate_drive(drive_samples[k], time_points, t);
    if (coeff != Complex(0.0, 0.0)) result += coeff * drive_operators[k];
  }
  return result;
}

// Closed-system Schrödinger evolution d|psi>/dt = -i H(t) |psi> via classic
// 4th-order Runge-Kutta with a fixed step subdividing each output interval.
// Drive samples are linearly interpolated within each RK step.
Value execute_evolve(const Json& operation, const std::vector<Value>& previous_values) {
  Matrix static_hamiltonian;
  if (operation["static_hamiltonian"].is_object() || operation["static_hamiltonian"].is_array()) {
    static_hamiltonian = matrix_from_json(operation["static_hamiltonian"]);
  } else if (operation["static_hamiltonian_operand"].is_number()) {
    std::size_t operand = index_from_json(operation["static_hamiltonian_operand"], "static_hamiltonian_operand");
    if (operand >= previous_values.size()) {
      throw std::runtime_error("evolve static_hamiltonian_operand must refer to an earlier slot");
    }
    static_hamiltonian = as_dense(previous_values[operand], "evolve");
  } else {
    throw std::runtime_error("evolve requires a static_hamiltonian");
  }
  const auto& time_json = operation["time_points"].as_array();
  std::size_t num_times = time_json.size();
  if (num_times < 2) throw std::runtime_error("evolve requires at least two time points");
  Eigen::VectorXd time_points(num_times);
  for (std::size_t i = 0; i < num_times; ++i) time_points(i) = finite_number(time_json[i]);
  for (std::size_t i = 1; i < num_times; ++i) {
    if (time_points(i) <= time_points(i - 1)) {
      throw std::runtime_error("evolve time_points must be strictly increasing");
    }
  }

  const auto& operators_json = operation["drive_operators"].as_array();
  const auto& samples_json = operation["drive_samples"].as_array();
  // drive_operands references earlier built matrices; combined with literal
  // drive_operators, the total operator count must match the sample rows.
  std::vector<Matrix> drive_operators;
  drive_operators.reserve(operators_json.size());
  for (const auto& op_json : operators_json) {
    drive_operators.push_back(matrix_from_json(op_json));
  }
  bool has_drive_operands = operation.as_object().count("drive_operands") > 0 &&
                            !operation["drive_operands"].is_null();
  if (has_drive_operands) {
    for (const auto& operand_json : operation["drive_operands"].as_array()) {
      std::size_t operand = index_from_json(operand_json, "drive_operands");
      if (operand >= previous_values.size()) {
        throw std::runtime_error("evolve drive_operands must refer to earlier slots");
      }
      drive_operators.push_back(as_dense(previous_values[operand], "evolve"));
    }
  }
  if (drive_operators.size() != samples_json.size()) {
    throw std::runtime_error("evolve drive operator/sample counts differ");
  }
  std::vector<std::vector<Complex>> drive_samples;
  drive_samples.reserve(samples_json.size());
  for (std::size_t k = 0; k < drive_operators.size(); ++k) {
    if (drive_operators[k].rows() != static_hamiltonian.rows()) {
      throw std::runtime_error("evolve drive operator dimension must match static_hamiltonian");
    }
    const auto& row = samples_json[k].as_array();
    if (row.size() != num_times) {
      throw std::runtime_error("each drive_samples row must match time_points length");
    }
    std::vector<Complex> samples(num_times);
    for (std::size_t i = 0; i < num_times; ++i) samples[i] = scalar_from_json(row[i]);
    drive_samples.push_back(std::move(samples));
  }

  // Resolve collapse operators (literal + operand references) for Lindblad.
  std::vector<Matrix> collapse_operators;
  if (operation.as_object().count("collapse_operators") > 0 && !operation["collapse_operators"].is_null()) {
    for (const auto& op_json : operation["collapse_operators"].as_array()) {
      collapse_operators.push_back(matrix_from_json(op_json));
    }
  }
  if (operation.as_object().count("collapse_operands") > 0 && !operation["collapse_operands"].is_null()) {
    for (const auto& operand_json : operation["collapse_operands"].as_array()) {
      std::size_t operand = index_from_json(operand_json, "collapse_operands");
      if (operand >= previous_values.size()) {
        throw std::runtime_error("evolve collapse_operands must refer to earlier slots");
      }
      collapse_operators.push_back(as_dense(previous_values[operand], "evolve"));
    }
  }
  for (const auto& c : collapse_operators) {
    if (c.rows() != static_hamiltonian.rows() || c.cols() != static_hamiltonian.cols()) {
      throw std::runtime_error("evolve collapse operator dimension must match static_hamiltonian");
    }
  }

  Eigen::Index dimension = static_hamiltonian.rows();
  Vector state;
  const bool has_literal_state = operation["initial_state"].is_array();
  const auto& state_operand_field = operation.as_object();
  const auto state_operand_it = state_operand_field.find("initial_state_operand");
  const bool has_state_operand =
      state_operand_it != state_operand_field.end() && state_operand_it->second.is_number();
  if (has_literal_state && has_state_operand) {
    throw std::runtime_error("evolve cannot specify both initial_state and initial_state_operand");
  }
  if (has_literal_state) {
    state = Vector(dimension);
    const auto& init = operation["initial_state"].as_array();
    if (static_cast<Eigen::Index>(init.size()) != dimension) {
      throw std::runtime_error("evolve initial_state dimension must match static_hamiltonian");
    }
    for (Eigen::Index i = 0; i < dimension; ++i) state(i) = scalar_from_json(init[i]);
  } else if (has_state_operand) {
    std::size_t operand =
        index_from_json(state_operand_it->second, "initial_state_operand");
    if (operand >= previous_values.size()) {
      throw std::runtime_error("evolve initial_state_operand must refer to an earlier slot");
    }
    if (!std::holds_alternative<Vector>(previous_values[operand])) {
      throw std::runtime_error("evolve initial_state_operand requires a vector operand");
    }
    state = std::get<Vector>(previous_values[operand]);
    if (state.size() != dimension) {
      throw std::runtime_error("evolve initial_state_operand dimension must match static_hamiltonian");
    }
  } else {
    // null initial_state: ground-state eigenvector of the static Hamiltonian.
    Spectrum spectrum = std::get<Spectrum>(diagonalize_matrix(static_hamiltonian));
    state = spectrum.eigenvectors.col(0);
  }
  if (state.size() != dimension) throw std::runtime_error("evolve initial_state dimension mismatch");

  // Open-system (Lindblad) evolution when collapse operators are present:
  //   d rho/dt = -i[H(t),rho] + sum_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})
  // integrated with RK4 on the (vectorized) density matrix. Returns density
  // matrices rather than kets.
  if (!collapse_operators.empty()) {
    constexpr int kSteps = 200;
    DensityEvolution out;
    out.time_points = time_points;
    Matrix rho = state * state.adjoint();
    rho = 0.5 * (rho + rho.adjoint());
    out.densities.push_back(rho);
    const Complex neg_i(0.0, -1.0);
    // Precompute L_k^dag L_k for the anticommutator term.
    std::vector<Matrix> ldl(collapse_operators.size());
    for (std::size_t k = 0; k < collapse_operators.size(); ++k) {
      ldl[k] = collapse_operators[k].adjoint() * collapse_operators[k];
    }
    auto lindblad = [&](const Matrix& rho_in, double t) {
      Matrix h = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t);
      Matrix drho = neg_i * (h * rho_in - rho_in * h);
      for (std::size_t k = 0; k < collapse_operators.size(); ++k) {
        const Matrix& l = collapse_operators[k];
        drho += l * rho_in * l.adjoint() - 0.5 * (ldl[k] * rho_in + rho_in * ldl[k]);
      }
      return drho;
    };
    for (std::size_t interval = 1; interval < num_times; ++interval) {
      double t_start = time_points(interval - 1);
      double t_end = time_points(interval);
      double dt = (t_end - t_start) / kSteps;
      Matrix current = rho;
      for (int step = 0; step < kSteps; ++step) {
        double t = t_start + step * dt;
        Matrix k1 = lindblad(current, t);
        Matrix k2 = lindblad(current + 0.5 * dt * k1, t + dt / 2);
        Matrix k3 = lindblad(current + 0.5 * dt * k2, t + dt / 2);
        Matrix k4 = lindblad(current + dt * k3, t + dt);
        current += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
      }
      // Enforce Hermiticity and unit trace against numerical drift.
      current = 0.5 * (current + current.adjoint());
      double tr = current.trace().real();
      if (tr != 0.0) current /= tr;
      out.densities.push_back(current);
      rho = current;
    }
    return out;
  }

  // Integrate. Subdivide each output interval into a fixed number of RK4 steps.
  constexpr int kStepsPerInterval = 200;
  Evolution evolution;
  evolution.time_points = time_points;
  evolution.states = Matrix(dimension, static_cast<Eigen::Index>(num_times));
  evolution.states.col(0) = state;
  const Complex neg_i(0.0, -1.0);
  for (std::size_t interval = 1; interval < num_times; ++interval) {
    double t_start = time_points(interval - 1);
    double t_end = time_points(interval);
    double dt = (t_end - t_start) / kStepsPerInterval;
    Vector psi = state;
    for (int step = 0; step < kStepsPerInterval; ++step) {
      double t = t_start + step * dt;
      Matrix h1 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t);
      Matrix h2 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t + dt / 2);
      Matrix h4 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t + dt);
      // k3 uses the midpoint Hamiltonian (same as k2's h2).
      Vector k1 = neg_i * (h1 * psi);
      Vector k2 = neg_i * (h2 * (psi + 0.5 * dt * k1));
      Vector k3 = neg_i * (h2 * (psi + 0.5 * dt * k2));
      Vector k4 = neg_i * (h4 * (psi + dt * k3));
      psi += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    // Renormalize to suppress drift and keep the ket normalized.
    psi.normalize();
    evolution.states.col(static_cast<Eigen::Index>(interval)) = psi;
    state = psi;
  }
  return evolution;
}

// Integrate one ket through the drive to the final time, returning the state
// (not renormalized here; caller decides). Used by gate-fidelity projection.
// Integrate one ket through the drive to the final time, returning the state
// (not renormalized here; caller decides).  Used by gate-fidelity projection.
static Vector evolve_final_state(const Matrix& static_hamiltonian,
                                 const std::vector<Matrix>& drive_operators,
                                 const std::vector<std::vector<Complex>>& drive_samples,
                                 const Eigen::VectorXd& time_points, Vector psi) {
  constexpr int kStepsPerInterval = 200;
  const Complex neg_i(0.0, -1.0);
  std::size_t num_times = static_cast<std::size_t>(time_points.size());
  for (std::size_t interval = 1; interval < num_times; ++interval) {
    double t_start = time_points(interval - 1);
    double t_end = time_points(interval);
    double dt = (t_end - t_start) / kStepsPerInterval;
    for (int step = 0; step < kStepsPerInterval; ++step) {
      double t = t_start + step * dt;
      Matrix h1 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t);
      Matrix h2 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t + dt / 2);
      Matrix h4 = hamiltonian_at(static_hamiltonian, drive_operators, drive_samples, time_points, t + dt);
      Vector k1 = neg_i * (h1 * psi);
      Vector k2 = neg_i * (h2 * (psi + 0.5 * dt * k1));
      Vector k3 = neg_i * (h2 * (psi + 0.5 * dt * k2));
      Vector k4 = neg_i * (h4 * (psi + dt * k3));
      psi += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
  }
  return psi;
}

// Gate fidelity: run a loaded single-mode Hamiltonian under a sampled drive on
// the two computational-basis kets, project back, optionally correct the
// rotating frame, unitarize to SU(2), and report fidelity + leakage.
Value execute_gate_fidelity(const Json& operation, const std::vector<Value>& previous_values) {
  std::size_t ham_operand = index_from_json(operation["static_hamiltonian_operand"], "static_hamiltonian_operand");
  std::size_t drive_operand = index_from_json(operation["drive_operand"], "drive_operand");
  if (ham_operand >= previous_values.size() || drive_operand >= previous_values.size()) {
    throw std::runtime_error("gate_fidelity operands must refer to earlier slots");
  }
  Matrix static_hamiltonian = as_dense(previous_values[ham_operand], "gate_fidelity");
  Matrix drive_matrix = as_dense(previous_values[drive_operand], "gate_fidelity");
  const auto& time_json = operation["time_points"].as_array();
  std::size_t num_times = time_json.size();
  Eigen::VectorXd time_points(num_times);
  for (std::size_t i = 0; i < num_times; ++i) time_points(i) = finite_number(time_json[i]);
  const auto& samples_json = operation["drive_samples"].as_array();
  if (samples_json.size() != num_times) {
    throw std::runtime_error("gate_fidelity drive_samples must match time_points length");
  }
  std::vector<std::vector<Complex>> drive_samples(1);
  drive_samples[0].resize(num_times);
  for (std::size_t i = 0; i < num_times; ++i) drive_samples[0][i] = scalar_from_json(samples_json[i]);
  std::vector<Matrix> drive_operators{drive_matrix};

  const auto& basis_operands_field = operation.as_object();
  const auto basis_it = basis_operands_field.find("basis");
  const JsonArray empty_basis;
  const JsonArray& basis_json = (basis_it != basis_operands_field.end() && basis_it->second.is_array())
                                    ? basis_it->second.as_array()
                                    : empty_basis;
  const auto basis_operands_it = basis_operands_field.find("basis_operands");
  const bool has_basis_operands =
      basis_operands_it != basis_operands_field.end() &&
      basis_operands_it->second.is_array() &&
      !basis_operands_it->second.as_array().empty();
  const bool has_literal_basis = !basis_json.empty();
  if (has_literal_basis && has_basis_operands) {
    throw std::runtime_error("gate_fidelity cannot specify both basis and basis_operands");
  }
  Eigen::Index dimension = static_hamiltonian.rows();
  std::vector<Vector> basis;
  if (has_basis_operands) {
    for (const auto& operand_json : basis_operands_it->second.as_array()) {
      std::size_t operand = index_from_json(operand_json, "basis_operands");
      if (operand >= previous_values.size()) {
        throw std::runtime_error("gate_fidelity basis_operands must refer to earlier slots");
      }
      if (!std::holds_alternative<Vector>(previous_values[operand])) {
        throw std::runtime_error("gate_fidelity basis_operands requires vector operands");
      }
      Vector ket = std::get<Vector>(previous_values[operand]);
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
  // Project the evolved basis kets onto the computational subspace.
  Matrix raw(2, 2);
  std::vector<Vector> evolved;
  for (std::size_t b = 0; b < 2; ++b) {
    evolved.push_back(evolve_final_state(static_hamiltonian, drive_operators, drive_samples, time_points, basis[b]));
  }
  for (std::size_t col = 0; col < 2; ++col) {
    for (std::size_t row = 0; row < 2; ++row) {
      raw(row, col) = basis[row].dot(evolved[col]);
    }
  }
  // Explicit compiler-computed diagonal phase shift.  The engine performs no
  // frame or frequency interpretation.
  if (phase_shift_rad != 0.0) {
    Complex phase = std::exp(Complex(0.0, phase_shift_rad));
    raw(0, 0) *= phase;
    raw(1, 1) *= phase;
  }
  // Process fidelity uses the raw (non-unitarized) projected matrix.
  Complex trace = target.adjoint().cwiseProduct(raw).sum();  // Tr(target^dag * raw)
  double process_fidelity = std::norm(trace) / 4.0;

  // Survival/leakage: |<b|psi(t)>|^2 for each injected basis state.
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

  // Unitarize: SU(2) from the dominant singular vector of the projected block.
  Eigen::JacobiSVD<Matrix> svd(raw, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Matrix unitary = svd.matrixU() * svd.matrixV().adjoint();
  // SU(2) phase convention: make det(unitary) = 1.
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

// Dispatch one non-evolution operation: literal matrices/scalars, operator
// builders, add/scale/truncate, sparse/dense products, Kronecker products,
// diagonalize, adjoint, band extraction, eigenvalues/eigenvectors, apply
// matrix, density-matrix evolution and expectation values.  Result values are
// returned as engine-local Value variants and serialized later.
Value execute_static_operation(const Json& operation, std::size_t index,
                               const std::vector<Value>& previous_values) {
  const std::string_view type = operation["op"].as_string();
  if (type == "evolve") return execute_evolve(operation, previous_values);
  if (type == "gate_fidelity") return execute_gate_fidelity(operation, previous_values);
  if (type == "diagonalize") return execute_diagonalize(operation);
  if (type == "literal_matrix") return matrix_from_json(operation["matrix"]);
  if (type == "diagonalize_operand") {
    const auto& operand = previous_operand(previous_values, index, operation["matrix"], type);
    return diagonalize_matrix(as_dense(operand, type));
  }
  if (type == "eigenvectors") {
    const auto& operand = previous_operand(previous_values, index, operation["spectrum"], type);
    if (!std::holds_alternative<Spectrum>(operand)) {
      throw std::runtime_error("eigenvectors requires a spectrum operand");
    }
    const auto& spectrum = std::get<Spectrum>(operand);
    if (spectrum.eigenvectors.rows() != spectrum.eigenvectors.cols() ||
        spectrum.eigenvectors.rows() != spectrum.eigenvalues.size()) {
      throw std::runtime_error("eigenvectors spectrum is inconsistent");
    }
    return Matrix(spectrum.eigenvectors);
  }
  if (type == "eigenvalues") {
    const auto& operand = previous_operand(previous_values, index, operation["spectrum"], type);
    if (!std::holds_alternative<Spectrum>(operand)) {
      throw std::runtime_error("eigenvalues requires a spectrum operand");
    }
    const auto& eigenvalues = std::get<Spectrum>(operand).eigenvalues;
    Matrix result = Matrix::Zero(eigenvalues.size(), eigenvalues.size());
    for (Eigen::Index i = 0; i < eigenvalues.size(); ++i) {
      result(i, i) = Complex(eigenvalues(i), 0.0);
    }
    return result;
  }
  if (type == "adjoint") {
    const auto& operand = previous_operand(previous_values, index, operation["operand"], type);
    return Matrix(as_dense(operand, type).adjoint());
  }
  if (type == "band") {
    const auto& operand = previous_operand(previous_values, index, operation["operand"], type);
    Matrix matrix = as_dense(operand, type);
    double raw_offset = finite_number(operation["offset"]);
    if (raw_offset != std::floor(raw_offset) ||
        std::abs(raw_offset) > static_cast<double>(std::numeric_limits<Eigen::Index>::max())) {
      throw std::runtime_error("band offset must be an integer");
    }
    Eigen::Index offset = static_cast<Eigen::Index>(raw_offset);
    Eigen::Index rows = matrix.rows();
    Eigen::Index cols = matrix.cols();
    if (offset >= cols || -offset >= rows) {
      throw std::runtime_error("band offset is outside the matrix dimensions");
    }
    Matrix result = Matrix::Zero(rows, cols);
    for (Eigen::Index row = 0; row < rows; ++row) {
      Eigen::Index column = row + offset;
      if (column >= 0 && column < cols) result(row, column) = matrix(row, column);
    }
    return result;
  }
  if (type == "apply_matrix") {
    const auto& operand = previous_operand(previous_values, index, operation["operator"], type);
    Matrix matrix = as_dense(operand, type);
    const auto& entries = operation["vector"].as_array();
    if (entries.empty()) throw std::runtime_error("apply_matrix vector must not be empty");
    if (static_cast<Eigen::Index>(entries.size()) != matrix.cols()) {
      throw std::runtime_error("apply_matrix vector dimension must match operator");
    }
    Vector result(matrix.cols());
    for (Eigen::Index i = 0; i < matrix.cols(); ++i) result(i) = scalar_from_json(entries[i]);
    return Vector(matrix * result);
  }
  if (type == "analyze_spectrum") {
    const auto& operand = previous_operand(previous_values, index, operation["spectrum"], type);
    if (!std::holds_alternative<Spectrum>(operand)) {
      throw std::runtime_error("analyze_spectrum requires a spectrum operand");
    }
    const auto& spectrum = std::get<Spectrum>(operand);
    if (spectrum.eigenvalues.size() < 3) {
      throw std::runtime_error("analyze_spectrum requires at least three energy levels");
    }
    Analysis analysis{spectrum, spectrum.eigenvalues, 0.0, 0.0};
    analysis.relative_eigenvalues.array() -= spectrum.eigenvalues(0);
    constexpr double two_pi = 6.283185307179586476925286766559;
    analysis.f01_ghz = analysis.relative_eigenvalues(1) / two_pi;
    analysis.anharmonicity_ghz =
        (analysis.relative_eigenvalues(2) - 2.0 * analysis.relative_eigenvalues(1)) / two_pi;
    return analysis;
  }
  if (type == "coupling_metrics") {
    const auto& spectrum_value = previous_operand(previous_values, index, operation["spectrum"], type);
    const auto& ham_value = previous_operand(previous_values, index, operation["hamiltonian"], type);
    if (!std::holds_alternative<Spectrum>(spectrum_value)) {
      throw std::runtime_error("coupling_metrics requires a spectrum operand");
    }
    if (!std::holds_alternative<Matrix>(ham_value)) {
      throw std::runtime_error("coupling_metrics requires a dense matrix (truncated Hamiltonian) operand");
    }
    const auto& spectrum = std::get<Spectrum>(spectrum_value);
    const auto& hamiltonian = std::get<Matrix>(ham_value);

    std::vector<Eigen::Index> nlevel;
    (void)tensor_dimension(operation["nlevel"], "nlevel", &nlevel);
    const auto& mode_labels = operation["mode_labels"].as_array();
    const auto& qc_labels = operation["qc_labels"].as_array();
    const auto& qq_labels = operation["qq_labels"].as_array();
    std::size_t num_modes = nlevel.size();
    for (const auto* labels : {&mode_labels, &qc_labels, &qq_labels}) {
      for (const auto& label : *labels) {
        if (label.as_array().size() != num_modes) {
          throw std::runtime_error("coupling_metrics label dimension must match nlevel");
        }
      }
    }

    auto basis_index = [&](const Json& label) {
      std::size_t idx = 0, stride = 1;
      const auto& levels = label.as_array();
      for (std::size_t k = 0; k < num_modes; ++k) {
        std::size_t mode = num_modes - 1 - k;
        std::size_t lv = index_from_json(levels[mode], "label");
        idx += lv * stride;
        stride *= static_cast<std::size_t>(nlevel[mode]);
      }
      return static_cast<Eigen::Index>(idx);
    };

    // State identification: best |overlap|^2 of eigenvectors with product basis
    // states, search depth min(4*num_modes, num_levels).
    Eigen::Index num_levels = spectrum.eigenvalues.size();
    Eigen::Index search_len = std::min<Eigen::Index>(4 * static_cast<Eigen::Index>(num_modes), num_levels);
    auto find_state = [&](const Json& label) {
      Eigen::Index target = basis_index(label);
      Eigen::Index best = -1;
      double best_val = -1.0;
      for (Eigen::Index i = 0; i < search_len; ++i) {
        // |<basis_target | eig_i>|^2 = |eigvec[target, i]|^2 (eigenvectors in columns)
        double f = std::norm(spectrum.eigenvectors(target, i));
        if (f > best_val) { best_val = f; best = i; }
      }
      if (best < 0) throw std::runtime_error("coupling_metrics failed to identify a state");
      return best;
    };

    CouplingMetrics metrics;
    metrics.state_index.reserve(mode_labels.size());
    for (const auto& label : mode_labels) {
      metrics.state_index.push_back(static_cast<int>(find_state(label)));
    }

    constexpr double two_pi = 6.283185307179586476925286766559;
    Eigen::VectorXd rel = spectrum.eigenvalues.array() - spectrum.eigenvalues(0);
    auto at = [&](std::size_t k) { return rel(static_cast<Eigen::Index>(metrics.state_index[k])) / two_pi; };
    // mode_labels: (0,0,0),(0,0,1)=qubit1,(1,0,0)=qubit2,(0,1,0)=coupler,
    //              (1,0,1),(0,0,2)=qubit1 2nd,(2,0,0)=qubit2 2nd  (FGF1V1 convention)
    double qubit1_f01 = at(1);
    double qubit2_f01 = at(2);
    double coupler_f01 = at(3);
    double qubit1_anharm = at(5) - 2.0 * qubit1_f01;
    double qubit2_anharm = at(6) - 2.0 * qubit2_f01;
    metrics.values["qubit1_f01"] = qubit1_f01;
    metrics.values["qubit2_f01"] = qubit2_f01;
    metrics.values["coupler_f01"] = coupler_f01;
    metrics.values["qubit_f01"] = (qubit1_f01 + qubit2_f01) / 2.0;
    metrics.values["qubit1_anharmonicity"] = qubit1_anharm;
    metrics.values["qubit2_anharmonicity"] = qubit2_anharm;
    metrics.values["qubit_anharmonicity"] = (qubit1_anharm + qubit2_anharm) / 2.0;

    // Couplings from truncated-Hamiltonian matrix elements between tensor-basis states.
    auto matrix_element = [&](const Json& a, const Json& b) {
      return std::abs(hamiltonian(basis_index(a), basis_index(b))) / two_pi;
    };
    if (qc_labels.size() >= 3) {
      double q1c = matrix_element(qc_labels[1], qc_labels[0]);
      double q2c = matrix_element(qc_labels[1], qc_labels[2]);
      metrics.values["qc_g"] = (q1c + q2c) / 2.0;
    }
    if (qq_labels.size() >= 2) {
      metrics.values["qq_g"] = matrix_element(qq_labels[1], qq_labels[0]);
    }
    if (metrics.values.count("qc_g") && metrics.values.count("qq_g")) {
      double qc = metrics.values["qc_g"];
      double qq = metrics.values["qq_g"];
      double d1 = qubit1_f01 - coupler_f01, d2 = qubit2_f01 - coupler_f01;
      double s1 = qubit1_f01 + coupler_f01, s2 = qubit2_f01 + coupler_f01;
      metrics.values["qq_geff"] = qc * qc * (1.0 / d1 + 1.0 / d2 - 1.0 / s1 - 1.0 / s2) / 2.0 + qq;
    }
    return metrics;
  }
  if (type == "build_operator") {
    std::vector<Eigen::Index> levels;
    (void)tensor_dimension(operation["nlevel"], "nlevel", &levels);
    // Sparse operator terms: banded operators avoid O(d^2) dense work.
    return sparse_build_operator(operation["kind"].as_string(), levels,
                                 index_from_json(operation["qubit_index"], "qubit_index"));
  }
  if (type == "identity") {
    Eigen::Index dimension = tensor_dimension(operation["nlevel"], "nlevel");
    return sparse_identity(dimension);
  }
  if (type == "kronecker_product" || type == "matmul") {
    auto operands = operand_indices(operation, index);
    // Preserve sparsity when every operand is a sparse matrix (operator terms).
    bool all_sparse = std::all_of(operands.begin(), operands.end(),
                                  [&](std::size_t operand) {
                                    return std::holds_alternative<SpMatrix>(previous_values[operand]);
                                  });
    if (all_sparse) {
      std::vector<SpMatrix> matrices;
      matrices.reserve(operands.size());
      for (std::size_t operand : operands) {
        matrices.push_back(std::get<SpMatrix>(previous_values[operand]));
      }
      if (type == "kronecker_product") {
        SpMatrix result = matrices.front();
        for (std::size_t position = 1; position < matrices.size(); ++position) {
          // Evaluate into a temporary: sparse kroneckerProduct is not alias-safe.
          SpMatrix next = Eigen::kroneckerProduct(result, matrices[position]);
          result = std::move(next);
        }
        return result;
      }
      return sparse_matmul(matrices);
    }
    std::vector<Matrix> matrices;
    matrices.reserve(operands.size());
    for (std::size_t operand : operands) {
      matrices.push_back(as_dense(previous_values[operand], type));
    }
    return type == "kronecker_product" ? Value(kronecker_product(matrices)) : Value(matmul(matrices));
  }
  if (type == "scale") {
    const auto& operand = previous_operand(previous_values, index, operation["operand"], type);
    return scale(operand, scalar_from_json(operation["factor"]));
  }
  if (type == "add") {
    auto operands = operand_indices(operation, index);
    std::vector<Value> values;
    values.reserve(operands.size());
    for (std::size_t operand : operands) values.push_back(previous_values[operand]);
    return add(values);
  }
  if (type == "truncate") {
    const auto& operand = previous_operand(previous_values, index, operation["operand"], type);
    std::vector<Eigen::Index> old_levels;
    std::vector<Eigen::Index> new_levels;
    (void)tensor_dimension(operation["old_nlevel"], "old_nlevel", &old_levels);
    (void)tensor_dimension(operation["new_nlevel"], "new_nlevel", &new_levels);
    return truncate(operand, old_levels, new_levels);
  }
  if (type == "expectation") {
    const auto& state_value = previous_operand(previous_values, index, operation["state"], type);
    const auto& operator_value = previous_operand(previous_values, index, operation["operator"], type);
    Matrix observable = as_dense(operator_value, "expectation");
    auto expectation_of = [&](const Vector& psi) -> Complex {
      if (observable.rows() != psi.size()) {
        throw std::runtime_error("expectation operator dimension must match state dimension");
      }
      return psi.dot(observable * psi);
    };
    if (std::holds_alternative<Vector>(state_value)) {
      return expectation_of(std::get<Vector>(state_value));
    }
    if (std::holds_alternative<Evolution>(state_value)) {
      const auto& evolution = std::get<Evolution>(state_value);
      if (observable.rows() != evolution.states.rows()) {
        throw std::runtime_error("expectation operator dimension must match state dimension");
      }
      // Return a vector of complex expectation values, one per time point.
      Vector expectations(evolution.states.cols());
      for (Eigen::Index col = 0; col < evolution.states.cols(); ++col) {
        Vector psi = evolution.states.col(col);
        expectations(col) = psi.dot(observable * psi);
      }
      return expectations;
    }
    throw std::runtime_error("expectation requires a vector or evolution state operand");
  }
  throw std::runtime_error(std::string("unsupported operation: ") + std::string(type));
}

// Execute the whole IR program in array order.  Operations that carry a
// result (DiagonalizeOperand, Evolve, Expectation, StoreResult, ...) are kept
// in the value array; later operands reference them by slot index.
std::vector<Value> execute_program(const Json& program) {
  if (index_from_json(program["version"], "version") != 1) {
    throw std::runtime_error("unsupported IR version");
  }
  const auto& operations = program["operations"].as_array();
  const std::size_t op_count = operations.size();
  // Indexed slots (rather than push_back) so a pending case group can be
  // flushed in parallel: every case owns exactly one slot and reads only
  // earlier, already-published values (docs/parallel-execution-design.md).
  std::vector<Value> values(op_count);
  std::vector<char> is_pending(op_count, 0);
  std::vector<std::size_t> pending;
  std::vector<std::pair<std::size_t, std::size_t>> deferred_stores;  // (slot, operand)
  ThreadPool& pool = cpu_pool();

  auto materialize_store = [&](std::size_t slot, std::size_t operand) {
    // Stored results are dense: internal operator arithmetic may be sparse,
    // but observable/serialized matrices use the dense representation.
    const auto& stored = values[operand];
    if (std::holds_alternative<SpMatrix>(stored)) {
      values[slot] = Matrix(std::get<SpMatrix>(stored));
    } else {
      values[slot] = stored;
    }
  };

  auto flush_pending = [&]() {
    if (pending.empty()) return;
    auto run_case = [&](std::size_t k) {
      const std::size_t slot = pending[k];
      values[slot] = execute_static_operation(operations[slot], slot, values);
    };
    if (pool.size() == 0) {
      for (std::size_t k = 0; k < pending.size(); ++k) run_case(k);
    } else {
      pool.parallel_for(pending.size(), run_case);
    }
    for (const std::size_t slot : pending) is_pending[slot] = 0;
    pending.clear();
    // Stores deferred while their operand case was pending materialize now.
    for (const auto& [slot, operand] : deferred_stores) {
      materialize_store(slot, operand);
      is_pending[slot] = 0;
    }
    deferred_stores.clear();
  };

  std::unordered_set<std::string> result_labels;
  for (std::size_t index = 0; index < op_count; ++index) {
    const auto& operation = operations[index];
    if (!operation.is_object()) throw std::runtime_error("operation must be an object");
    if (index_from_json(operation["index"], "index") != index) {
      throw std::runtime_error("operation index must equal its array position");
    }
    const std::string_view operation_type = operation["op"].as_string();
    // Independent integration cases are queued and flushed as one parallel
    // group; anything that reads a queued slot forces the flush first.
    if (operation_type == "evolve" || operation_type == "gate_fidelity") {
      if (!pending.empty() &&
          operation_references_pending(operation, is_pending, index)) {
        flush_pending();
      }
      is_pending[index] = 1;
      pending.push_back(index);
      continue;
    }
    if (operation_type != "store_result" && !pending.empty() &&
        operation_references_pending(operation, is_pending, index)) {
      flush_pending();
    }
    if (operation_type == "store_result") {
      const std::string& label = operation["label"].as_string();
      if (!result_labels.insert(label).second) {
        throw std::runtime_error("duplicate store_result label: " + label);
      }
      std::size_t operand = index_from_json(operation["operand"], "operand");
      if (operand >= index) {
        throw std::runtime_error("store_result operand must refer to an earlier slot");
      }
      if (is_pending[operand]) {
        // Operand case (or an earlier deferred store) not complete yet: defer
        // the copy until the next flush — the same deferred-store design as
        // the CUDA engine — so programs interleaving cases and stores still
        // batch every case together.
        deferred_stores.emplace_back(index, operand);
        is_pending[index] = 1;
        continue;
      }
      materialize_store(index, operand);
    } else {
      values[index] = execute_static_operation(operation, index, values);
    }
  }
  flush_pending();
  return values;
}

// JSON serialization helpers.  Real-valued complex scalars are emitted as
// plain numbers to keep fixtures diffable; imaginary parts use {re,im}.
void print_json_string(std::ostream& output, std::string_view text) {
  output << '"';
  for (unsigned char character : text) {
    switch (character) {
      case '"': output << "\\\""; break;
      case '\\': output << "\\\\"; break;
      case '\b': output << "\\b"; break;
      case '\f': output << "\\f"; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (character < 0x20) {
          output << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                 << static_cast<unsigned int>(character) << std::dec << std::setfill(' ');
        } else {
          output << static_cast<char>(character);
        }
    }
  }
  output << '"';
}

void print_number(std::ostream& output, double value) {
  if (!std::isfinite(value)) throw std::runtime_error("cannot emit non-finite JSON number");
  output << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
}

// Emit a complex scalar using the canonical JSON convention above.
void print_scalar(std::ostream& output, const Complex& value) {
  if (value.imag() == 0.0) {
    print_number(output, value.real());
  } else {
    output << "{\"re\":";
    print_number(output, value.real());
    output << ",\"im\":";
    print_number(output, value.imag());
    output << '}';
  }
}

// Print matrices/vectors as nested JSON arrays of canonical scalars.
void print_matrix(std::ostream& output, const Matrix& matrix) {
  output << '[';
  for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
    if (row > 0) output << ',';
    output << '[';
    for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
      if (column > 0) output << ',';
      print_scalar(output, matrix(row, column));
    }
    output << ']';
  }
  output << ']';
}

void print_vector(std::ostream& output, const Vector& vector) {
  output << '[';
  for (Eigen::Index index = 0; index < vector.size(); ++index) {
    if (index > 0) output << ',';
    print_scalar(output, vector(index));
  }
  output << ']';
}

// Serialize one Value variant into its typed JSON envelope (see
// docs/ir-schema.md for the result shapes).
void print_value(std::ostream& output, const Value& value) {
  struct Visitor {
    std::ostream& output;
    void operator()(const Matrix& matrix) const { print_matrix(output, matrix); }
    void operator()(const SpMatrix& sparse) const { print_matrix(output, Matrix(sparse)); }
    void operator()(const Vector& vector) const { print_vector(output, vector); }
    void operator()(const Spectrum& spectrum) const {
      output << "{\"eigenvalues\":[";
      for (Eigen::Index index = 0; index < spectrum.eigenvalues.size(); ++index) {
        if (index > 0) output << ',';
        print_number(output, spectrum.eigenvalues(index));
      }
      output << "],\"eigenvectors\":";
      print_matrix(output, spectrum.eigenvectors);
      output << '}';
    }
    void operator()(const Analysis& analysis) const {
      output << "{\"kind\":\"analysis\",\"absolute_eigenvalues\":[";
      for (Eigen::Index index = 0; index < analysis.spectrum.eigenvalues.size(); ++index) {
        if (index > 0) output << ',';
        print_number(output, analysis.spectrum.eigenvalues(index));
      }
      output << "],\"relative_eigenvalues\":[";
      for (Eigen::Index index = 0; index < analysis.relative_eigenvalues.size(); ++index) {
        if (index > 0) output << ',';
        print_number(output, analysis.relative_eigenvalues(index));
      }
      output << "],\"f01_GHz\":";
      print_number(output, analysis.f01_ghz);
      output << ",\"anharmonicity_GHz\":";
      print_number(output, analysis.anharmonicity_ghz);
      output << ",\"eigenvectors\":";
      print_matrix(output, analysis.spectrum.eigenvectors);
      output << '}';
    }
    void operator()(const CouplingMetrics& metrics) const {
      output << "{\"kind\":\"coupling_metrics\",\"state_index\":[";
      for (std::size_t i = 0; i < metrics.state_index.size(); ++i) {
        if (i > 0) output << ',';
        output << metrics.state_index[i];
      }
      output << "],\"values\":{";
      bool first = true;
      for (const auto& [key, val] : metrics.values) {
        if (!first) output << ',';
        first = false;
        print_json_string(output, key);
        output << ':';
        print_number(output, val);
      }
      output << "}}";
    }
    void operator()(const Evolution& evolution) const {
      output << "{\"kind\":\"evolution\",\"time_points\":[";
      for (Eigen::Index i = 0; i < evolution.time_points.size(); ++i) {
        if (i > 0) output << ',';
        print_number(output, evolution.time_points(i));
      }
      output << "],\"states\":[";
      // Each column is a ket; emit as an array of state vectors.
      for (Eigen::Index col = 0; col < evolution.states.cols(); ++col) {
        if (col > 0) output << ',';
        output << '[';
        for (Eigen::Index row = 0; row < evolution.states.rows(); ++row) {
          if (row > 0) output << ',';
          print_scalar(output, evolution.states(row, col));
        }
        output << ']';
      }
      output << "]}";
    }
    void operator()(const DensityEvolution& evolution) const {
      output << "{\"kind\":\"density_evolution\",\"time_points\":[";
      for (Eigen::Index i = 0; i < evolution.time_points.size(); ++i) {
        if (i > 0) output << ',';
        print_number(output, evolution.time_points(i));
      }
      output << "],\"densities\":[";
      for (std::size_t k = 0; k < evolution.densities.size(); ++k) {
        if (k > 0) output << ',';
        print_matrix(output, evolution.densities[k]);
      }
      output << "]}";
    }
    void operator()(const GateMetrics& metrics) const {
      output << "{\"kind\":\"gate_metrics\",\"process_fidelity\":";
      print_number(output, metrics.process_fidelity);
      output << ",\"average_gate_fidelity\":";
      print_number(output, metrics.average_gate_fidelity);
      output << ",\"unitarity_error\":";
      print_number(output, metrics.unitarity_error);
      output << ",\"average_leakage\":";
      print_number(output, metrics.average_leakage);
      output << ",\"survival_probability\":";
      print_number(output, metrics.survival_probability);
      output << ",\"leakage0\":";
      print_number(output, metrics.leakage0);
      output << ",\"leakage1\":";
      print_number(output, metrics.leakage1);
      output << ",\"unitary\":";
      print_matrix(output, metrics.unitary);
      output << ",\"raw_unitary\":";
      print_matrix(output, metrics.raw_unitary);
      output << '}';
    }
    void operator()(const Complex& scalar) const { print_scalar(output, scalar); }
  };
  std::visit(Visitor{output}, value);
}

// Final output: a top-level object containing the stored/interesting results
// keyed by their StoreResult labels (legacy envelope until the typed-result
// transition described in docs/ir-schema.md).
void emit_results(std::ostream& output, const Json& program, const std::vector<Value>& values) {
  const auto& operations = program["operations"].as_array();
  if (operations.size() != values.size()) throw std::runtime_error("result/operation count mismatch");
  output << '{';
  bool first = true;
  for (std::size_t index = 0; index < operations.size(); ++index) {
    const auto& operation = operations[index];
    if (operation["op"].as_string() != "store_result") continue;
    if (!first) output << ',';
    first = false;
    print_json_string(output, operation["label"].as_string());
    output << ':';
    print_value(output, values[index]);
  }
  output << "}\n";
}

} // namespace suqu
