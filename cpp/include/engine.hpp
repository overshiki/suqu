#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <unsupported/Eigen/KroneckerProduct>

#include "json.hpp"

namespace suqu {

using Complex = std::complex<double>;
using Matrix = Eigen::MatrixXcd;
using Vector = Eigen::VectorXcd;
using SpMatrix = Eigen::SparseMatrix<Complex>;

struct Spectrum {
  Eigen::VectorXd eigenvalues;
  Matrix eigenvectors;
};

struct Analysis {
  Spectrum spectrum;
  Eigen::VectorXd relative_eigenvalues;
  double f01_ghz;
  double anharmonicity_ghz;
};

struct CouplingMetrics {
  std::vector<int> state_index;
  std::map<std::string, double> values;  // qubit1_f01, qubit2_f01, coupler_f01, anharmonicities, qc_g, qq_g, qq_geff
};

struct Evolution {
  // Time-evolved states (columns of `states` are the ket at each time point).
  Matrix states;
  Eigen::VectorXd time_points;
};

struct DensityEvolution {
  // Time-evolved density matrices as a flat list (one d x d matrix per time point).
  std::vector<Matrix> densities;
  Eigen::VectorXd time_points;
};

struct GateMetrics {
  Matrix raw_unitary;      // 2x2 projected process matrix (before frame/unitariization)
  Matrix unitary;          // final (unitarized/su2) 2x2 matrix
  double process_fidelity;
  double average_gate_fidelity;
  double average_leakage;
  double unitarity_error;
  double survival_probability;
  double leakage0;
  double leakage1;
};

using Value = std::variant<Matrix, SpMatrix, Vector, Spectrum, Analysis, CouplingMetrics, Evolution, DensityEvolution, GateMetrics, Complex>;

Complex scalar_from_json(const Json& json);
Matrix matrix_from_json(const Json& json);
Value execute_diagonalize(const Json& operation);
Value execute_static_operation(const Json& operation, std::size_t index,
                               const std::vector<Value>& previous_values);
std::vector<Value> execute_program(const Json& program);

Matrix build_operator(const std::string& kind, const std::vector<Eigen::Index>& nlevel,
                      std::size_t mode_index);
SpMatrix sparse_build_operator(const std::string& kind, const std::vector<Eigen::Index>& nlevel,
                               std::size_t mode_index);
Matrix matmul(const std::vector<Matrix>& operands);
Matrix kronecker_product(const std::vector<Matrix>& operands);
Value scale(const Value& operand, const Complex& factor);
Value add(const std::vector<Value>& operands);
Value truncate(const Value& operand, const std::vector<Eigen::Index>& old_nlevel,
               const std::vector<Eigen::Index>& new_nlevel);
// Numeric operand access accepting dense or sparse matrices.
bool is_matrix_like(const Value& value);
Matrix as_dense(const Value& value, std::string_view operation);
SpMatrix as_sparse(const Value& value, std::string_view operation);

// Result labels and strings are escaped before writing valid JSON.
void print_json_string(std::ostream& output, std::string_view text);
void print_number(std::ostream& output, double value);
void print_scalar(std::ostream& output, const Complex& value);
void print_matrix(std::ostream& output, const Matrix& matrix);
void print_vector(std::ostream& output, const Vector& vector);
void print_value(std::ostream& output, const Value& value);
void emit_results(std::ostream& output, const Json& program, const std::vector<Value>& values);

// Absolute plus relative tolerance, with matrix/vector infinity norm used as
// the scale. Tests and validation use this instead of an unscaled threshold.
inline double tolerance(double absolute, double relative, double scale) {
  return absolute + relative * scale;
}

} // namespace suqu
