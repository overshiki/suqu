#include <algorithm>
#include <complex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "engine.hpp"
#include "json.hpp"

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void expect_close(double expected, double actual, double absolute, double relative,
                  const std::string& label) {
  double scale = std::max(std::abs(expected), std::abs(actual));
  double error = std::abs(expected - actual);
  require(std::isfinite(actual) && error <= suqu::tolerance(absolute, relative, scale),
          label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual) +
              ", error " + std::to_string(error));
}

void expect_vector_close(const Eigen::VectorXd& expected, const Eigen::VectorXd& actual,
                         double absolute, double relative, const std::string& label) {
  require(expected.size() == actual.size(), label + ": vector lengths differ");
  for (Eigen::Index index = 0; index < expected.size(); ++index) {
    expect_close(expected(index), actual(index), absolute, relative,
                 label + "[" + std::to_string(index) + "]");
  }
}

void expect_matrix_close(const suqu::Matrix& expected, const suqu::Matrix& actual,
                         double absolute, double relative, const std::string& label) {
  require(expected.rows() == actual.rows() && expected.cols() == actual.cols(),
          label + ": matrix shapes differ");
  double scale = std::max(expected.cwiseAbs().maxCoeff(), actual.cwiseAbs().maxCoeff());
  double error = (expected - actual).cwiseAbs().maxCoeff();
  require(error <= suqu::tolerance(absolute, relative, scale),
          label + ": max error " + std::to_string(error));
}

void test_fixture(const suqu::Json& fixture_case) {
  std::string name = fixture_case["name"].as_string();
  suqu::Matrix matrix = suqu::matrix_from_json(fixture_case["matrix"]);
  suqu::Value value = suqu::execute_diagonalize(fixture_case);
  const auto& spectrum = std::get<suqu::Spectrum>(value);
  Eigen::VectorXd expected_values(fixture_case["eigenvalues"].as_array().size());
  const auto& expected_values_json = fixture_case["eigenvalues"].as_array();
  for (std::size_t index = 0; index < expected_values_json.size(); ++index) {
    expected_values(static_cast<Eigen::Index>(index)) = expected_values_json[index].as_number();
  }
  suqu::Matrix expected_vectors = suqu::matrix_from_json(fixture_case["eigenvectors"]);
  const auto& tolerance_json = fixture_case["tolerance"];
  double absolute = tolerance_json["absolute"].as_number();
  double relative = tolerance_json["relative"].as_number();
  expect_vector_close(expected_values, spectrum.eigenvalues, absolute, relative,
                      name + "/eigenvalues");

  // Validate eigenvectors through phase/projector-independent invariants. For
  // nondegenerate eigenvalues, also compare directly with SciPy after aligning
  // the phase of each column.
  suqu::Matrix gram = spectrum.eigenvectors.adjoint() * spectrum.eigenvectors;
  expect_matrix_close(suqu::Matrix::Identity(matrix.rows(), matrix.rows()), gram,
                      absolute, relative, name + "/orthogonality");
  for (Eigen::Index column = 0; column < matrix.cols(); ++column) {
    suqu::Vector eigenvector = spectrum.eigenvectors.col(column);
    suqu::Matrix residual = matrix * eigenvector - spectrum.eigenvalues(column) * eigenvector;
    expect_close(0.0, residual.cwiseAbs().maxCoeff(), absolute,
                 relative * std::max(1.0, std::abs(spectrum.eigenvalues(column))),
                 name + "/eigenvector_residual");
    suqu::Complex overlap(0.0, 0.0);
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
      overlap += std::conj(expected_vectors(row, column)) * eigenvector(row);
    }
    if (std::abs(overlap) > 1e-10) {
      suqu::Complex phase = std::conj(overlap) / std::abs(overlap);
      suqu::Matrix phase_aligned = expected_vectors.col(column) * phase;
      expect_matrix_close(phase_aligned, eigenvector,
                          absolute, relative, name + "/phase_aligned_eigenvector");
    }
  }
  std::cout << "PASS " << name << '\n';
}

void expect_rejection(const std::string& json, const std::string& expected_error) {
  try {
    suqu::Json operation = suqu::parse_json(json);
    (void)suqu::execute_diagonalize(operation);
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(expected_error) != std::string::npos,
            "wrong rejection error: " + std::string(error.what()));
    std::cout << "PASS rejection: " << expected_error << '\n';
    return;
  }
  throw std::runtime_error("expected diagonalize input to be rejected");
}

void test_non_hermitian_rejection() {
  expect_rejection(
      "{\"matrix\":[[1,{\"re\":2,\"im\":1}],[{\"re\":2,\"im\":-0.5},3]]}",
      "Hermitian");
  expect_rejection(
      "{\"matrix\":[[1e100,2e100],[2.000000000001e100,3e100]]}",
      "Hermitian");
  expect_rejection("{\"matrix\":[[1,2,3],[4,5,6]]}", "square");
  expect_rejection("{\"matrix\":[]}", "nonempty");
  expect_rejection("{\"matrix\":[[{\"re\":1}]]}", "missing key");
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: test_eigensolver <p2_spectrum.json>\n";
    return 2;
  }
  try {
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("cannot open spectrum fixtures");
    std::ostringstream buffer;
    buffer << input.rdbuf();
    suqu::Json fixture = suqu::parse_json(buffer.str());
    require(fixture["schema"].as_string() == "suqu.p2-spectrum-fixtures.v1",
            "unexpected fixture schema");
    const auto& provenance = fixture["provenance"];
    require(!provenance["imports_pysuqu"].as_bool() && !provenance["imports_qutip"].as_bool(),
            "fixtures must be independent of pysuqu and QuTiP");
    for (const auto& fixture_case : fixture["cases"].as_array()) test_fixture(fixture_case);
    test_non_hermitian_rejection();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "All complex eigensolver tests passed\n";
  return 0;
}
