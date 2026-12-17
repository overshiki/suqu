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

void expect_matrix_close(const suqu::Matrix& expected, const suqu::Matrix& actual,
                         double absolute, double relative, const std::string& label) {
  require(expected.rows() == actual.rows() && expected.cols() == actual.cols(),
          label + ": matrix shapes differ");
  if (expected.size() == 0) return;
  double scale = std::max(expected.cwiseAbs().maxCoeff(), actual.cwiseAbs().maxCoeff());
  double error = (expected - actual).cwiseAbs().maxCoeff();
  require(error <= suqu::tolerance(absolute, relative, scale),
          label + ": max error " + std::to_string(error));
}

void expect_vector_close(const suqu::Vector& expected, const suqu::Vector& actual,
                         double absolute, double relative, const std::string& label) {
  require(expected.size() == actual.size(), label + ": vector lengths differ");
  double error = (expected - actual).cwiseAbs().maxCoeff();
  require(error <= suqu::tolerance(absolute, relative, 1.0),
          label + ": max error " + std::to_string(error));
}

void test_fixture(const suqu::Json& fixture) {
  require(fixture["schema"].as_string() == "suqu.p2-static-fixtures.v1",
          "unexpected fixture schema");
  const auto& provenance = fixture["provenance"];
  require(!provenance["imports_pysuqu"].as_bool() && !provenance["imports_qutip"].as_bool(),
          "fixtures must be independent of pysuqu and QuTiP");
  const auto& program = fixture["program"];
  auto values = suqu::execute_program(program);
  const auto& operations = program["operations"].as_array();
  double absolute = fixture["tolerance"]["absolute"].as_number();
  double relative = fixture["tolerance"]["relative"].as_number();
  for (const auto& item : fixture["expected"].as_object()) {
    const auto& label = item.first;
    const auto& expected = item.second;
    require(expected["kind"].as_string() == "matrix", "unexpected expected value kind");
    bool found = false;
    for (const auto& operation : operations) {
      if (operation["op"].as_string() == "store_result" && operation["label"].as_string() == label) {
        found = true;
        std::size_t index = static_cast<std::size_t>(operation["index"].as_number());
        const auto& actual = std::get<suqu::Matrix>(values[index]);
        expect_matrix_close(suqu::matrix_from_json(expected["data"]), actual,
                            absolute, relative, label);
        break;
      }
    }
    require(found, "missing stored fixture result " + label);
  }
  std::cout << "PASS " << fixture["expected"].as_object().size()
            << " independently computed static-operation results\n";
}

void expect_rejection(const std::string& json, const std::string& expected_error) {
  try {
    auto program = suqu::parse_json(json);
    (void)suqu::execute_program(program);
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(expected_error) != std::string::npos,
            "wrong rejection error: " + std::string(error.what()));
    std::cout << "PASS rejection: " << expected_error << '\n';
    return;
  }
  throw std::runtime_error("expected invalid static program to be rejected");
}

void test_rectangular_matmul() {
  suqu::Matrix left(2, 3);
  left << suqu::Complex(1, 1), suqu::Complex(2, -0.5), suqu::Complex(0.25, 0),
          suqu::Complex(-1, 0.5), suqu::Complex(0, 1), suqu::Complex(3, -1);
  suqu::Matrix right(3, 2);
  right << suqu::Complex(1, -1), suqu::Complex(0, 2),
           suqu::Complex(0.5, 0), suqu::Complex(-1, 0.5),
           suqu::Complex(2, 1), suqu::Complex(1, 0);
  auto program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"scale\",\"index\":1,\"operand\":0,\"factor\":{\"re\":0,\"im\":1}}]}");
  auto values = suqu::execute_program(program);
  expect_matrix_close(suqu::Complex(0, 1) * suqu::Matrix::Identity(2, 2),
                      suqu::as_dense(values[1], "test"), 1e-14, 1e-14,
                      "complex_scale_identity");
  suqu::Matrix actual = suqu::matmul({left, right});
  expect_matrix_close(left * right, actual, 1e-14, 1e-14, "rectangular_matmul");
  std::cout << "PASS rectangular matrix multiplication\n";
}

void test_operator_invariants() {
  for (Eigen::Index dimension : {Eigen::Index(1), Eigen::Index(2), Eigen::Index(5)}) {
    suqu::Matrix creation = suqu::build_operator("creation", {dimension}, 0);
    suqu::Matrix annihilation = suqu::build_operator("annihilation", {dimension}, 0);
    suqu::Matrix number = suqu::build_operator("number", {dimension}, 0);
    expect_matrix_close(number, suqu::matmul({creation, annihilation}), 1e-14, 1e-14,
                        "a_dag_a_equals_number");
  }
  // For subsystem 0 the result is A ⊗ I, and for subsystem 1 it is I ⊗ A.
  suqu::Matrix mode_zero = suqu::build_operator("number", {2, 3}, 0);
  suqu::Matrix local_number = suqu::build_operator("number", {2}, 0);
  suqu::Matrix identity_three = suqu::Matrix::Identity(3, 3);
  expect_matrix_close(Eigen::kroneckerProduct(local_number, identity_three), mode_zero,
                      1e-14, 1e-14, "leftmost_tensor_mode");
  std::cout << "PASS Fock number identity and tensor ordering invariants\n";
}

void test_vectors_and_truncation() {
  // Vector values are introduced through the engine's public value type. Their
  // serialization is exercised here until dynamics introduces a vector IR op.
  suqu::Vector vector(6);
  for (Eigen::Index index = 0; index < 6; ++index) vector(index) = suqu::Complex(index, -index);
  std::ostringstream output;
  suqu::print_vector(output, vector);
  auto encoded = suqu::parse_json(output.str());
  require(encoded.as_array().size() == 6, "vector JSON length mismatch");
  require(encoded[1].as_object().at("re").as_number() == 1.0, "vector JSON real component");
  require(encoded[1].as_object().at("im").as_number() == -1.0, "vector JSON imaginary component");
  suqu::Vector scaled = std::get<suqu::Vector>(suqu::scale(vector, suqu::Complex(0.5, -1.0)));
  expect_vector_close(vector * suqu::Complex(0.5, -1.0), scaled, 1e-14, 1e-14,
                      "vector_scale");
  suqu::Vector added = std::get<suqu::Vector>(suqu::add({vector, scaled}));
  expect_vector_close(vector + scaled, added, 1e-14, 1e-14, "vector_add");
  suqu::Vector truncated = std::get<suqu::Vector>(suqu::truncate(vector, {3, 2}, {2, 2}));
  suqu::Vector expected_truncated(4);
  expected_truncated << vector(0), vector(1), vector(2), vector(3);
  expect_vector_close(expected_truncated, truncated, 1e-14, 1e-14, "vector_truncate");
  std::cout << "PASS complex vector serialization, scaling, addition, and truncation\n";
}

void test_rejections() {
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"build_operator\",\"index\":0,\"kind\":\"number\",\"nlevel\":[2],\"qubit_index\":1}]}",
      "outside nlevel");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"build_operator\",\"index\":0,\"kind\":\"number\",\"nlevel\":[2,0],\"qubit_index\":0}]}",
      "positive");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"identity\",\"index\":1,\"nlevel\":[3]},"
      "{\"op\":\"matmul\",\"index\":2,\"operands\":[0,1]}]}", "dimensions do not agree");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"identity\",\"index\":1,\"nlevel\":[3]},"
      "{\"op\":\"add\",\"index\":2,\"operands\":[0,1]}]}", "shapes must agree");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[3]},"
      "{\"op\":\"truncate\",\"index\":1,\"operand\":0,\"old_nlevel\":[3],\"new_nlevel\":[4]}]}",
      "increase");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"truncate\",\"index\":1,\"operand\":0,\"old_nlevel\":[2,2],\"new_nlevel\":[2,2]}]}",
      "shape");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"scale\",\"index\":1,\"operand\":1,\"factor\":2}]}", "earlier");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"scale\",\"index\":1,\"operand\":0,\"factor\":2},"
      "{\"op\":\"expectation\",\"index\":2,\"state\":0,\"operator\":1}]}",
      "vector or evolution state operand");
}

void test_frame_operations() {
  const char* program_json =
      "{\"version\":1,\"operations\":["
      "{\"op\":\"diagonalize\",\"index\":0,\"matrix\":"
      "[[2,{\"re\":1,\"im\":1},0],[{\"re\":1,\"im\":-1},3,0],[0,0,-1]]},"
      "{\"op\":\"eigenvectors\",\"index\":1,\"spectrum\":0},"
      "{\"op\":\"eigenvalues\",\"index\":2,\"spectrum\":0},"
      "{\"op\":\"adjoint\",\"index\":3,\"operand\":1},"
      "{\"op\":\"band\",\"index\":4,\"operand\":1,\"offset\":1},"
      "{\"op\":\"band\",\"index\":5,\"operand\":1,\"offset\":-1},"
      "{\"op\":\"band\",\"index\":6,\"operand\":1,\"offset\":0},"
      "{\"op\":\"apply_matrix\",\"index\":7,\"operator\":3,\"vector\":[1,0,0]},"
      "{\"op\":\"literal_matrix\",\"index\":8,\"matrix\":[[0,1],[1,0]]},"
      "{\"op\":\"apply_matrix\",\"index\":9,\"operator\":8,\"vector\":[1,0]},"
      "{\"op\":\"evolve\",\"index\":10,\"static_hamiltonian\":[[0,0],[0,1]],"
      "\"drive_operators\":[],\"drive_samples\":[],\"time_points\":[0,1],"
      "\"initial_state\":null,\"initial_state_operand\":9},"
      "{\"op\":\"literal_matrix\",\"index\":11,\"matrix\":[[1,0],[0,1]]},"
      "{\"op\":\"literal_matrix\",\"index\":12,\"matrix\":[[0,1],[1,0]]},"
      "{\"op\":\"apply_matrix\",\"index\":13,\"operator\":11,\"vector\":[1,0]},"
      "{\"op\":\"apply_matrix\",\"index\":14,\"operator\":11,\"vector\":[0,1]},"
      "{\"op\":\"gate_fidelity\",\"index\":15,\"static_hamiltonian_operand\":11,"
      "\"drive_operand\":12,\"drive_samples\":[0,0],\"time_points\":[0,1],"
      "\"basis\":[],\"basis_operands\":[13,14],"
      "\"target_unitary\":[[1,0],[0,1]],\"phase_shift_rad\":0.7}"
      "]}";
  suqu::Json program = suqu::parse_json(program_json);
  auto values = suqu::execute_program(program);
  const auto& spectrum = std::get<suqu::Spectrum>(values[0]);
  const auto& vectors = std::get<suqu::Matrix>(values[1]);
  const auto& eigenvalues = std::get<suqu::Matrix>(values[2]);
  const auto& adjoint = std::get<suqu::Matrix>(values[3]);
  expect_matrix_close(spectrum.eigenvectors, vectors, 1e-14, 1e-14, "eigenvectors copy");
  suqu::Matrix hamiltonian(3, 3);
  hamiltonian << 2.0, suqu::Complex(1.0, 1.0), 0.0,
      suqu::Complex(1.0, -1.0), 3.0, 0.0,
      0.0, 0.0, -1.0;
  expect_matrix_close(suqu::Matrix::Identity(3, 3), vectors.adjoint() * vectors,
                      1e-12, 1e-12, "eigenvectors orthonormal");
  expect_matrix_close(hamiltonian, vectors * eigenvalues * vectors.adjoint(),
                      1e-12, 1e-12, "eigen reconstruction");
  suqu::Matrix diagonal = suqu::Matrix::Zero(3, 3);
  for (Eigen::Index i = 0; i < 3; ++i) diagonal(i, i) = suqu::Complex(spectrum.eigenvalues(i), 0.0);
  expect_matrix_close(diagonal, eigenvalues, 1e-14, 1e-14, "eigenvalues diagonal");
  expect_matrix_close(spectrum.eigenvectors.adjoint(), adjoint, 1e-14, 1e-14, "adjoint");
  const auto& upper = std::get<suqu::Matrix>(values[4]);
  const auto& lower = std::get<suqu::Matrix>(values[5]);
  const auto& on_diagonal = std::get<suqu::Matrix>(values[6]);
  for (Eigen::Index row = 0; row < 3; ++row) {
    for (Eigen::Index column = 0; column < 3; ++column) {
      suqu::Complex expected_upper = column - row == 1 ? vectors(row, column) : suqu::Complex(0.0, 0.0);
      suqu::Complex expected_lower = column - row == -1 ? vectors(row, column) : suqu::Complex(0.0, 0.0);
      suqu::Complex expected_diagonal = column == row ? vectors(row, column) : suqu::Complex(0.0, 0.0);
      require(std::abs(upper(row, column) - expected_upper) < 1e-14, "band +1");
      require(std::abs(lower(row, column) - expected_lower) < 1e-14, "band -1");
      require(std::abs(on_diagonal(row, column) - expected_diagonal) < 1e-14, "band 0");
    }
  }
  const auto& applied = std::get<suqu::Vector>(values[7]);
  expect_vector_close(suqu::Vector(vectors.adjoint().col(0)), applied, 1e-14, 1e-14,
                      "apply_matrix");
  const auto& evolution = std::get<suqu::Evolution>(values[10]);
  require(evolution.states.cols() == 2, "evolve time point count");
  suqu::Vector expected_final(2);
  expected_final << suqu::Complex(0.0, 0.0), std::polar(1.0, -1.0);
  expect_vector_close(expected_final, suqu::Vector(evolution.states.col(1)), 1e-9, 1e-9,
                      "evolve initial_state_operand");
  const auto& gate = std::get<suqu::GateMetrics>(values[15]);
  require(std::abs(gate.average_gate_fidelity - 1.0) < 1e-12, "gate_fidelity basis_operands");
  require(gate.average_leakage < 1e-12, "gate_fidelity basis_operands leakage");
  suqu::Complex phase = std::polar(1.0, 0.7 - 1.0);
  require(std::abs(gate.raw_unitary(0, 0) - phase) < 1e-9, "gate_fidelity phase_shift diagonal");
  require(std::abs(gate.raw_unitary(1, 1) - phase) < 1e-9, "gate_fidelity phase_shift diagonal");
  require(std::abs(gate.raw_unitary(0, 1)) < 1e-9, "gate_fidelity phase_shift off diagonal");
  require(std::abs(gate.raw_unitary(1, 0)) < 1e-9, "gate_fidelity phase_shift off diagonal");
}

void test_frame_rejections() {
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"eigenvectors\",\"index\":1,\"spectrum\":0}]}",
      "eigenvectors requires a spectrum operand");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"eigenvalues\",\"index\":1,\"spectrum\":0}]}",
      "eigenvalues requires a spectrum operand");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"adjoint\",\"index\":0,\"operand\":0}]}",
      "earlier slot");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"band\",\"index\":1,\"operand\":0,\"offset\":2}]}",
      "band offset");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"apply_matrix\",\"index\":1,\"operator\":0,\"vector\":[1,0,0]}]}",
      "apply_matrix vector dimension");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"apply_matrix\",\"index\":1,\"operator\":0,\"vector\":[1,0]},"
      "{\"op\":\"evolve\",\"index\":2,\"static_hamiltonian\":[[0,0],[0,1]],"
      "\"drive_operators\":[],\"drive_samples\":[],\"time_points\":[0,1],"
      "\"initial_state\":[1,0],\"initial_state_operand\":1}]}",
      "cannot specify both initial_state");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"evolve\",\"index\":1,\"static_hamiltonian\":[[0,0],[0,1]],"
      "\"drive_operators\":[],\"drive_samples\":[],\"time_points\":[0,1],"
      "\"initial_state\":null,\"initial_state_operand\":0}]}",
      "initial_state_operand requires a vector operand");
  expect_rejection(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"literal_matrix\",\"index\":0,\"matrix\":[[0,0],[0,0]]},"
      "{\"op\":\"literal_matrix\",\"index\":1,\"matrix\":[[0,1],[1,0]]},"
      "{\"op\":\"apply_matrix\",\"index\":2,\"operator\":0,\"vector\":[1,0]},"
      "{\"op\":\"apply_matrix\",\"index\":3,\"operator\":0,\"vector\":[0,1]},"
      "{\"op\":\"gate_fidelity\",\"index\":4,\"static_hamiltonian_operand\":0,"
      "\"drive_operand\":1,\"drive_samples\":[0,0],\"time_points\":[0,1],"
      "\"basis\":[[1,0],[0,1]],\"basis_operands\":[2,3],"
      "\"target_unitary\":[[1,0],[0,1]],\"phase_shift_rad\":0}]}",
      "cannot specify both basis and basis_operands");
  expect_rejection(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"literal_matrix\",\"index\":0,\"matrix\":[[0,0],[0,0]]},"
      "{\"op\":\"literal_matrix\",\"index\":1,\"matrix\":[[0,1],[1,0]]},"
      "{\"op\":\"apply_matrix\",\"index\":2,\"operator\":0,\"vector\":[1,0]},"
      "{\"op\":\"gate_fidelity\",\"index\":3,\"static_hamiltonian_operand\":0,"
      "\"drive_operand\":1,\"drive_samples\":[0,0],\"time_points\":[0,1],"
      "\"basis\":[],\"basis_operands\":[2],"
      "\"target_unitary\":[[1,0],[0,1]],\"phase_shift_rad\":0}]}",
      "requires two basis kets");
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: test_static_operations <p2_static.json>\n";
    return 2;
  }
  try {
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("cannot open static fixtures");
    std::ostringstream buffer;
    buffer << input.rdbuf();
    suqu::Json fixture = suqu::parse_json(buffer.str());
    test_fixture(fixture);
    test_rectangular_matmul();
    test_operator_invariants();
    test_vectors_and_truncation();
    test_rejections();
    test_frame_operations();
    test_frame_rejections();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "All static-operation tests passed\n";
  return 0;
}
