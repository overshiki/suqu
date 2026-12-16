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

void expect_rejection(const std::string& json, const std::string& expected_error) {
  try {
    auto program = suqu::parse_json(json);
    (void)suqu::execute_program(program);
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(expected_error) != std::string::npos,
            "expected error containing '" + expected_error + "', got '" + error.what() + "'");
    std::cout << "PASS rejection: " << expected_error << '\n';
    return;
  }
  throw std::runtime_error("expected invalid program to be rejected: " + expected_error);
}

void test_store_result() {
  auto program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"diagonalize\",\"index\":0,\"matrix\":[[2,1],[1,0]]},"
      "{\"op\":\"store_result\",\"index\":1,\"label\":\"spectrum\","
      "\"operand\":0},"
      "{\"op\":\"store_result\",\"index\":2,\"label\":\"quoted \\\"label\\\"\\n\","
      "\"operand\":1}]}");
  auto values = suqu::execute_program(program);
  require(values.size() == 3, "store_result must occupy an operation slot");
  const auto& first = std::get<suqu::Spectrum>(values[0]);
  const auto& second = std::get<suqu::Spectrum>(values[1]);
  const auto& third = std::get<suqu::Spectrum>(values[2]);
  require(first.eigenvalues == second.eigenvalues && first.eigenvalues == third.eigenvalues,
          "store_result did not preserve spectrum values");
  require(first.eigenvectors == second.eigenvectors && first.eigenvectors == third.eigenvectors,
          "store_result did not preserve eigenvectors");
  std::ostringstream output;
  suqu::emit_results(output, program, values);
  auto results = suqu::parse_json(output.str());
  require(results.as_object().size() == 2, "expected exactly two stored labels");
  require(results["spectrum"]["eigenvalues"].as_array().size() == 2,
          "stored spectrum has wrong eigenvalue count");
  require(results["quoted \"label\"\n"]["eigenvalues"].as_array().size() == 2,
          "escaped result label did not survive JSON round trip");
  std::cout << "PASS store_result slots, spectra, and escaped JSON labels\n";
}

void test_matrix_result_serialization() {
  suqu::Matrix matrix(1, 2);
  matrix(0, 0) = suqu::Complex(2.5, 0.0);
  matrix(0, 1) = suqu::Complex(-0.25, 0.5);
  std::ostringstream output;
  suqu::print_matrix(output, matrix);
  auto decoded = suqu::matrix_from_json(suqu::parse_json(output.str()));
  require(decoded == matrix, "complex matrix result did not round trip");
  std::cout << "PASS complex matrix result serialization\n";
}

void test_spectrum_analysis() {
  auto program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"diagonalize\",\"index\":0,\"matrix\":[[0,0,0],[0,6.283185307179586,0],[0,0,10]]},"
      "{\"op\":\"analyze_spectrum\",\"index\":1,\"spectrum\":0},"
      "{\"op\":\"store_result\",\"index\":2,\"label\":\"analysis\",\"operand\":1}]}");
  auto values = suqu::execute_program(program);
  const auto& analysis = std::get<suqu::Analysis>(values[1]);
  require(std::abs(analysis.relative_eigenvalues(0)) < 1e-14, "relative ground level");
  require(std::abs(analysis.f01_ghz - 1.0) < 1e-12, "f01 conversion");
  require(std::abs(analysis.anharmonicity_ghz - (10.0 / 6.283185307179586 - 2.0)) < 1e-12,
          "anharmonicity conversion");
  std::ostringstream output;
  suqu::emit_results(output, program, values);
  auto results = suqu::parse_json(output.str());
  require(results["analysis"]["kind"].as_string() == "analysis", "analysis kind");
  require(results["analysis"]["eigenvectors"].as_array().size() == 3, "analysis eigenvectors");
  std::cout << "PASS analyze_spectrum levels, GHz conversion, and eigenstates\n";

  auto operand_program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"scale\",\"index\":1,\"operand\":0,\"factor\":2},"
      "{\"op\":\"diagonalize_operand\",\"index\":2,\"matrix\":1}]}");
  auto operand_values = suqu::execute_program(operand_program);
  const auto& spectrum = std::get<suqu::Spectrum>(operand_values[2]);
  require(spectrum.eigenvalues.size() == 2 && spectrum.eigenvalues(0) == 2.0,
          "diagonalize_operand must use referenced matrix");
  std::cout << "PASS diagonalize_operand references earlier matrix\n";

  // expectation: <psi|O|psi> for a ket and <psi(t)|O|psi(t)> for an evolution.
  auto exp_program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"evolve\",\"index\":0,"
      "\"static_hamiltonian\":[[0,0],[0,1]],"
      "\"drive_operators\":[],\"drive_samples\":[],"
      "\"time_points\":[0,1],\"initial_state\":[1,0]},"
      "{\"op\":\"literal_matrix\",\"index\":1,\"matrix\":[[1,0],[0,-1]]},"
      "{\"op\":\"expectation\",\"index\":2,\"state\":0,\"operator\":1},"
      "{\"op\":\"store_result\",\"index\":3,\"label\":\"sz\",\"operand\":2}]}");
  auto exp_values = suqu::execute_program(exp_program);
  const auto& sz_series = std::get<suqu::Vector>(exp_values[2]);
  require(sz_series.size() == 2, "expectation over evolution returns per-time values");
  require(std::abs(sz_series(0) - 1.0) < 1e-12 && std::abs(sz_series(1) - 1.0) < 1e-9,
          "expectation sigma_z for ground-state initial condition");
  std::cout << "PASS expectation on evolution returns per-time observable values\n";

  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"evolve\",\"index\":0,"
      "\"static_hamiltonian\":[[0,0],[0,1]],\"drive_operators\":[],\"drive_samples\":[],"
      "\"time_points\":[0,1],\"initial_state\":[1,0]},"
      "{\"op\":\"expectation\",\"index\":1,\"state\":0,\"operator\":0}]}",
      "matrix operand");

  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"diagonalize_operand\",\"index\":1,\"matrix\":0},"
      "{\"op\":\"analyze_spectrum\",\"index\":2,\"spectrum\":0}]}",
      "spectrum operand");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"diagonalize\",\"index\":0,\"matrix\":[[0,0],[0,1]]},"
      "{\"op\":\"analyze_spectrum\",\"index\":1,\"spectrum\":0}]}",
      "at least three");
}

void test_program_validation() {
  expect_rejection("{\"version\":2,\"operations\":[]}", "unsupported IR version");
  expect_rejection("{\"version\":1.5,\"operations\":[]}", "nonnegative integer");
  expect_rejection("{\"operations\":[]}", "missing key");
  expect_rejection("{\"version\":1}", "missing key");
  expect_rejection("{\"version\":1,\"operations\":{}}", "expected array");
  expect_rejection("{\"version\":1,\"operations\":[1]}", "operation must be an object");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":1,\"nlevel\":[2]}]}",
      "array position");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0.5,\"nlevel\":[2]}]}",
      "nonnegative integer");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"nlevel\":[2]}]}",
      "missing key");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"store_result\",\"index\":1,\"label\":\"bad\",\"operand\":1}]}",
      "earlier slot");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"store_result\",\"index\":1,\"label\":\"bad\",\"operand\":0.5}]}",
      "nonnegative integer");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"store_result\",\"index\":1,\"label\":\"duplicate\",\"operand\":0},"
      "{\"op\":\"store_result\",\"index\":2,\"label\":\"duplicate\",\"operand\":0}]}",
      "duplicate store_result label");
  expect_rejection(
      "{\"version\":1,\"operations\":[{\"op\":\"identity\",\"index\":0,\"nlevel\":[2]},"
      "{\"op\":\"store_result\",\"index\":1,\"label\":2,\"operand\":0}]}",
      "expected string");
  auto empty_program = suqu::parse_json("{\"version\":1,\"operations\":[]}");
  auto empty_values = suqu::execute_program(empty_program);
  require(empty_values.empty(), "empty IR program should produce no slots");
  std::ostringstream empty_output;
  suqu::emit_results(empty_output, empty_program, empty_values);
  require(empty_output.str() == "{}\n", "empty IR program should emit an empty result object");
  std::cout << "PASS empty IR program emits empty results\n";
}

void test_json_number_edge_cases() {
  auto parsed = suqu::parse_json("[4.940656458412465e-324, -1.5e-310, 0.0]");
  const auto& arr = parsed.as_array();
  require(arr.size() == 3, "expected three numbers");
  require(arr[0].as_number() > 0.0 && arr[0].as_number() < 1e-320,
          "positive subnormal must parse without out_of_range");
  require(arr[1].as_number() < 0.0 && arr[1].as_number() > -1e-309,
          "negative subnormal must parse without out_of_range");

  auto expect_parse_failure = [](const std::string& json) {
    try {
      (void)suqu::parse_json(json);
    } catch (const std::exception&) {
      return;
    }
    throw std::runtime_error("expected JSON number rejection: " + json);
  };
  expect_parse_failure("1e309");
  expect_parse_failure("-1e309");
  expect_parse_failure("1e");
  expect_parse_failure("+1.0");
  std::cout << "PASS JSON subnormal acceptance and overflow/syntax rejection\n";
}

} // namespace

int main() {
  try {
    test_store_result();
    test_matrix_result_serialization();
    test_spectrum_analysis();
    test_program_validation();
    test_json_number_edge_cases();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "All program and store_result tests passed\n";
  return 0;
}
