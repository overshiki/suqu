#include <chrono>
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

// The sparse operator path must keep a three-mode (1331-dim workspace) coupling
// computation well under the dense cost. Dense 1331^2 matmuls were ~2 s each;
// the sparse path must complete the full Hamiltonian + eigensolver quickly.
void test_three_mode_coupling_performance() {
  // Build a minimal program: two phase operators on [11,10,11], power 8, then
  // truncate + diagonalize. This exercises the sparse matmul hot path.
  auto program = suqu::parse_json(
      "{\"version\":1,\"operations\":["
      "{\"op\":\"build_operator\",\"kind\":\"phase\",\"nlevel\":[11,10,11],\"qubit_index\":0,\"index\":0},"
      "{\"op\":\"scale\",\"operand\":0,\"factor\":0.4,\"index\":1},"
      "{\"op\":\"matmul\",\"operands\":[1,1],\"index\":2},"
      "{\"op\":\"matmul\",\"operands\":[2,2],\"index\":3},"
      "{\"op\":\"matmul\",\"operands\":[3,3],\"index\":4},"
      "{\"op\":\"truncate\",\"operand\":4,\"old_nlevel\":[11,10,11],\"new_nlevel\":[3,2,3],\"index\":5},"
      "{\"op\":\"diagonalize_operand\",\"index\":6,\"matrix\":5},"
      "{\"op\":\"store_result\",\"label\":\"s\",\"operand\":6,\"index\":7}]}");
  auto start = std::chrono::steady_clock::now();
  auto values = suqu::execute_program(program);
  auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  require(std::holds_alternative<suqu::Spectrum>(values[6]), "expected spectrum");
  // Generous bound: the dense path was ~10^2 s; sparse must be < 30 s (typical ~1 s).
  // This catches accidental regression to dense operator arithmetic.
  require(elapsed < 30.0, "three-mode sparse computation too slow: " + std::to_string(elapsed) + "s");
  std::cout << "PASS three-mode coupling performance: " << elapsed << "s (< 30s bound)\n";
}

} // namespace

int main() {
  try {
    test_three_mode_coupling_performance();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "All performance tests passed\n";
  return 0;
}
