// suqu_engine executable: reads one IR JSON document and writes result JSON.
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

#include "engine.hpp"
#include "json.hpp"

// suqu_engine CLI: read one IR JSON file, execute it, write results to stdout.
// Exit codes: 0 success, 1 runtime/input error, 2 usage error.  The engine is
// stateless and has no configuration flags beyond --version.
namespace {

// Read the whole file into a string; I/O failure is a runtime error.
std::string read_file(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error(std::string("cannot open ") + path);
  std::ostringstream buffer;
  buffer << input.rdbuf();
  if (input.bad()) throw std::runtime_error(std::string("failed while reading ") + path);
  return buffer.str();
}

} // namespace

// Entry point: parse JSON, execute IR, emit JSON, report errors on stderr.
int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: suqu_engine <ir.json>\n       suqu_engine --version\n";
    return 2;
  }
  if (std::string_view(argv[1]) == "--version" || std::string_view(argv[1]) == "-v") {
    std::cout << "suqu_engine 1\n";
    return 0;
  }

  try {
    auto program = suqu::parse_json(read_file(argv[1]));
    auto values = suqu::execute_program(program);
    suqu::emit_results(std::cout, program, values);
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("failed to write results");
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
