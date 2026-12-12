#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

#include "engine.hpp"
#include "json.hpp"

namespace {

std::string read_file(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error(std::string("cannot open ") + path);
  std::ostringstream buffer;
  buffer << input.rdbuf();
  if (input.bad()) throw std::runtime_error(std::string("failed while reading ") + path);
  return buffer.str();
}

} // namespace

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
