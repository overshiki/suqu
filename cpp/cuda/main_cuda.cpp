#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

#include "engine_cuda.hpp"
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

void print_usage(std::ostream& os) {
  os << "Usage: suqu_engine_cuda [--backend=cuda|cpu] [--stats] <ir.json>\n"
        "       suqu_engine_cuda --version\n"
        "       suqu_engine_cuda --help\n";
}

} // namespace

int main(int argc, char** argv) {
  suqu::cuda::Backend backend = suqu::cuda::Backend::Cuda;
  bool stats = false;
  const char* ir_path = nullptr;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--version" || arg == "-v") {
      std::cout << "suqu_engine_cuda 1\n";
      return 0;
    }
    if (arg == "--help" || arg == "-h") {
      print_usage(std::cout);
      return 0;
    }
    if (arg == "--stats") {
      stats = true;
      continue;
    }
    if (arg == "--backend=cuda") {
      backend = suqu::cuda::Backend::Cuda;
      continue;
    }
    if (arg == "--backend=cpu") {
      backend = suqu::cuda::Backend::Cpu;
      continue;
    }
    if (arg == "--backend") {
      if (i + 1 >= argc) {
        std::cerr << "error: --backend requires cuda or cpu\n";
        return 2;
      }
      std::string_view value(argv[++i]);
      if (value == "cuda") backend = suqu::cuda::Backend::Cuda;
      else if (value == "cpu") backend = suqu::cuda::Backend::Cpu;
      else {
        std::cerr << "error: unknown backend '" << value << "' (expected cuda or cpu)\n";
        return 2;
      }
      continue;
    }
    if (!arg.empty() && arg.front() == '-') {
      std::cerr << "error: unknown option: " << arg << "\n";
      print_usage(std::cerr);
      return 2;
    }
    if (ir_path != nullptr) {
      print_usage(std::cerr);
      return 2;
    }
    ir_path = argv[i];
  }

  if (ir_path == nullptr) {
    print_usage(std::cerr);
    return 2;
  }

  try {
    auto program = suqu::parse_json(read_file(ir_path));
    auto values = suqu::cuda::execute_program(program, backend);
    suqu::emit_results(std::cout, program, values);
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("failed to write results");
    if (stats) std::cerr << "suqu_engine_cuda: " << suqu::cuda::last_run_summary() << "\n";
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
