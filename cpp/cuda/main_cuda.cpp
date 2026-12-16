#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

#include "engine_cuda.hpp"
#include "json.hpp"

namespace {

constexpr std::uint32_t kMaxFrameBytes = 1u << 30;  // 1 GiB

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
        "       suqu_engine_cuda --serve [--backend=cuda|cpu] [--max-batch N] [--stats]\n"
        "       suqu_engine_cuda --capabilities\n"
        "       suqu_engine_cuda --version\n"
        "       suqu_engine_cuda --help\n";
}

bool read_exact(std::istream& in, char* data, std::size_t count) {
  in.read(data, static_cast<std::streamsize>(count));
  return static_cast<std::size_t>(in.gcount()) == count;
}

bool read_frame(std::istream& in, std::string& payload) {
  unsigned char header[4];
  in.read(reinterpret_cast<char*>(header), 4);
  const std::streamsize got = in.gcount();
  if (got == 0 && in.eof()) return false;
  if (got != 4) throw std::runtime_error("truncated frame header on stdin");
  const std::uint32_t length = static_cast<std::uint32_t>(header[0]) |
                               (static_cast<std::uint32_t>(header[1]) << 8) |
                               (static_cast<std::uint32_t>(header[2]) << 16) |
                               (static_cast<std::uint32_t>(header[3]) << 24);
  if (length == 0 || length > kMaxFrameBytes) {
    throw std::runtime_error("invalid frame length on stdin");
  }
  payload.resize(length);
  if (!read_exact(in, payload.data(), length)) {
    throw std::runtime_error("truncated frame payload on stdin");
  }
  return true;
}

void write_frame(std::ostream& out, const std::string& payload) {
  const std::uint32_t length = static_cast<std::uint32_t>(payload.size());
  const unsigned char header[4] = {
      static_cast<unsigned char>(length & 0xffu),
      static_cast<unsigned char>((length >> 8) & 0xffu),
      static_cast<unsigned char>((length >> 16) & 0xffu),
      static_cast<unsigned char>((length >> 24) & 0xffu),
  };
  out.write(reinterpret_cast<const char*>(header), 4);
  out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  out.flush();
  if (!out) throw std::runtime_error("failed to write response frame");
}

int parse_positive_int(std::string_view text, const char* option) {
  try {
    std::size_t consumed = 0;
    const int value = std::stoi(std::string(text), &consumed);
    if (consumed != text.size() || value < 1) throw std::invalid_argument("range");
    return value;
  } catch (const std::exception&) {
    throw std::runtime_error(std::string("invalid value for ") + option + " (expected positive integer)");
  }
}

int serve(suqu::cuda::Backend default_backend, bool stats) {
  std::string payload;
  while (read_frame(std::cin, payload)) {
    std::string id;
    bool shutdown = false;
    std::ostringstream response;
    try {
      auto request = suqu::parse_json(payload);
      if (!request.is_object()) throw std::runtime_error("request must be a JSON object");
      const auto& fields = request.as_object();
      if (fields.count("id") > 0 && !request["id"].is_null()) {
        id = request["id"].as_string();
      }
      const suqu::Json* op_field = nullptr;
      if (fields.count("op") > 0) op_field = &request["op"];
      else if (fields.count("command") > 0) op_field = &request["command"];
      if (op_field != nullptr && op_field->is_string() && op_field->as_string() == "shutdown") {
        shutdown = true;
      }

      if (fields.count("max_batch") > 0 && !request["max_batch"].is_null()) {
        const auto& mb = request["max_batch"];
        if (!mb.is_number() || mb.as_number() < 1 || mb.as_number() != std::floor(mb.as_number())) {
          throw std::runtime_error("max_batch must be a positive integer");
        }
        suqu::cuda::set_max_batch_override(static_cast<int>(mb.as_number()));
      }
      suqu::cuda::Backend backend = default_backend;
      if (fields.count("backend") > 0 && request["backend"].is_string()) {
        const auto& b = request["backend"].as_string();
        if (b == "cpu") backend = suqu::cuda::Backend::Cpu;
        else if (b == "cuda") backend = suqu::cuda::Backend::Cuda;
        else throw std::runtime_error("unknown backend (expected cuda or cpu)");
      }

      if (shutdown) {
        response << "{\"id\":";
        suqu::print_json_string(response, id);
        response << ",\"ok\":true,\"result\":{\"status\":\"shutdown\"}}";
      } else {
        const suqu::Json* program = &request;
        if (fields.count("program") > 0) program = &request["program"];
        if (program->as_object().count("operations") == 0 &&
            program->as_object().count("programs") == 0) {
          throw std::runtime_error("request requires a 'program' object");
        }
        std::ostringstream result;
        suqu::cuda::execute_to_json(*program, backend, result);
        response << "{\"id\":";
        suqu::print_json_string(response, id);
        response << ",\"ok\":true,\"result\":" << result.str() << '}';
      }
    } catch (const std::exception& error) {
      response.str("");
      response.clear();
      response << "{\"id\":";
      suqu::print_json_string(response, id);
      response << ",\"ok\":false,\"error\":";
      suqu::print_json_string(response, error.what());
      response << '}';
    }
    write_frame(std::cout, response.str());
    if (stats) std::cerr << "suqu_engine_cuda: " << suqu::cuda::last_run_summary() << "\n";
    if (shutdown) {
      suqu::cuda::clear_device_pool();
      return 0;
    }
  }
  suqu::cuda::clear_device_pool();
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  suqu::cuda::Backend backend = suqu::cuda::Backend::Cuda;
  bool stats = false;
  bool serve_mode = false;
  bool capabilities_mode = false;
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
    if (arg == "--capabilities") {
      capabilities_mode = true;
      continue;
    }
    if (arg == "--serve") {
      serve_mode = true;
      continue;
    }
    if (arg == "--stats") {
      stats = true;
      continue;
    }
    if (arg == "--max-batch") {
      if (i + 1 >= argc) {
        std::cerr << "error: --max-batch requires a positive integer\n";
        return 2;
      }
      suqu::cuda::set_max_batch_override(parse_positive_int(argv[++i], "--max-batch"));
      continue;
    }
    if (arg.substr(0, 12) == "--max-batch=") {
      suqu::cuda::set_max_batch_override(parse_positive_int(arg.substr(12), "--max-batch"));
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

  try {
    if (capabilities_mode) {
      if (serve_mode || ir_path != nullptr) {
        std::cerr << "error: --capabilities cannot be combined with --serve or an input file\n";
        return 2;
      }
      std::cout << suqu::cuda::capabilities_json();
      return 0;
    }
    if (serve_mode) {
      if (ir_path != nullptr) {
        std::cerr << "error: --serve reads requests from stdin and takes no input file\n";
        return 2;
      }
      return serve(backend, stats);
    }
    if (ir_path == nullptr) {
      print_usage(std::cerr);
      return 2;
    }
    auto program = suqu::parse_json(read_file(ir_path));
    std::ostringstream result;
    suqu::cuda::execute_to_json(program, backend, result);
    std::cout << result.str() << '\n';
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("failed to write results");
    if (stats) std::cerr << "suqu_engine_cuda: " << suqu::cuda::last_run_summary() << "\n";
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
