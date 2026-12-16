#pragma once

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace suqu {

struct Json;

struct JsonNull {};
struct JsonTrue {};
struct JsonFalse {};
using JsonArray = std::vector<Json>;
using JsonObject = std::map<std::string, Json>;

struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  JsonArray array;
  JsonObject object;

  Json() = default;
  explicit Json(bool b) : type(Type::Bool), boolean(b) {}
  explicit Json(double n) : type(Type::Number), number(n) {}
  explicit Json(std::string s) : type(Type::String), string(std::move(s)) {}
  explicit Json(JsonArray a) : type(Type::Array), array(std::move(a)) {}
  explicit Json(JsonObject o) : type(Type::Object), object(std::move(o)) {}

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  bool as_bool() const {
    if (!is_bool()) throw std::runtime_error("expected bool");
    return boolean;
  }
  double as_number() const {
    if (!is_number()) throw std::runtime_error("expected number");
    return number;
  }
  const std::string& as_string() const {
    if (!is_string()) throw std::runtime_error("expected string");
    return string;
  }
  const JsonArray& as_array() const {
    if (!is_array()) throw std::runtime_error("expected array");
    return array;
  }
  const JsonObject& as_object() const {
    if (!is_object()) throw std::runtime_error("expected object");
    return object;
  }

  const Json& operator[](const std::string& key) const {
    const auto& o = as_object();
    auto it = o.find(key);
    if (it == o.end()) throw std::runtime_error("missing key: " + key);
    return it->second;
  }
  const Json& operator[](std::size_t idx) const {
    const auto& a = as_array();
    if (idx >= a.size()) throw std::runtime_error("array index out of range");
    return a[idx];
  }
};

class JsonParser {
  std::string_view src_;
  std::size_t pos_ = 0;

 public:
  explicit JsonParser(std::string_view src) : src_(src) {}

  Json parse() {
    skip_ws();
    Json value = parse_value();
    skip_ws();
    if (pos_ != src_.size()) throw std::runtime_error("trailing data in JSON");
    return value;
  }

 private:
  void skip_ws() {
    while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
  }

  char peek() const {
    if (pos_ >= src_.size()) throw std::runtime_error("unexpected end of JSON");
    return src_[pos_];
  }

  char consume() {
    char c = peek();
    ++pos_;
    return c;
  }

  Json parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') return parse_string();
    if (c == 't') return parse_literal("true", true);
    if (c == 'f') return parse_literal("false", false);
    if (c == 'n') return parse_null();
    return parse_number();
  }

  Json parse_object() {
    consume(); // '{'
    JsonObject obj;
    skip_ws();
    if (peek() == '}') {
      consume();
      return Json(std::move(obj));
    }
    while (true) {
      skip_ws();
      Json key_json = parse_string();
      std::string key = std::move(key_json.string);
      skip_ws();
      if (consume() != ':') throw std::runtime_error("expected ':' in object");
      skip_ws();
      Json value = parse_value();
      obj.emplace(std::move(key), std::move(value));
      skip_ws();
      char c = consume();
      if (c == '}') break;
      if (c != ',') throw std::runtime_error("expected ',' or '}' in object");
    }
    return Json(std::move(obj));
  }

  Json parse_array() {
    consume(); // '['
    JsonArray arr;
    skip_ws();
    if (peek() == ']') {
      consume();
      return Json(std::move(arr));
    }
    while (true) {
      skip_ws();
      arr.push_back(parse_value());
      skip_ws();
      char c = consume();
      if (c == ']') break;
      if (c != ',') throw std::runtime_error("expected ',' or ']' in array");
    }
    return Json(std::move(arr));
  }

  Json parse_string() {
    if (consume() != '"') throw std::runtime_error("expected string");
    std::string s;
    while (true) {
      char c = consume();
      if (c == '"') break;
      if (c == '\\') {
        char esc = consume();
        switch (esc) {
          case '"': s.push_back('"'); break;
          case '\\': s.push_back('\\'); break;
          case '/': s.push_back('/'); break;
          case 'b': s.push_back('\b'); break;
          case 'f': s.push_back('\f'); break;
          case 'n': s.push_back('\n'); break;
          case 'r': s.push_back('\r'); break;
          case 't': s.push_back('\t'); break;
          default: s.push_back(esc); break;
        }
      } else {
        s.push_back(c);
      }
    }
    return Json(std::move(s));
  }

  Json parse_literal(std::string_view lit, bool value) {
    if (src_.substr(pos_, lit.size()) != lit) throw std::runtime_error("invalid literal");
    pos_ += lit.size();
    return Json(value);
  }

  Json parse_null() {
    if (src_.substr(pos_, 4) != "null") throw std::runtime_error("invalid null");
    pos_ += 4;
    return Json();
  }

  Json parse_number() {
    std::size_t start = pos_;
    if (peek() == '-' || peek() == '+') consume();
    while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }
    std::string token(src_.substr(start, pos_ - start));
    // std::stod throws std::out_of_range on IEEE-754 subnormals (e.g. 5e-324
    // from long Gaussian tails) because strtod sets ERANGE. Accept finite
    // subnormals via strtod directly and reject only overflow or bad syntax.
    if (token.empty() || token == "-" || token == "+" || token.front() == '+') {
      throw std::runtime_error("invalid JSON number");
    }
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size()) {
      throw std::runtime_error("invalid JSON number");
    }
    if (!std::isfinite(value)) {
      throw std::runtime_error("JSON number out of range");
    }
    return Json(value);
  }
};

inline Json parse_json(std::string_view src) {
  JsonParser parser(src);
  return parser.parse();
}

} // namespace suqu
