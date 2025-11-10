// exx_input.hpp
#pragma once
#include <array>
#include <fstream>
#include <sstream>
#include <cctype>
#include <stdexcept>
#include <optional>
#include <unordered_map>
#include "bkt/common.hpp"

namespace bkt {

struct Config {
  // system configuration
  int nthread = 1;

  // scalars
  std::string prefix = "";
  std::string carrier_type = "full";   // "elec", "hole", "full"
  bool noncolin = false;

  double screening_parameter = 0.0;
  bool use_saveKexx = false;
  bool debug = false;
  std::string algo = "reduced_fft";    // "reduced_fft" | "reduced_comm"
  // FFTgrid
  std::array<size_t,3> FFTgrid{0,0,0};

  // QE-style celldm(1) in Bohr
  double celldm1 = 0.0;

  // 3x3 lattice (always stored in Bohr here)
  std::array<std::array<double,3>,3> avec{{ {0,0,0}, {0,0,0}, {0,0,0} }};

  // nk x 3 k-points in crystal (fractional) coordinates
  // Note, we don't know the "nk" beforehand, so we use dynamic array vector and resize later after we read "nk"
  size_t nk = 0; // number of k-points
  size_t nbnd = 0; // number of bands (not read from input, but may be set later)
  std::vector<std::array<double,3>> kpts_crys; 
};

namespace helper {

// --- small utils ---
inline std::string ltrim(std::string s) {
  size_t i = 0; while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  return s.substr(i);
}
inline std::string rtrim(std::string s) {
  size_t i = s.size(); while (i > 0 && std::isspace(static_cast<unsigned char>(s[i-1]))) --i;
  s.resize(i); return s;
}
inline std::string trim(std::string s) { return rtrim(ltrim(std::move(s))); }

inline void to_lower(std::string& s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

// Remove comments starting with '#'
inline void strip_comment(std::string& s) {
  auto p = s.find('#');
  if (p != std::string::npos) s.erase(p);
}

// key=value splitter (first '=' wins)
inline std::optional<std::pair<std::string,std::string>> split_kv(std::string line) {
  auto eq = line.find('=');
  if (eq == std::string::npos) return std::nullopt;
  auto k = trim(line.substr(0, eq));
  auto v = trim(line.substr(eq + 1));
  if (k.empty()) return std::nullopt;
  return std::make_pair(k, v);
}

inline bool parse_bool(std::string v) {
  to_lower(v);
  if (v == "true" || v == "t" || v == "1" || v == ".true.") return true;
  if (v == "false" || v == "f" || v == "0" || v == ".false.") return false;
  throw std::runtime_error("Invalid bool: " + v);
}

inline std::string parse_string(std::string v) {
  v = trim(std::move(v));
  if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') ||
                        (v.front() == '\'' && v.back() == '\''))) {
    return v.substr(1, v.size() - 2);
  }
  return v;
}

inline int parse_int(const std::string& v) {
  return std::stoi(v);
}

inline int parse_size_t(const std::string& v) {
  return static_cast<std::size_t>(std::stoull(v));
}

inline double parse_double(const std::string& v) {
  return std::stod(v);
}

inline void read_cell_parameters(Config& cfg, const std::string& unit_token, std::ifstream& fin, int& line_no, std::string& line) {
  std::string unit = unit_token; // could be empty or "alat"/"bohr"/"ang"
  to_lower(unit);

  // Default: if empty, treat like "bohr" (common inmany codes)
  if (unit.empty()) unit = "bohr";

  std::array<std::array<double,3>,3> _avec_inp{};
  for (int r = 0; r < 3; ++r) {
    if (!std::getline(fin, line))
      throw std::runtime_error("Unexpected EOF while reading CELL_PARAMETERS rows");
    ++line_no;
    strip_comment(line);
    line = trim(line);
    if (line.empty())
      throw std::runtime_error("Empty line inside CELL_PARAMETERS at line " + std::to_string(line_no));

    std::istringstream iss(line);
    double x, y, z;
    if (!(iss >> x >> y >> z))
      throw std::runtime_error("Failed to parse 3 numbers at line " + std::to_string(line_no));
    _avec_inp[r] = {x, y, z};
  }

  // Unit conversion to Bohr
  if (unit == "bohr") {
    cfg.avec = _avec_inp;
  } else if (unit == "ang" || unit == "angstrom" || unit == "angs") {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        cfg.avec[r][c] = _avec_inp[r][c] * bkt::phys::ANG2BOHR;
  } else if (unit == "alat") {
    if (cfg.celldm1 <= 0.0)
      throw std::runtime_error("CELL_PARAMETERS alat given but celldm(1) not set or <= 0.");
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        cfg.avec[r][c] = _avec_inp[r][c] * cfg.celldm1;
  } else {
    throw std::runtime_error("Unknown CELL_PARAMETERS unit: " + unit_token);
  }
}
                                                                                                           
inline void read_k_points(Config& cfg, const std::string& unit_token, std::ifstream& fin, int& line_no, std::string& line) {
  std::string unit = unit_token; // could be empty or "crystal"/"cartesian". currently only "crystal" is supported
  to_lower(unit);

  // Default: if empty, treat like "bohr" (common inmany codes)
  if (unit.empty()) unit = "crystal";

  if (!std::getline(fin, line))
    throw std::runtime_error("K_POINTS block found but nk not set or zero before it.");
  ++line_no;
  strip_comment(line);
  line = trim(line);
  if (line.empty())
    throw std::runtime_error("Empty line inside K_POINTS at line " + std::to_string(line_no));

  cfg.nk = parse_int(line);
  if (cfg.nk <= 0)
    throw std::runtime_error("Invalid number of k-points nk: " + std::to_string(cfg.nk));
  cfg.kpts_crys.resize(cfg.nk);
  
  // now read the list of k-points
  for (size_t ik = 0; ik < cfg.nk; ++ik) {
    if (!std::getline(fin, line))
      throw std::runtime_error("Unexpected EOF while reading K_POINTS rows");
    ++line_no;
    strip_comment(line);
    line = trim(line);
    if (line.empty())
      throw std::runtime_error("Empty line inside K_POINTS at line " + std::to_string(line_no));

    std::istringstream iss(line);
    double kx, ky, kz;
    if (!(iss >> kx >> ky >> kz) || !(iss >> std::ws).eof()) {
    throw std::runtime_error("Expected exactly 3 numbers at line " + std::to_string(line_no) + " within K_POINTS block.");
    }
    cfg.kpts_crys[ik] = {kx, ky, kz};
  }
} 

inline void set_scalar(Config& cfg, const std::string& key, const std::string& val) {
  std::string k = key; to_lower(k);

  if (k == "prefix")                cfg.prefix = parse_string(val);
  else if (k == "carrier_type")     cfg.carrier_type = parse_string(val);
  else if (k == "noncolin")         cfg.noncolin = parse_bool(val);
  else if (k == "nr1")              cfg.FFTgrid[0] = parse_size_t(val);
  else if (k == "nr2")              cfg.FFTgrid[1] = parse_size_t(val);
  else if (k == "nr3")              cfg.FFTgrid[2] = parse_size_t(val);
  else if (k == "screening_parameter") cfg.screening_parameter = parse_double(val);
  else if (k == "use_savekexx")     cfg.use_saveKexx = parse_bool(val);
  else if (k == "debug")            cfg.debug = parse_bool(val);
  else if (k == "algo")             cfg.algo = parse_string(val);
  else if (k == "celldm(1)")        cfg.celldm1 = parse_double(val);
  else if (k == "nk")               cfg.nk = parse_size_t(val);
  else if (k == "nbnd")             cfg.nbnd = parse_size_t(val);
  else {
    // Ignore unknown keys quietly (or throw if you prefer)
    // throw std::runtime_error("Unknown key: " + key);
  }
}
} // namespace helper

// --- main parser ---
inline Config parse_input(const std::string& filename) {
  using namespace helper;

  std::ifstream fin(filename);
  if (!fin) throw std::runtime_error("Cannot open input file: " + filename);

  Config cfg;

  std::string line;
  int line_no = 0;

  while (std::getline(fin, line)) {
    ++line_no;
    strip_comment(line);
    line = trim(line);
    if (line.empty()) continue;

    // Block: CELL_PARAMETERS [unit]
    {
      const std::string tag = "CELL_PARAMETERS";
      if (line.size() >= tag.size() && line.compare(0, tag.size(), tag) == 0) {
        // Extract unit token after the tag (if any)
        std::string unit = trim(line.substr(tag.size()));
        // rest may be empty or something like "alat" | "bohr" | "ang"
        read_cell_parameters(cfg, unit, fin, line_no, line);
        continue;
      }
    }

    // Block: K_POINTS [unit]
    {
      const std::string tag = "K_POINTS";
      if (line.size() >= tag.size() && line.compare(0, tag.size(), tag) == 0) {
        // Extract unit token after the tag (if any)
        std::string unit = trim(line.substr(tag.size()));
        // rest may be empty or something like "crystal" | "cartesian"
        read_k_points(cfg, unit, fin, line_no, line);
        continue;
      }
    }

    // key=value assignment
    if (auto kv = split_kv(line)) {
      set_scalar(cfg, kv->first, kv->second);
      continue;
    }

    // If we reach here, it's an unrecognized non-empty line.
    // You can ignore or raise error; here we ignore to be forgiving.
  }

  // Quick sanity; if any of cfg.FFTgrid is non-positive, throw 
  if (cfg.FFTgrid[0] <= 0 || cfg.FFTgrid[1] <= 0 || cfg.FFTgrid[2] <= 0)
    throw std::runtime_error("FFT grid (nr1,nr2,nr3) must be set to positive integers.");
  if (cfg.nbnd == 0)
    throw std::runtime_error("Number of bands nbnd must be set and > 0.");

  return cfg;
}

} // namespace bkt
