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
  /**
   * FFTW planning effort: estimate (default), measure, patient. See
   * bkt::fft::plan_flags -- patient costs seconds to build and is only worth
   * it when the transform count is large.
   */
  std::string fft_plan = "estimate";
  /**
   * Coulomb truncation: "none" or "slab". Must match the icutv the screening
   * was computed with -- truncating v while eps^-1 came from an untruncated
   * run gives a plausible wrong answer with no symptom, so it is checked.
   */
  std::string truncation = "none";
  /**
   * Treatment of the divergent q=0 head of the direct term: "zero" (discard
   * it, the historical behaviour) or "average" (its Brillouin-zone average,
   * formalism.tex section 10). "average" needs kgrid and slab truncation.
   */
  std::string q0_head = "zero";
  /** k-grid divisions, needed only to build the mini-Brillouin zone. */
  std::array<size_t,3> kgrid{0, 0, 0};
  /**
   * Exciton centre-of-mass momentum, crystal coordinates. This is the PHYSICAL
   * Q: the conduction state sits at k and the valence state at k - Q. It must
   * be a vector of the k-grid itself. BerkeleyGW's `exciton_Q_shift` keyword
   * takes the NEGATIVE of this (BSE/inread_kernel.f90:303), so a run matching
   * `exciton_Q_shift 2 0.03125 0 0` is `exciton_Q = -0.03125 0 0` here. The
   * driver prints both to make the correspondence checkable.
   */
  std::array<double,3> exciton_Q{0.0, 0.0, 0.0};

  // scalars
  std::string prefix = "";
  std::string carrier_type = "full";   // "elec", "hole", "full"
  bool noncolin = false;
  // Spinor components per band: 2 when noncolin, else 1. Derived, not read.
  size_t npol = 1;

  double screening_parameter = 0.0;
  bool use_saveKexx = false;
  bool debug = false;
  std::string algo = "reduced_fft";    // "reduced_fft" | "reduced_comm"
  std::string calculation = "exchange_kernel";  // "exchange_kernel" (more modes later)

  // --- BSE exchange driver (calculation = "bse_exchange") ---
  // Inclusive, 1-based band ranges. Contiguous by construction: the valence
  // window runs down from the VBM and the conduction window up from the CBM.
  // Absolute indices rather than BGW-style counting from the Fermi level,
  // because BKT never reads eigenvalues and should not start.
  size_t val_bnd_min = 0, val_bnd_max = 0;
  size_t cond_bnd_min = 0, cond_bnd_max = 0;
  // Bare Coulomb cutoff in Ry for the exchange G-sum; <= 0 means no cutoff
  // (sum the whole FFT box). BerkeleyGW truncates this sum at its `ecutg`
  // (bsemat.h5: bse_header/params/ecutg), so matching it is required for a
  // meaningful comparison.
  double bare_coulomb_cutoff = 0.0;
  // Sentinel for "not set in the input; the planner decides from the job's
  // allocation". Explicit values always win. Neither knob below changes a
  // bit of the output, which is what licenses the planner to choose.
  static constexpr size_t knob_auto = size_t(-1);
  // (c,c') tile size for bse_direct: how many conduction form factors are
  // materialised at once. 0 means all of them (one tile) -- the small-cell
  // setting. The tile size must not change a bit of the output; it exists so
  // the M_cc' scratch scales with the tile rather than with nc^2.
  size_t cc_tile = knob_auto;
  // u(r) cache capacity in fields for the on-demand transform path: how many
  // real-space bands exist at once. 0 = one slot per (k, band) -- every field
  // transformed once, lazily; the small-cell setting. Minimum bounded value
  // is 2 (a form-factor build holds two fields). Like cc_tile, the value must
  // not change a bit of the output.
  size_t u_cache = knob_auto;
  // u(G) pool capacity in k-points: how many k-points of wavefunctions are
  // held in host memory at once, the rest being read from their files when a
  // pair needs them. 0 = every k-point this rank uses, read once at setup --
  // the small-cell setting. Like the two above, the value must not change a
  // bit of the output.
  size_t k_cache = knob_auto;
  // (v,c) tiling of bse_exchange. vc_tile = 0: M_vc(k, G) of every local
  // k-point is built once and kept, and the pair loop does no transforms --
  // the small-cell setting. vc_tile = n > 0: per pair, vc_store form factors
  // of k1 are held (0 = all nv*nc) while those of k2 pass through in tiles
  // of n, rebuilt as they are needed. Neither value may change a bit of the
  // output.
  size_t vc_tile  = knob_auto;
  size_t vc_store = knob_auto;
  // Stop a pair driver after each rank has computed this many pairs in this
  // run, leaving them in kd.parts / kx.parts for the run that continues.
  // 0 = no limit. For testing the restart; a run that is killed needs no
  // such help.
  size_t max_pairs = 0;
  // BerkeleyGW dielectric matrices. eps0mat holds the shifted q0 in its own
  // file; leave it empty to skip q = 0.
  /**
   * Sparse eps^-1 over FFT-box offsets, written by tools/fold_epsmat.py.
   * Used by bse_direct. The raw BerkeleyGW files below are only read by the
   * eps_check diagnostic, which inspects them in their own format.
   */
  std::string w_file       = "w.bkt.h5";
  std::string epsmat_file  = "epsmat.h5";
  std::string eps0mat_file = "eps0mat.h5";
  // What to do with the direct term's wing at q = 0.
  //   "zero" (default) -- match BerkeleyGW: drop it.
  //   "keep"           -- apply the same formula as every other q.
  // Not a matter of taste. Without Coulomb truncation the unsymmetrised wing
  // eps^-1(0,G') = eps_sym^-1(0,G') |q+G'|/|q| has a q->0 limit that is finite
  // but DIRECTION DEPENDENT, while its Brillouin-zone weight is zero. Keeping it
  // therefore imports the arbitrary direction of q0 from epsilon.inp into a
  // physical answer. With slab truncation v ~ 1/q rather than 1/q^2 and the
  // wing vanishes on its own, so this flag should stop mattering.
  std::string q0_wing = "zero";
  // FFTgrid
  std::array<size_t,3> FFTgrid{0,0,0};

  // QE-style celldm(1) in Bohr
  double celldm1 = 0.0;

  // 3x3 lattice (always stored in Bohr here)
  std::array<std::array<double,3>,3> avec{{ {0,0,0}, {0,0,0}, {0,0,0} }};

  // nk x 3 k-points in crystal (fractional) coordinates
  // Note, we don't know the "nk" beforehand, so we use dynamic array vector and resize later after we read "nk"
  /**
   * Index (0-based) of the first band actually read from the wfc files. For a
   * BSE run only the valence/conduction window is needed, and reading from
   * band 1 would mean holding -- and transforming -- every occupied state
   * below it. Derived in main.cpp, not set by the user.
   */
  size_t band_offset = 0;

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

inline std::size_t parse_size_t(const std::string& v) {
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

  std::array<std::array<double,3>,3> avec_inp{};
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
    avec_inp[r] = {x, y, z};
  }

  // Unit conversion to Bohr
  if (unit == "bohr") {
    cfg.avec = avec_inp;
  } else if (unit == "ang" || unit == "angstrom" || unit == "angs") {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        cfg.avec[r][c] = avec_inp[r][c] * bkt::phys::ANG2BOHR;
  } else if (unit == "alat") {
    if (cfg.celldm1 <= 0.0)
      throw std::runtime_error("CELL_PARAMETERS alat given but celldm(1) not set or <= 0.");
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        cfg.avec[r][c] = avec_inp[r][c] * cfg.celldm1;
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

inline bool set_band_range(Config& cfg, const std::string& key, const std::string& val) {
  std::string k = key; to_lower(k);
  size_t* lo = nullptr; size_t* hi = nullptr;
  if      (k == "val_bands")  { lo = &cfg.val_bnd_min;  hi = &cfg.val_bnd_max;  }
  else if (k == "cond_bands") { lo = &cfg.cond_bnd_min; hi = &cfg.cond_bnd_max; }
  else return false;

  std::istringstream iss(val);
  long a = 0, b = 0;
  if (!(iss >> a >> b) || !(iss >> std::ws).eof())
    throw std::runtime_error(key + " expects two integers: an inclusive 1-based range, e.g. \"" + key + " = 45 46\"");
  if (a < 1 || b < a)
    throw std::runtime_error(key + " must satisfy 1 <= min <= max, got: " + val);
  *lo = static_cast<size_t>(a); *hi = static_cast<size_t>(b);
  return true;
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
  else if (k == "calculation")      cfg.calculation = parse_string(val);
  else if (k == "bare_coulomb_cutoff") cfg.bare_coulomb_cutoff = parse_double(val);
  else if (k == "cc_tile")          cfg.cc_tile = size_t(parse_double(val));
  else if (k == "u_cache")          cfg.u_cache = size_t(parse_double(val));
  else if (k == "k_cache")          cfg.k_cache = size_t(parse_double(val));
  else if (k == "max_pairs")        cfg.max_pairs = size_t(parse_double(val));
  else if (k == "vc_tile")          cfg.vc_tile  = size_t(parse_double(val));
  else if (k == "vc_store")         cfg.vc_store = size_t(parse_double(val));
  else if (k == "truncation")       cfg.truncation  = parse_string(val);
  else if (k == "q0_head")          cfg.q0_head     = parse_string(val);
  else if (k == "exciton_q") {
    std::istringstream is(val);
    for (int j = 0; j < 3; ++j) if (!(is >> cfg.exciton_Q[size_t(j)]))
      throw std::runtime_error("exciton_Q needs three numbers, e.g. \"exciton_Q = -0.03125 0 0\"");
  }
  else if (k == "kgrid") {
    std::istringstream is(val);
    for (int j = 0; j < 3; ++j) if (!(is >> cfg.kgrid[size_t(j)]))
      throw std::runtime_error("kgrid needs three integers, e.g. \"kgrid = 6 6 1\"");
  }
  else if (k == "fft_plan")         cfg.fft_plan    = parse_string(val);
  else if (k == "w_file")           cfg.w_file      = parse_string(val);
  else if (k == "epsmat_file")      cfg.epsmat_file = parse_string(val);
  else if (k == "eps0mat_file")     cfg.eps0mat_file = parse_string(val);
  else if (k == "q0_wing")          cfg.q0_wing = parse_string(val);
  else if (k == "celldm(1)")        cfg.celldm1 = parse_double(val);
  else if (k == "nk")               cfg.nk = parse_size_t(val);
  else if (k == "nbnd")             cfg.nbnd = parse_size_t(val);
  else throw std::runtime_error("Unknown input key: " + key);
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
      if (!set_band_range(cfg, kv->first, kv->second))
        set_scalar(cfg, kv->first, kv->second);
      continue;
    }

    throw std::runtime_error("Unrecognized input line " + std::to_string(line_no) + ": " + line);
  }

  // Quick sanity; if any of cfg.FFTgrid is non-positive, throw 
  if (cfg.FFTgrid[0] <= 0 || cfg.FFTgrid[1] <= 0 || cfg.FFTgrid[2] <= 0)
    throw std::runtime_error("FFT grid (nr1,nr2,nr3) must be set to positive integers.");
  // nbnd is an input only for calculation = "exchange_kernel", which sums over
  // bands 1..nbnd. The BSE drivers derive it from val_bands/cond_bands and
  // overwrite whatever is given, so requiring it there asks for a number that
  // is then discarded.
  if (cfg.nbnd == 0 &&
      cfg.calculation != "bse_exchange" && cfg.calculation != "bse_direct")
    throw std::runtime_error("nbnd must be set and > 0 for calculation = \"" +
                             cfg.calculation + "\".");

  cfg.npol = cfg.noncolin ? 2 : 1;

  return cfg;
}

} // namespace bkt
