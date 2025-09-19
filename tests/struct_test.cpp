#include <ctime>
#include <iomanip>
#include <format>
#include <algorithm>
#include <H5Cpp.h>
using namespace H5;
#include "bkt/common.hpp"
#include "bkt/input.hpp"
#include "bkt/lattice.hpp"
#include "bkt/wavevectors.hpp"

#ifndef GIT_COMMIT_HASH
#define GIT_COMMIT_HASH "unknown"
#endif

int main(int argc, char** argv) {
  std::time_t now = std::time(nullptr);
  std::cout << "     Starts on: " << std::asctime(std::localtime(&now));
  std::cout <<
  R"( 
        ____   _  __ _______ 
       |  _ \ | |/ /|__   __|
       | |_) || ' /    | |   
       |  _ < |  <     | |   
       | |_) || . \    | |   
       |____/ |_|\_\   |_|   
  )" << "\n";

  std::cout << "     Git commit: " << GIT_COMMIT_HASH << "\n\n";

  std::cout << "     Woochang Kim (2025) \n";
  std::cout << "     woochang_kim@berkeley.edu \n\n";

  std::cout << "\n\n\n";
  std::cout << "     Testing various data struct ... \n\n\n";

  // 1. Read input file
  std::string input_file = (argc > 1) ? argv[1] : "exx.inp";
  std::cout << "     Reading input from: " << input_file << "\n";

  // 1.1 Call parser (just echo for now)
  bkt::Config cfg = bkt::parse_input(input_file);

  std::cout << "     prefix: " << cfg.prefix << "\n";
  std::cout << "     carrier_type: " << cfg.carrier_type << "\n";
  std::cout << "     noncolin: " << std::boolalpha << cfg.noncolin << "\n";
  std::cout << "     FFT grid: " << cfg.FFTgrid[0] << " " << cfg.FFTgrid[1] << " " << cfg.FFTgrid[2] << "\n";
  std::cout << "     screening_parameter: " << cfg.screening_parameter << "\n";
  std::cout << "     use_saveKexx: " << cfg.use_saveKexx << "\n";
  std::cout << "     debug: " << cfg.debug << "\n";
  std::cout << "     algo: " << cfg.algo << "\n";
  std::cout << "     celldm(1): " << cfg.celldm1 << " (Bohr)\n\n";


  // 2. (TODO) Set up data structures
  size_t nr1 = cfg.FFTgrid[0], nr2 = cfg.FFTgrid[1], nr3 = cfg.FFTgrid[2];
  size_t nfft = nr1 * nr2 * nr3;
  
  bkt::Lattice latt = bkt::Lattice(cfg.avec);
  bkt::Gvectors gvecs(latt, cfg.FFTgrid);

  // print the lattice vectors
  std::cout << "     CELL_PARAMETERS (Bohr):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][0]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][1]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][2]
    << "\n";
  }
  std::cout << "\n";
  
  std::cout << "     CELL_PARAMETERS (Angstrom):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][0] * bkt::phys::BOHR2ANG
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][1] * bkt::phys::BOHR2ANG
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][2] * bkt::phys::BOHR2ANG
    << "\n";
  }
  std::cout << "\n";
  
  std::cout << "     RECIPROCAL LATTICE VECTORS (Bohr^-1):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][0]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][1]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][2]
    << "\n";
  }
  std::cout << "\n";

  std::cout << "     RECIPROCAL LATTICE VECTORS (2pi/alat):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][0] * (latt.alat * 0.5 / bkt::phys::PI)
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][1] * (latt.alat * 0.5 / bkt::phys::PI)
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][2] * (latt.alat * 0.5 / bkt::phys::PI)
    << "\n";
  }
  std::cout << "\n";

  // TODO: more printouts
  // 2.2 k & q grids
  std::cout << "     K_POINTS (crystal coords):\n";
  for (size_t ik = 0; ik < cfg.nk; ik++) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][0]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][1]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][2]
    << "\n";
  }


  // print G-vectors
  // chose couple of (h, k, l)s for debugging purpose
  std::array<std::array<int,3>,7> test_hkls = {{
    {0, 0, 0},
    {1, 0, 0},
    {0, 1, 0},
    {0, 0, 1},
    {1, 1, 1},
    {2, 1, 0},
    {3, 3, 3}
  }};
  std::cout << "\n";
  std::cout << "     G-vectors (Bohr^-1): \n";
  std::cout << std::setprecision(4);
  std::array<double, 3> bohr_ig;
  for (const auto& hkl : test_hkls) {
    try {
      bohr_ig = gvecs.bohr_at(hkl[0], hkl[1], hkl[2]);
      std::cout << std::format("     (h,k,l)=({:3d},{:3d},{:3d}) -> G=({:+8.4f},{:+8.4f},{:+8.4f}) Bohr^-1\n",
        hkl[0], hkl[1], hkl[2],
        bohr_ig[0], bohr_ig[1], bohr_ig[2]);
    } catch (const std::out_of_range& e) {
      std::cout << std::format("     (h,k,l)=({:3d},{:3d},{:3d}) -> G-vector not found\n",
        hkl[0], hkl[1], hkl[2]);
    }
  }


  std::cout << "     ... \n";
  
  std::cout << "\n";

  std::cout << "\n";
  std::cout << "\n";
  now = std::time(nullptr);
  std::cout << "     This run was termiated on: " << std::asctime(std::localtime(&now)) << "\n";

  std::cout << "=------------------------------------------------------------------------------=\n";
  std::cout << "   JOB DONE. \n";
  std::cout << "=------------------------------------------------------------------------------=\n";
  return 0;
}
