#include <ctime>
#include <iomanip>
#include <format>
#include <algorithm>
#include <H5Cpp.h>
using namespace H5;
#include "bkt/common.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/vcoul_generator.hpp"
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
  std::cout << "     Testing Vcoul generator ... \n\n\n";
  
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
  size_t ng = gvecs.ng;

  std::array<double, 3> qvec = {0., 0., 0.}; // in crystal coords
  double vq0 = 0.; // Vcoul at q=0
  auto vqg = bkt::AlignedAllocator<double>().allocate(ng); // Vcoul at q+G  

  
  // Call vcoul
  auto gvecs_bohr = gvecs.bohr();
  bkt::vcoul(gvecs_bohr, qvec, vq0, vqg);

  // Print results
  std::cout << "     G-vectors (1/Bohr) and Vcoul (Hartree * Bohr^3): \n";
  for (size_t ig = 0; ig < ng; ++ig) {
    std::cout << std::format("     G({:5d}): ({:8.4f}, {:8.4f}, {:8.4f})  Vcoul: {:12.6f} \n",
                             ig,
                             gvecs_bohr(ig, 0),
                             gvecs_bohr(ig, 1),
                             gvecs_bohr(ig, 2),
                             vqg[ig]);
  }

  // Clean up
  free(vqg);

  std::cout << "\n";
  std::cout << "\n";
  now = std::time(nullptr);
  std::cout << "     This run was termiated on: " << std::asctime(std::localtime(&now)) << "\n";

  std::cout << "=------------------------------------------------------------------------------=\n";
  std::cout << "   JOB DONE. \n";
  std::cout << "=------------------------------------------------------------------------------=\n";
  return 0;
}
