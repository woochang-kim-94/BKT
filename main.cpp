#include <ctime>
#include <iomanip>
#include "bkt/common.hpp"
#include "bkt/input.hpp"

#ifndef GIT_COMMIT_HASH
#define GIT_COMMIT_HASH "unknown"
#endif

int main(int argc, char** argv) {
  std::time_t now = std::time(nullptr);
  // 1. Print header
  std::cout << "     #########################################\n";
  std::cout << "     ###############  B.K.T. #################\n";
  std::cout << "     #########################################\n\n";

  std::cout << "     Git commit: " << GIT_COMMIT_HASH << "\n\n";

  std::cout << "     Woochang Kim (2025) \n";
  std::cout << "     woochang_kim@berkeley.edu \n\n";

  std::cout << "     Starts on: " << std::asctime(std::localtime(&now));
  std::cout << "\n\n\n";


  // 3. Read input file name
  std::string input_file = (argc > 1) ? argv[1] : "exx.inp";
  std::cout << "     Reading input from: " << input_file << "\n";

  // 4. Call parser (just echo for now)
  //exx::Config cfg = exx::parse_input("exx.inp");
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

  std::cout << "     CELL_PARAMETERS (Bohr):\n";
  std::cout << std::setprecision(12);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     " << cfg.avec[r][0] << "  "
                         << cfg.avec[r][1] << "  "
                         << cfg.avec[r][2] << "\n\n";
  }
  

  std::cout << "     CELL_PARAMETERS (Angstrom):\n";
  std::cout << std::setprecision(12);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     " << cfg.avec[r][0] * bkt::phys::BOHR2ANG << "  "
                         << cfg.avec[r][1] * bkt::phys::BOHR2ANG << "  "
                         << cfg.avec[r][2] * bkt::phys::BOHR2ANG << "\n\n";

  }
  now = std::time(nullptr);
  std::cout << "     This run was termiated on: " << std::asctime(std::localtime(&now)) << "\n";

  std::cout << "=------------------------------------------------------------------------------=\n";
  std::cout << "   JOB DONE. \n";
  std::cout << "=------------------------------------------------------------------------------=\n";

  return 0;
}
