#pragma once
#include "types.hpp"

namespace bkt::phys {
  // Math
  inline constexpr bkt::real pi      = 3.141592653589793238462643383279502884L;
  inline constexpr bkt::real two_pi  = 2.0 * pi;

  // Fundamental (Sbkt
  inline constexpr bkt::real H_PLANCK_SI      = 6.62607015E-34;      // J s
  inline constexpr bkt::real K_BOLTZMANN_SI   = 1.380649E-23;       // J K^-1
  inline constexpr bkt::real ELECTRON_SI      = 1.602176634E-19;     // C
  inline constexpr bkt::real ELECTRONVOLT_SI  = 1.602176634E-19;    // J
  inline constexpr bkt::real ELECTRONMASS_SI  = 9.1093837015E-31;    // Kg
  inline constexpr bkt::real HARTREE_SI       = 4.3597447222071E-18; // J
  inline constexpr bkt::real RYDBERG_SI       = HARTREE_SI/2.0;     // J
  inline constexpr bkt::real BOHR_RADIUS_SI   = 0.529177210903E-10;  // m
  inline constexpr bkt::real AMU_SI           = 1.66053906660E-27;   // Kg
  inline constexpr bkt::real C_SI             = 2.99792458E+8;       // m sec^-1
  inline constexpr bkt::real BOHR_RADIUS_CM = BOHR_RADIUS_SI * 100.;
  inline constexpr bkt::real BOHR_RADIUS_ANGS = BOHR_RADIUS_CM * 1.0E+8;
  inline constexpr bkt::real AMU_AU = AMU_SI/ELECTRONMASS_SI;

  // Conversions
  inline constexpr bkt::real HA2EV = HARTREE_SI/ELECTRONVOLT_SI;
  inline constexpr bkt::real EV2HA = 1./HA2EV;
  inline constexpr bkt::real EV2RY = 2./HA2EV;
  inline constexpr bkt::real RY2EV = 1./EV2RY;
  inline constexpr bkt::real BOHR2ANG = BOHR_RADIUS_ANGS; 
  inline constexpr bkt::real ANG2BOHR = 1./BOHR2ANG;

  // Handy lattice factors (choose your convention carefully in code)
  // reciprocal |G| units if A is in Bohr and you use 2π factors explicitly
}
