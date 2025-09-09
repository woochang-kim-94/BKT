#pragma once
#include "types.hpp"

namespace bt::phys {
  // Math
  inline constexpr bt::real pi      = 3.141592653589793238462643383279502884L;
  inline constexpr bt::real two_pi  = 2.0 * pi;

  // Fundamental (Sbt
  inline constexpr bt::real hbar    = 1.054571817e-34;     // J·s
  inline constexpr bt::real q_e     = 1.602176634e-19;     // C
  inline constexpr bt::real eps0    = 8.8541878128e-12;    // F/m
  inline constexpr bt::real k_B     = 1.380649e-23;        // J/K
  inline constexpr bt::real c_light = 2.99792458e8;        // m/s

  // Conversions
  inline constexpr bt::real eV_to_J = q_e;                 // J per eV
  inline constexpr bt::real J_to_eV = 1.0 / eV_to_J;
  inline constexpr bt::real Ha_to_eV = 27.211386245988;    // Hartree → eV
  inline constexpr bt::real Ry_to_eV = 13.605693122994;    // Rydberg → eV
  inline constexpr bt::real Bohr_to_A = 0.529177210903;    // a0 → Å
  inline constexpr bt::real A_to_Bohr = 1.0 / Bohr_to_A;

  // Handy lattice factors (choose your convention carefully in code)
  // reciprocal |G| units if A is in Bohr and you use 2π factors explicitly
}
