#pragma once

namespace bkt::phys {
  // Tolerances
  inline constexpr double TOL6      = 1.0E-6;
  /**
   * Guard for "is this the q+G = 0 element". Not a physical scale: the head is
   * an identity and is exactly zero in floating point, so this only catches a
   * bug. TOL6 was too coarse -- see the note in vcoul().
   */
  inline constexpr double TOL12     = 1.0E-12;
  inline constexpr double TOL8      = 1.0E-8;
  inline constexpr double TOL10     = 1.0E-10;

  // Math
  inline constexpr double PI     = 3.141592653589793238462643383279502884L;
  inline constexpr double TWOPI  = 2.0 * PI;

  // Fundamental (Sbkt
  inline constexpr double H_PLANCK_SI      = 6.62607015E-34;      // J s
  inline constexpr double K_BOLTZMANN_SI   = 1.380649E-23;       // J K^-1
  inline constexpr double ELECTRON_SI      = 1.602176634E-19;     // C
  inline constexpr double ELECTRONVOLT_SI  = 1.602176634E-19;    // J
  inline constexpr double ELECTRONMASS_SI  = 9.1093837015E-31;    // Kg
  inline constexpr double HARTREE_SI       = 4.3597447222071E-18; // J
  inline constexpr double RYDBERG_SI       = HARTREE_SI/2.0;     // J
  inline constexpr double BOHR_RADIUS_SI   = 0.529177210903E-10;  // m
  inline constexpr double AMU_SI           = 1.66053906660E-27;   // Kg
  inline constexpr double C_SI             = 2.99792458E+8;       // m sec^-1
  inline constexpr double BOHR_RADIUS_CM = BOHR_RADIUS_SI * 100.;
  inline constexpr double BOHR_RADIUS_ANGS = BOHR_RADIUS_CM * 1.0E+8;
  inline constexpr double AMU_AU = AMU_SI/ELECTRONMASS_SI;

  // Conversions
  inline constexpr double HA2EV = HARTREE_SI/ELECTRONVOLT_SI;
  inline constexpr double EV2HA = 1./HA2EV;
  inline constexpr double EV2RY = 2./HA2EV;
  inline constexpr double RY2EV = 1./EV2RY;
  inline constexpr double BOHR2ANG = BOHR_RADIUS_ANGS; 
  inline constexpr double ANG2BOHR = 1./BOHR2ANG;

  // Handy lattice factors (choose your convention carefully in code)
  // reciprocal |G| units if A is in Bohr and you use 2π factors explicitly
}
