#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include "bkt/constants.hpp"
#include "bkt/lattice.hpp"

namespace bkt {

/**
 * @brief Brillouin-zone average of the screened interaction at q = 0.
 *
 * The q = 0 term of the direct kernel is W(0;0,0), which diverges. It is not a
 * point to evaluate but one sample of a Brillouin-zone integral, so the finite
 * quantity the k-sum should carry is the average of W over the region that
 * sample represents -- the Wigner-Seitz cell of the k-grid. See formalism.tex
 * section 10.
 *
 * ============================ RESTRICTION ==============================
 *  HEXAGONAL MINI-BRILLOUIN-ZONE ONLY. The code below hardcodes
 *  R(theta) = d / cos(theta) over a 30 degree wedge, which is the boundary of
 *  a REGULAR hexagon and nothing else. hex_minibz() therefore refuses any
 *  k-grid whose two in-plane vectors differ in length or are not at 60/120
 *  degrees, rather than quietly returning a number for the wrong region.
 *
 *  Generalising is not hard -- for any convex polygon it is one sector per
 *  edge with R(theta) = d_j / cos(theta - phi_j), the vertices being the
 *  natural split points. What matters is knowing when it is needed. Tested
 *  against the exact polygon, replacing a cell by the disc of equal area costs
 *
 *      hexagon 0.05%   square 0.25%   irregular 7-gon 0.42%
 *      3:1 rectangle 4.0%   10:1 rectangle 13.4%
 *
 *  so the criterion is ASPECT RATIO, not irregularity: a lopsided cell is
 *  harmless, an elongated one is not. <W> weights small |q| heavily, so a cell
 *  thin in one direction has more of its area at large |q| than an equal-area
 *  disc suggests. A patched k-grid will also produce UNBOUNDED Voronoi cells at
 *  the patch edge, which this cannot represent at all.
 * =======================================================================
 */
struct MiniBZ {
  double d{};       // inradius of the hexagon, Bohr^-1 (half the k-grid spacing)
  double area{};    // 2 sqrt(3) d^2
};

/**
 * @brief Mini-Brillouin zone of a uniform k-grid, with the geometry checked.
 * @param latt   the lattice (supplies bvec)
 * @param kgrid  the k-grid divisions n1, n2, n3
 */
inline MiniBZ hex_minibz(const Lattice& latt, const std::array<size_t,3>& kgrid) {
  if (kgrid[0] == 0 || kgrid[1] == 0)
    throw std::runtime_error("the q=0 average needs the k-grid; set \"kgrid = n1 n2 n3\"");
  if (kgrid[2] != 1)
    throw std::runtime_error("the q=0 average is implemented for a two-dimensional "
                             "slab geometry, so kgrid must be n1 n2 1");

  // the k-point lattice: the reciprocal vectors divided by the grid
  std::array<double,3> u{}, v{};
  for (int a = 0; a < 3; ++a) {
    u[size_t(a)] = latt.bvec[0][size_t(a)] / double(kgrid[0]);
    v[size_t(a)] = latt.bvec[1][size_t(a)] / double(kgrid[1]);
  }
  auto dot = [](const std::array<double,3>& p, const std::array<double,3>& q) {
    return p[0]*q[0] + p[1]*q[1] + p[2]*q[2];
  };
  const double lu = std::sqrt(dot(u,u)), lv = std::sqrt(dot(v,v));
  const double cosang = dot(u,v) / (lu * lv);

  if (std::abs(lu - lv) > 1e-6 * (lu + lv))
    throw std::runtime_error("the q=0 average assumes a hexagonal mini-Brillouin zone, "
      "but the k-grid vectors have different lengths (" + std::to_string(lu) + " vs " +
      std::to_string(lv) + " Bohr^-1). See the restriction note in minibz.hpp.");
  if (std::abs(std::abs(cosang) - 0.5) > 1e-6)
    throw std::runtime_error("the q=0 average assumes a hexagonal mini-Brillouin zone, "
      "but the angle between the k-grid vectors is " +
      std::to_string(std::acos(cosang) * 180.0 / bkt::phys::PI) +
      " degrees, not 60 or 120. See the restriction note in minibz.hpp.");

  MiniBZ z;
  z.d    = 0.5 * lu;                      // boundary is the bisector to the nearest k
  z.area = 2.0 * std::sqrt(3.0) * z.d * z.d;
  return z;
}

/**
 * @brief Gauss-Legendre nodes and weights on [-1,1], by Newton on the Legendre
 *        polynomial. n up to a few hundred is plenty; see formalism.tex A.4.
 */
inline void leggauss(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(size_t(n), 0.0); w.assign(size_t(n), 0.0);
  for (int i = 0; i < n; ++i) {
    double t = std::cos(bkt::phys::PI * (double(i) + 0.75) / (double(n) + 0.5));
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = 0.0;
      for (int k = 0; k < n; ++k) {            // Legendre recurrence
        const double p2 = p1; p1 = p0;
        p0 = ((2.0*double(k) + 1.0) * t * p1 - double(k) * p2) / (double(k) + 1.0);
      }
      const double dp = double(n) * (t * p0 - p1) / (t*t - 1.0);
      const double dt = -p0 / dp;
      t += dt;
      if (std::abs(dt) < 1e-15) break;
    }
    double p0 = 1.0, p1 = 0.0;
    for (int k = 0; k < n; ++k) {
      const double p2 = p1; p1 = p0;
      p0 = ((2.0*double(k) + 1.0) * t * p1 - double(k) * p2) / (double(k) + 1.0);
    }
    const double dp = double(n) * (t * p0 - p1) / (t*t - 1.0);
    x[size_t(i)] = t;
    w[size_t(i)] = 2.0 / ((1.0 - t*t) * dp * dp);
  }
}

/**
 * @brief <W> over the hexagonal mini-Brillouin zone, in Hartree * Bohr^3.
 *
 * Integrand, with slab truncation and q in-plane (formalism.tex 10.4, 10.6):
 *
 *     v(q)   = 4 pi (1 - exp(-q zc)) / q^2
 *     eps(q) = 1 + (1 - exp(-q zc)) gamma          <- Keldysh-Rytova form
 *     W(q)   = v(q) / eps(q)
 *
 * In polar coordinates the Jacobian q dq cancels the 1/q divergence exactly,
 * leaving an analytic integrand, so Gauss-Legendre converges exponentially:
 * 24 x 48 points reach 4e-11 against 6e-3 for BerkeleyGW's 2.5e6 Monte Carlo
 * samples. Twelvefold symmetry reduces the angular integral to a 30 degree
 * wedge.
 *
 * @param z      the mini-Brillouin zone
 * @param zc     half the slab height, Bohr
 * @param gamma  the model-epsilon parameter; 0 gives <v> with no screening
 */
inline double minibz_average_W(const MiniBZ& z, double zc, double gamma,
                               int nth = 24, int nq = 48) {
  std::vector<double> xt, wt, xq, wq;
  leggauss(nth, xt, wt);
  leggauss(nq,  xq, wq);
  const double th0 = 0.0, th1 = bkt::phys::PI / 6.0;
  double integral = 0.0, area = 0.0;
  for (int j = 0; j < nth; ++j) {
    const double th  = 0.5*(th1-th0)*(xt[size_t(j)] + 1.0) + th0;
    const double wth = 0.5*(th1-th0)*wt[size_t(j)];
    const double R   = z.d / std::cos(th);          // hexagon boundary
    double inner = 0.0;
    for (int i = 0; i < nq; ++i) {
      const double q  = 0.5*R*(xq[size_t(i)] + 1.0);
      const double ww = 0.5*R*wq[size_t(i)];
      const double e  = 1.0 - std::exp(-q * zc);
      const double v  = 4.0 * bkt::phys::PI * e / (q * q);
      inner += ww * (v / (1.0 + e * gamma)) * q;    // W(q) * q dq
    }
    integral += wth * inner;
    area     += wth * 0.5 * R * R;
  }
  return integral / area;                            // 12-fold factor cancels
}

/**
 * @brief The model-epsilon parameter, fitted to the one computed value.
 *
 * eps_model(q0) = 1 / epsinv_head, i.e. the model reproduces the screening
 * exactly where it is known and extrapolates inward with the correct
 * two-dimensional linear-in-q behaviour (formalism.tex 10.7). This is
 * BerkeleyGW's gamma, minibzaverage.f90:126.
 */
inline double eps_model_gamma(double epsinv_head, double q0len, double zc) {
  const double denom = 1.0 - std::exp(-q0len * zc);
  if (denom <= 0.0)
    throw std::runtime_error("cannot fit the model epsilon: q0 is zero or negative");
  return (1.0 / epsinv_head - 1.0) / denom;
}

} // namespace bkt
