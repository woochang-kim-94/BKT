#pragma once
#include <array>
#include <string>
#include <vector>
#include "bkt/common.hpp"
#include "bkt/lattice.hpp"
#include "bkt/vcoul_generator.hpp"

namespace bkt {

/**
 * @brief eps^-1(q) as a sparse matrix over offsets into BKT's FFT box.
 *
 * Written by tools/fold_epsmat.py. The point of the format is that the consumer
 * needs to know nothing about where the screening came from: rows and columns
 * are addressed in the same index space as a form factor, so applying it is a
 * plain sparse matrix-vector product -- no gather, no lattice arithmetic, no
 * notion of unit cells, supercells or cosets.
 *
 * A unit-cell eps^-1 folded into a supercell is block diagonal over det(M)
 * cosets of G, but that structure is nothing more than the sparsity pattern
 * here; it needs no special handling. The ordinary non-folded case is the same
 * format with one block, and goes through the same code.
 *
 * Only two things still belong to the caller:
 *
 *  - eps^-1 is stored RAW, identity included, over the screened sphere only.
 *    Outside that sphere eps^-1 = delta, so the bare term must be summed over
 *    the complement of `rows` (or over the whole box with the sphere removed).
 *  - The matrix is stored at the q-point in `q`, while a pair's momentum
 *    transfer may be that plus a reciprocal vector. The umklapp G0 is therefore
 *    derived from `q` itself (see EpsInvIndex::find_q), never from a convention.
 */
struct EpsInvBlock {
  std::array<double,3> q{};      // crystal coords, exactly as stored in the file
  bool is_q0{false};             // assembled from the q->0 file

  std::vector<size_t> rows;      // (nrow) FFT-box offsets of the non-empty rows
  std::vector<size_t> rowptr;    // (nrow+1) index into cols/vals
  std::vector<size_t> cols;      // (nnz) FFT-box offsets
  std::vector<cplx>   vals;      // (nnz)
  /**
   * (nrow) the head-column entry of each row, i.e. eps^-1(G, G_head). Pulled
   * out at load time because head and wing need it separately from the rest of
   * the row, and hunting for it inside the pair loop would cost O(nnz) per pair.
   */
  std::vector<cplx>   colh;
  /**
   * FFT-box offset of the head G, and its index in `rows`.
   *
   * The head is the G that MINIMISES |q + G|, not G = 0. Only q+G is a
   * wavevector: G alone depends on which representative of q was written down,
   * so a head defined as "G = 0" is a statement about bookkeeping rather than
   * about the screening. The head/wing/body split exists because
   * v = 4 pi / |q+G|^2 diverges and eps^-1 varies fastest as |q+G| -> 0, so the
   * element to single out is the one nearest the divergence. The two
   * definitions agree only while q lies inside the Wigner-Seitz cell; on a
   * hexagonal lattice the (-1/2,1/2] cell is a parallelogram whose corners
   * stick out of it, and there the shortest vector in the star {q+G} is not at
   * G = 0. BerkeleyGW sorts the epsilon G-vectors by |q+G|^2 for exactly this
   * reason (mtxel_kernel.f90, "the epsilon space: vectors ig_eps sorted wrt
   * |R(G+q)|^2"), so this also makes the regions comparable to its
   * mats/{head,wing,body}.
   *
   * At q = 0 the minimum is G = 0 uniquely, so the q=0 divergence treatment is
   * untouched by this.
   */
  size_t head{0};
  size_t rowh{0};

  size_t nrow() const { return rows.size(); }
  size_t nnz()  const { return cols.size(); }
};

struct EpsInvIndex {
  std::array<size_t,3> FFTgrid{};
  std::array<std::array<double,3>,3> avec{};   // the lattice the file was built for
  double q0len{};   // |q0| in Bohr^-1, for the q=0 model-epsilon fit
  long detM{1};
  /**
   * With read_epsinv_index the blocks here are STUBS: q and is_q0 are set
   * (find_q works), the matrices are empty. Load one with read_epsinv_block.
   */
  std::vector<EpsInvBlock> q;
  /**
   * Per-q matrix shape, read from dataset dims without loading values, so
   * scratch that spans all q (t, tch, xr, rows_pos) can be sized up front.
   */
  std::vector<size_t> nrow_hint, nnz_hint;

  /**
   * @brief Find the stored q matching qc modulo a reciprocal vector, and report
   *        the umklapp that separates them.
   * @param qc  momentum transfer in crystal coordinates
   * @param G0  out: qc = q[i] + G0, integer. This is what the form factor phase
   *            must undo, and deriving it from the stored q rather than from a
   *            folding convention is what makes the two sides impossible to
   *            get out of step.
   * @return index into q, or q.size() if absent.
   */
  size_t find_q(const std::array<double,3>& qc, int G0[3]) const;
};

/**
 * @brief Read the header and q-list of a folded/sparse eps^-1 file -- no
 *        matrices. W is streamed one block at a time: within a
 *        kernel run each q is visited exactly once, so there is no reuse for a
 *        cache of blocks to exploit, and residency is one block by design.
 *
 * Cross-checks the FFT grid and the lattice against BKT's own, because the file
 * carries no way for the kernel to notice a mismatched pair on its own.
 */
EpsInvIndex read_epsinv_index(const std::string& path,
                           const std::array<size_t,3>& FFTgrid,
                           const Lattice& latt,
                           Trunc trunc,
                           bool verbose = true);

/**
 * @brief Load one q-block of a file previously indexed by read_epsinv_index.
 *        Returned by value; releasing it is dropping it.
 */
EpsInvBlock read_epsinv_block(const std::string& path,
                   const EpsInvIndex& w,
                   size_t iq,
                   const Lattice& latt);

} // namespace bkt
