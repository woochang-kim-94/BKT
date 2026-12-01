#include <mpi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "bkt/drivers/bse_direct.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/dvec.hpp"
#include "bkt/fft/fftw.hpp"
#include "bkt/vcoul_generator.hpp"
#include "bkt/bkt_io.hpp"
#include "bkt/math_utils.hpp"
#include "bkt/epsinv.hpp"
#include "bkt/minibz.hpp"
#include "bkt/kernel_tiles.hpp"
#include "bkt/pair_ledger.hpp"
#include "bkt/section_timer.hpp"

namespace bkt {

namespace {

/**
 * @brief One form factor on the keep-list:
 *
 *   M_ab(G) = <a,k1| e^{+iG.r} |b,k2> = FFT_+[ sum_pol conj(u^pol_a(r)) u^pol_b(r) e^{-i Gumk.r} ]
 *
 * staged on the FFT box M_box, transformed in place, and compressed onto
 * gkeep into M_out (gkeep.size() entries). The phase e^{-i Gumk.r} shifts the
 * index by the umklapp so that M lands in the index space of the stored
 * eps^-1(q); phase_r holds its three separable factors and is read only when
 * has_umklapp.
 */
void build_formfactor(const UnkrCache::Field& u_a, const UnkrCache::Field& u_b,
                      bool has_umklapp, std::array<bkt::dvec<cplx>,3>& phase_r,
                      cplx* M_box, const bkt::fft::FFTDriver& ifft3,
                      const size_t* gkeep, size_t ng_keep, cplx* M_out)
{
  const size_t npol = u_a.extent(0), nfft = u_a.extent(1);
  bkt::conj_mul_to_tmp(&u_a(0,0), &u_b(0,0), M_box, nfft);
  for (size_t ip = 1; ip < npol; ++ip)
    bkt::conj_mul_acc_to_tmp(&u_a(ip,0), &u_b(ip,0), M_box, nfft);
  if (has_umklapp)
    bkt::phase_apply(M_box, bkt::raw(phase_r[0]), bkt::raw(phase_r[1]), bkt::raw(phase_r[2]),
                     ifft3.nr1(), ifft3.nr2(), ifft3.nr3());
  ifft3.exec(M_box, M_box, 1.0);
  bkt::gather_idx(M_box, gkeep, ng_keep, M_out);
}

/** @brief The three separable factors of e^{-i Gumk.r} on the FFT grid. */
void build_umklapp_phase(const int* Gumk, const bkt::fft::FFTDriver& fft,
                         std::array<bkt::dvec<cplx>,3>& phase_r)
{
  bkt::phase_table(Gumk[0], fft.nr1(), bkt::raw(phase_r[0]));
  bkt::phase_table(Gumk[1], fft.nr2(), bkt::raw(phase_r[1]));
  bkt::phase_table(Gumk[2], fft.nr3(), bkt::raw(phase_r[2]));
}

// Sections of the pair loop, for the timer.
struct Section { enum : size_t { eps_read, vcoul, unkr_v, formfactor_v, condense, unkr_c, formfactor_c,
                                 contract, copy_out, assemble, save }; };
const std::vector<std::string> section_names = {
  "eps^-1(q) read + H2D", "v(q+G) on the sphere", "u(r), valence", "M_vv' product + FFT",
  "x, t, t0 (condense)", "u(r), conduction", "M_cc' product + FFT",
  "batched contractions", "copy-out", "host assembly", "save to kd.parts" };

} // namespace

void run_bse_direct(const Config& cfg,
                    const Lattice& latt,
                    const Kpoints& kpts,
                    UnkrCache& unkr,
                    const PairGrid& grid,
                    const FiniteQMap& qmap,
                    int rank,
                    int size)
{
  const size_t nr1 = cfg.FFTgrid[0], nr2 = cfg.FFTgrid[1], nr3 = cfg.FFTgrid[2];
  const size_t nfft = nr1 * nr2 * nr3;
  const size_t nbnd = cfg.nbnd, npol = cfg.npol, nk = kpts.nk;

  // 1. Band windows: inclusive 1-based in the input, 0-based here, relative
  //    to the band window that was read (cfg.band_offset).
  if (cfg.val_bnd_min == 0 || cfg.cond_bnd_min == 0)
    throw std::runtime_error("bse_direct requires val_bands and cond_bands");
  const size_t b0 = cfg.band_offset;
  if (cfg.val_bnd_min <= b0 || cfg.cond_bnd_min <= b0 ||
      cfg.val_bnd_max - b0 > nbnd || cfg.cond_bnd_max - b0 > nbnd)
    throw std::runtime_error("band window is not inside the bands that were read");
  const size_t v0 = cfg.val_bnd_min - 1 - b0,  nv = cfg.val_bnd_max  - cfg.val_bnd_min  + 1;
  const size_t c0 = cfg.cond_bnd_min - 1 - b0, nc = cfg.cond_bnd_max - cfg.cond_bnd_min + 1;

  // This rank's tile of (k1, k2) pairs; kloc indexes the resident k-points.
  const size_t nrow_t = grid.rows.size(), ncol_t = grid.cols.size();
  std::vector<size_t> kloc_row(nrow_t), kloc_col(ncol_t);
  for (size_t i = 0; i < nrow_t; ++i) kloc_row[i] = grid.local_of(grid.rows[i]);
  for (size_t i = 0; i < ncol_t; ++i) kloc_col[i] = grid.local_of(grid.cols[i]);

  // 2. Screening. eps^-1(q; G, G') is stored raw over the screened sphere as
  //    a sparse matrix on FFT-box offsets, one block per stored q. Here only
  //    the index is read; each block is loaded when its q comes up.
  const bkt::Trunc trunc = bkt::trunc_from(cfg.truncation);
  const double zc = (trunc == bkt::Trunc::slab) ? bkt::slab_zc(latt.avec) : 0.0;
  const EpsInvIndex epsinv = read_epsinv_index(cfg.w_file, cfg.FFTgrid, latt, trunc, rank == 0);

  // The q = 0 head W(0; 0, 0) is one sample of a Brillouin-zone integral; the
  // k-sum should carry its average over the mini-Brillouin zone around q = 0
  // (formalism 10). "zero" drops it, "average" substitutes <W>_miniBZ from a
  // model eps^-1 fitted to eps^-1(0,0) at the shifted q0.
  if (cfg.q0_head != "zero" && cfg.q0_head != "average")
    throw std::runtime_error("q0_head must be \"zero\" or \"average\", got: " + cfg.q0_head);
  const bool head_average = (cfg.q0_head == "average");
  double W_head_avg = 0.0;                     // <W(q; 0, 0)>_miniBZ, Ha.Bohr^3
  if (head_average) {
    if (trunc != bkt::Trunc::slab)
      throw std::runtime_error("q0_head = \"average\" needs slab truncation: without it "
        "v ~ 1/q^2 in two dimensions and the average is logarithmically divergent, "
        "i.e. it does not exist. See formalism.tex 10.3.");
    size_t iq0 = epsinv.q.size();
    for (size_t i = 0; i < epsinv.q.size(); ++i) if (epsinv.q[i].is_q0) { iq0 = i; break; }
    if (iq0 == epsinv.q.size())
      throw std::runtime_error("q0_head = \"average\" needs the q->0 block (eps0mat) "
                               "in the screening file");
    double epsinv_head = 0.0;                  // eps^-1(q0; 0, 0)
    {
      const EpsInvBlock eps_q0 = read_epsinv_block(cfg.w_file, epsinv, iq0, latt);
      epsinv_head = eps_q0.colh[eps_q0.rowh].real();
    }
    const auto   mbz = bkt::hex_minibz(latt, cfg.kgrid);
    const double gamma_model = bkt::eps_model_gamma(epsinv_head, epsinv.q0len, zc);
    W_head_avg = bkt::minibz_average_W(mbz, zc, gamma_model);
    if (rank == 0)
      std::cout << std::format("      q=0 head: <W> = {0:.6e} Ha.Bohr^3 over a hexagonal "
                               "mini-BZ (d = {1:.6f} 1/Bohr)\n"
                               "                eps^-1(0,0) = {2:.6f} at |q0| = {3:.4e}, "
                               "model gamma = {4:.4f}\n", W_head_avg, mbz.d, epsinv_head,
                               epsinv.q0len, gamma_model);
  } else if (rank == 0) {
    std::cout << "      q=0 head: dropped (q0_head = \"zero\")\n";
  }

  // The q = 0 wing W(0; 0, G') has a direction-dependent limit with zero
  // Brillouin-zone weight (formalism 6.6); "zero" drops it as BerkeleyGW does.
  if (cfg.q0_wing != "zero" && cfg.q0_wing != "keep")
    throw std::runtime_error("q0_wing must be \"zero\" or \"keep\", got: " + cfg.q0_wing);
  const bool drop_q0_wing = (cfg.q0_wing == "zero");

  if (rank == 0) {
    std::cout << "    Starting BSE direct kernel\n"
              << "      valence  bands " << cfg.val_bnd_min  << ".." << cfg.val_bnd_max << "\n"
              << "      conduction bands " << cfg.cond_bnd_min << ".." << cfg.cond_bnd_max << "\n"
              << "      q=0 wing: " << cfg.q0_wing
              << (drop_q0_wing ? "  (matching BerkeleyGW)" : "  (uniform formula; imports the q0 direction)")
              << "\n";
  }

  auto gvecs_FFT = bkt::Gvectors(latt, cfg.FFTgrid);
  auto gvecs_bohr = gvecs_FFT.bohr();
  const double dvol = latt.vol / double(nfft);       // real-space volume element, per FFT
  const double inv_vol = 1.0 / latt.vol;
  const double prefactor = dvol * dvol * inv_vol;    // two FFTs and the 1/vol of Kd
  auto ifft3 = bkt::fft::FFTDriver(nr1, nr2, nr3, +1, bkt::omp_threads(),          // e^{+iG.r}
                                   bkt::fft::plan_flags(cfg.fft_plan));

  // 3. The keep-list of G. Form factors are stored only where a contraction
  //    reads them: the bare sphere |G|^2 <= bare_coulomb_cutoff (the whole box
  //    without a cutoff; BerkeleyGW measures this cutoff on plain |G|^2), plus
  //    the stored eps^-1 rows of the current q, appended per q below.
  std::vector<size_t> gkeep;                         // FFT-box offsets, sphere first
  if (cfg.bare_coulomb_cutoff > 0.0) {
    gkeep.reserve(nfft / 8);
    for (size_t ig = 0; ig < nfft; ++ig) {
      const double gx = gvecs_bohr(ig,0), gy = gvecs_bohr(ig,1), gz = gvecs_bohr(ig,2);
      if (!(gx*gx + gy*gy + gz*gz > cfg.bare_coulomb_cutoff)) gkeep.push_back(ig);
    }
  } else {
    gkeep.resize(nfft);
    for (size_t ig = 0; ig < nfft; ++ig) gkeep[ig] = ig;
  }
  const size_t ng_sphere = gkeep.size();
  size_t nrow_max = 0, nnz_max = 0;
  for (const size_t n : epsinv.nrow_hint) nrow_max = std::max(nrow_max, n);
  for (const size_t n : epsinv.nnz_hint)  nnz_max  = std::max(nnz_max,  n);
  // Worst-case keep-list length, padded to 8 cplx (128 B) so that every M
  // slice starts on the same alignment class.
  const size_t ng_keep_pad = (ng_sphere + nrow_max + 7) & ~size_t(7);
  std::vector<long> keep_index_of(nfft, -1);        // FFT-box offset -> keep-list index
  for (size_t j = 0; j < ng_sphere; ++j) keep_index_of[gkeep[j]] = long(j);
  gkeep.reserve(ng_keep_pad);
  if (rank == 0)
    std::cout << "      M keep-list: " << ng_sphere << " of " << nfft << " G ("
              << (cfg.bare_coulomb_cutoff > 0.0 ? "bare sphere" : "no cutoff, full box")
              << "), + stored W rows per pair\n";

  // The (c,c') pass materialises ncc_tile conduction form factors at a time.
  const size_t ncc = nc * nc;
  const size_t ncc_tile = (cfg.cc_tile == 0 || cfg.cc_tile > ncc) ? ncc : cfg.cc_tile;
  if (rank == 0 && ncc_tile < ncc)
    std::cout << "      (c,c') tiled: " << ncc_tile << " of " << ncc
              << " form factors resident (" << (ncc + ncc_tile - 1) / ncc_tile << " tiles)\n";

  // 4. Buffers, allocated once for the run. Shapes are row-major. Every
  //    buffer a primitive touches is a bkt::dvec (device-resident in the
  //    CUDA build); host-side copies are std::vector.
  const size_t nvc2     = nv * nc * nv * nc;
  const size_t nel_full = nk * nk * nvc2;
  const size_t nel_tile = nrow_t * ncol_t * nvc2;
  bkt::dvec<double> gvecs_bohr_d(3*nfft);           // (nfft, 3) G in Bohr^-1, for v(q+G)
  bkt::dvec<double> vqg_d(nfft);                    // v(q+G) on the box
  bkt::dvec<double> vqg_sphere_d(ng_sphere);        // v(q+G) on the sphere
  bkt::dvec<cplx>   M_box_d(nfft);                  // staging box (nr1, nr2, nr3)
  bkt::dvec<cplx>   M_vv_d(ng_keep_pad);            // one M_vv'(G) on the keep-list
  bkt::dvec<cplx>   M_cc_tile_d(ncc_tile*ng_keep_pad);   // (ncc_tile, ng_keep_pad)
  bkt::dvec<cplx>   x_vv_d(nv*nv*ng_sphere);        // x = conj(M_vv') v, (nv, nv, ng_sphere)
  bkt::dvec<cplx>   x_box_d(nfft);                  // one x on the box; zero off the sphere for the whole run
  bkt::dvec<cplx>   t_vv_d(nv*nv*nrow_max);         // t = eps^-1 x at the stored rows, (nv, nv, nrow_max)
  bkt::dvec<cplx>   t0_vv_d(nv*nv*nrow_max);        // head-column part of t
  bkt::dvec<cplx>   x_vv_rows_d(nv*nv*nrow_max);    // x at the stored rows
  std::array<bkt::dvec<cplx>,3> phase_r = { bkt::dvec<cplx>(nr1), bkt::dvec<cplx>(nr2),
                                            bkt::dvec<cplx>(nr3) };   // e^{-i Gumk.r}, factorised
  bkt::dvec<size_t> gkeep_d(ng_keep_pad);           // keep-list, refreshed per q
  bkt::dvec<size_t> wrow_keep_d(nrow_max);          // eps^-1 row -> keep-list index, per q
  bkt::dvec<size_t> eps_rows_d(nrow_max), eps_rowptr_d(nrow_max + 1), eps_cols_d(nnz_max);   // eps^-1(q), CSR
  bkt::dvec<cplx>   eps_vals_d(nnz_max), eps_colh_d(nrow_max);
  double* vqg_sphere = bkt::raw(vqg_sphere_d);
  bkt::copy(gvecs_FFT.bohr_data(), gvecs_FFT.bohr_data() + 3*nfft, gvecs_bohr_d.begin());
  cplx* M_box_raw = bkt::raw(M_box_d);
  cplx* M_vv_raw  = bkt::raw(M_vv_d);
  cplx* x_box_raw = bkt::raw(x_box_d);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> M_cc_tile(bkt::raw(M_cc_tile_d), ncc_tile, ng_keep_pad);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> x_vv(bkt::raw(x_vv_d), nv, nv, ng_sphere);
  using V3 = bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn>;
  V3 t_vv(bkt::raw(t_vv_d), nv, nv, nrow_max), t0_vv(bkt::raw(t0_vv_d), nv, nv, nrow_max);
  V3 x_vv_rows(bkt::raw(x_vv_rows_d), nv, nv, nrow_max);
  // Host side: the batched results copied out per tile, the head element of
  // each M_vv', the per-q keep-list bookkeeping, and the kernel tiles,
  // assembled on the host per element (WK: region_assemble on the device,
  // gpu notes 5.5).
  const size_t nvv = nv * nv;
  bkt::dvec<cplx>   bare_sphere_d(ncc_tile*nvv), bare_rows_d(ncc_tile*nvv);          // per tile: (ncc_tile, nv*nv)
  bkt::dvec<cplx>   wing_d(ncc_tile*nvv), body_d(ncc_tile*nvv);
  std::vector<cplx> bare_sphere_h(ncc_tile*nvv), bare_rows_h(ncc_tile*nvv);          // the same, copied out
  std::vector<cplx> wing_h(ncc_tile*nvv), body_h(ncc_tile*nvv);
  std::vector<cplx> M_cc_head_h(ncc_tile);                                          // M_cc'(G_h) per tile row
  std::vector<cplx> t_head_raw(nvv), t0_head_raw(nvv);                              // t(r_h), t0(r_h) per (v,v')
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> t_head(t_head_raw.data(), nv, nv), t0_head(t0_head_raw.data(), nv, nv);
  std::vector<cplx> M_vv_head_raw(nv*nv);                                           // M_vv'(G_head)
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> M_vv_head(M_vv_head_raw.data(), nv, nv);
  std::vector<size_t> wrow_keep(nrow_max);           // eps^-1 row -> keep-list index, per q
  std::vector<size_t> gkeep_added;                   // keep-list entries appended for this q
  // The three regions of the (G, G') plane and their rank tiles (formalism 6.5):
  // head G = G' = G_h, wing exactly one of them G_h, body neither.
  using K6 = bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn>;
  std::vector<cplx> Kd_head_raw(nel_tile), Kd_wing_raw(nel_tile), Kd_body_raw(nel_tile);
  K6 Kd_head(Kd_head_raw.data(), nrow_t, ncol_t, nv, nc, nv, nc);
  K6 Kd_wing(Kd_wing_raw.data(), nrow_t, ncol_t, nv, nc, nv, nc);
  K6 Kd_body(Kd_body_raw.data(), nrow_t, ncol_t, nv, nc, nv, nc);

  // 5. Restart. Finished pairs are saved in kd.parts as the run goes; the
  //    pairs found there, of this same calculation, are read back into the
  //    tiles and left out of the pair loop.
  PairLedger ledger("kd.parts", cfg, /*with_screening=*/true, {"Kd_head", "Kd_wing", "Kd_body"},
                    {Kd_head_raw.data(), Kd_wing_raw.data(), Kd_body_raw.data()},
                    grid, nk, nvc2, MPI_COMM_WORLD);

  // 6. Group this rank's pairs by stored q = k1 - k2 (mod a reciprocal
  //    vector), so each eps^-1(q) block is loaded once. Gumk = q - q_stored
  //    comes from the file's own q, whichever zone convention it used.
  std::vector<std::array<int,3>> pair_Gumk(nrow_t * ncol_t);
  std::vector<std::vector<size_t>> q_pairs(epsinv.q.size());
  for (size_t ipair = 0; ipair < nrow_t * ncol_t; ++ipair) {
    const size_t k1 = grid.rows[ipair / ncol_t], k2 = grid.cols[ipair % ncol_t];
    std::array<double,3> q_crys{};
    for (int j = 0; j < 3; ++j) q_crys[size_t(j)] = kpts.crys[k1][size_t(j)] - kpts.crys[k2][size_t(j)];
    int Gumk[3];
    const size_t iq = epsinv.find_q(q_crys, Gumk);
    if (iq == epsinv.q.size())
      throw std::runtime_error("no screening stored for this k-k'; check the q-grid "
                               "used when building " + cfg.w_file);
    for (int j = 0; j < 3; ++j) pair_Gumk[ipair][size_t(j)] = Gumk[j];
    if (!ledger.done(ipair / ncol_t, ipair % ncol_t)) q_pairs[iq].push_back(ipair);
  }

  size_t n_umklapp = 0;                              // pairs of this rank with Gumk != 0
  SectionTimer timer(section_names);
  ledger.start();
  timer.start();

  // 7. Pair loop, q-outer: one eps^-1(q) block resident at a time.
  for (size_t iq = 0; iq < epsinv.q.size(); ++iq) {
    if (q_pairs[iq].empty()) continue;
    const EpsInvBlock eps_q = read_epsinv_block(cfg.w_file, epsinv, iq, latt);

    // Extend the keep-list by this q's stored rows (reverted at the end of q).
    gkeep_added.clear();
    for (size_t r = 0; r < eps_q.nrow(); ++r) {
      const size_t g = eps_q.rows[r];
      if (keep_index_of[g] < 0) { keep_index_of[g] = long(gkeep.size()); gkeep.push_back(g); gkeep_added.push_back(g); }
      wrow_keep[r] = size_t(keep_index_of[g]);
    }
    // The head is the stored G nearest the Coulomb divergence, |q+G| minimal
    // (G = 0 only at q = 0); it is a stored row, so it is on the keep-list.
    const size_t nrow = eps_q.nrow(), ihead_row = eps_q.rowh, ihead_box = eps_q.head;
    const size_t ihead_keep = size_t(keep_index_of[ihead_box]);
    // H2D of this q's index lists and eps^-1 arrays (the only per-q crossings).
    const size_t ng_keep = gkeep.size();
    bkt::copy(gkeep.begin(), gkeep.end(), gkeep_d.begin());
    bkt::copy(wrow_keep.begin(), wrow_keep.begin() + nrow, wrow_keep_d.begin());
    bkt::copy(eps_q.rows.begin(),   eps_q.rows.end(),   eps_rows_d.begin());
    bkt::copy(eps_q.rowptr.begin(), eps_q.rowptr.end(), eps_rowptr_d.begin());
    bkt::copy(eps_q.cols.begin(),   eps_q.cols.end(),   eps_cols_d.begin());
    bkt::copy(eps_q.vals.begin(),   eps_q.vals.end(),   eps_vals_d.begin());
    bkt::copy(eps_q.colh.begin(),   eps_q.colh.end(),   eps_colh_d.begin());
    timer.lap(Section::eps_read);

    for (const size_t ipair : q_pairs[iq]) {
      const size_t i1 = ipair / ncol_t, i2 = ipair % ncol_t;
      const size_t k1 = grid.rows[i1], k2 = grid.cols[i2];
      const size_t kloc1 = kloc_row[i1], kloc2 = kloc_col[i2];
      const int* Gumk = pair_Gumk[ipair].data();
      std::array<double,3> q_crys{};
      for (int j = 0; j < 3; ++j) q_crys[size_t(j)] = kpts.crys[k1][size_t(j)] - kpts.crys[k2][size_t(j)];
      const bool has_umklapp = (Gumk[0] || Gumk[1] || Gumk[2]);
      if (has_umklapp) ++n_umklapp;

      // 7a. Bare Coulomb v(q_stored + G) at the physical vector of each stored
      //     index, from BKT's own k-points: q_stored = q - Gumk exactly, whereas
      //     the file's q carries only ~9 digits and v ~ 1/|q|^2 would turn that
      //     into a multiplicative bias on every element. Only the sphere is
      //     read (the cutoff is the sphere's own |G|^2 test, BerkeleyGW
      //     input_kernel.f90:269), so v is gathered onto it and nothing else.
      std::array<double,3> q_bohr{};
      for (int a = 0; a < 3; ++a)
        for (int j = 0; j < 3; ++j)
          q_bohr[size_t(a)] += (q_crys[size_t(j)] - double(Gumk[j])) * latt.bvec[size_t(j)][size_t(a)];
      const bool q_zero = (q_bohr[0] == 0.0 && q_bohr[1] == 0.0 && q_bohr[2] == 0.0);
      bkt::vcoul_box(bkt::raw(gvecs_bohr_d), nfft,
                     VcoulAt{q_bohr[0], q_bohr[1], q_bohr[2], /*vq0=*/0.0, trunc == bkt::Trunc::slab, zc, q_zero},
                     bkt::raw(vqg_d));
      bkt::gather_idx(bkt::raw(vqg_d), bkt::raw(gkeep_d), ng_sphere, vqg_sphere);
      timer.lap(Section::vcoul);

      // 7b. Umklapp of the two form factors. The valence pair spans (k1, k2)
      //     and is aligned to the stored q by Gumk. The conduction pair spans
      //     (k1+Q, k2+Q); each partner was folded back into the zone with its
      //     own umklapp U, so its alignment is Gumk - (U1 - U2) (formalism 11.5).
      //     At Q = 0 the two coincide.
      int Gumk_cond[3] = {Gumk[0], Gumk[1], Gumk[2]};
      size_t kloc1_cond = kloc1, kloc2_cond = kloc2;
      if (!qmap.trivial) {
        const auto& U1 = qmap.umk[k1];
        const auto& U2 = qmap.umk[k2];
        for (int j = 0; j < 3; ++j) Gumk_cond[j] = Gumk[j] - (U1[size_t(j)] - U2[size_t(j)]);
        kloc1_cond = grid.local_of(qmap.idx[k1]);
        kloc2_cond = grid.local_of(qmap.idx[k2]);
        if (kloc1_cond >= grid.need.size() || kloc2_cond >= grid.need.size())
          throw std::runtime_error("finite-Q partner of a tile k-point is not resident; "
                                   "the pair grid did not widen `need` correctly");
      }
      const bool has_umklapp_cond = (Gumk_cond[0] || Gumk_cond[1] || Gumk_cond[2]);

      // 7c. Valence pass: every M_vv'(G) is condensed as soon as it is built,
      //       x_vv'(G)  = conj(M_vv'(G)) v(q+G)            on the sphere
      //       t_vv'(r)  = sum_G' eps^-1(row r, G') x_vv'(G')   at the stored rows
      //       t0_vv'(r) = eps^-1(row r, G_h) x_vv'(G_h)         the head column
      //     and only x, t, t0 (and M_vv'(G_h)) survive into the (c,c') pass.
      if (has_umklapp) build_umklapp_phase(Gumk, ifft3, phase_r);
      for (size_t iv = 0; iv < nv; ++iv) {
        for (size_t jv = 0; jv < nv; ++jv) {
          const auto u_v1 = unkr.at(kloc1, v0 + iv);
          const auto u_v2 = unkr.at(kloc2, v0 + jv);
          timer.lap(Section::unkr_v);
          build_formfactor(u_v1, u_v2, has_umklapp, phase_r, M_box_raw, ifft3,
                           bkt::raw(gkeep_d), ng_keep, M_vv_raw);
          timer.lap(Section::formfactor_v);
          M_vv_head(iv,jv) = bkt::get(M_vv_raw + ihead_keep);
          cplx* x = &x_vv(iv,jv,0);
          bkt::conj_mul_real(M_vv_raw, vqg_sphere, x, ng_sphere);
          // x_box is x scattered to the box for the sparse product; outside the
          // sphere it stays zero from allocation, and v = 0 there exactly.
          bkt::scatter_idx(x, bkt::raw(gkeep_d), ng_sphere, x_box_raw);
          cplx* t  = &t_vv(iv,jv,0);
          cplx* t0 = &t0_vv(iv,jv,0);
          bkt::spmv_csr(bkt::raw(eps_rowptr_d), bkt::raw(eps_cols_d), bkt::raw(eps_vals_d), x_box_raw, t, nrow);
          const cplx x_head = bkt::get(x_box_raw + ihead_box);
          bkt::scale_vec(bkt::raw(eps_colh_d), x_head, t0, nrow);       // t0(r) = eps^-1(r, G_h) x(G_h)
          bkt::gather_idx(x_box_raw, bkt::raw(eps_rows_d), nrow, &x_vv_rows(iv,jv,0));
          timer.lap(Section::condense);
        }
      }

      // 7d. Conduction pass: each M_cc'(G) meets every stored (x, t, t0) once.
      //       Kd = prefactor * sum_{G,G'} M_cc'(G) W(G,G') conj(M_vv'(G'))
      //     with W split into the bare term over the sphere complement of the
      //     stored rows, and the head / wing / body regions of eps^-1 v. The
      //     contractions of a whole tile against all (v,v') are one batched
      //     call each; the per-element assembly reads the results on the host.
      for (size_t iv = 0; iv < nv; ++iv)
        for (size_t jv = 0; jv < nv; ++jv) {
          t_head(iv,jv)  = bkt::get(&t_vv(iv,jv,ihead_row));
          t0_head(iv,jv) = bkt::get(&t0_vv(iv,jv,ihead_row));
        }
      if (has_umklapp_cond) build_umklapp_phase(Gumk_cond, ifft3, phase_r);
      for (size_t tile_begin = 0; tile_begin < ncc; tile_begin += ncc_tile) {
        const size_t tile_end = std::min(tile_begin + ncc_tile, ncc);
        const size_t ntile = tile_end - tile_begin;
        for (size_t p = tile_begin; p < tile_end; ++p) {
          const size_t ic = p / nc, jc = p % nc;
          const auto u_c1 = unkr.at(kloc1_cond, c0 + ic);
          const auto u_c2 = unkr.at(kloc2_cond, c0 + jc);
          timer.lap(Section::unkr_c);
          build_formfactor(u_c1, u_c2, has_umklapp_cond, phase_r, M_box_raw, ifft3,
                           bkt::raw(gkeep_d), ng_keep, &M_cc_tile(p - tile_begin, 0));
          M_cc_head_h[p - tile_begin] = bkt::get(&M_cc_tile(p - tile_begin, ihead_keep));
          timer.lap(Section::formfactor_c);
        }
        // bare_sphere[p][vv'] = sum_{G in sphere} M_cc'(G) x_vv'(G)
        // bare_rows[p][vv']   = sum_r M_cc'(G_r) x_vv'(G_r)          (eps^-1 = delta off the rows)
        // wing[p][vv']        = sum_{r != r_h} M_cc'(G_r) t0_vv'(r)
        // body[p][vv']        = sum_{r != r_h} M_cc'(G_r) (t - t0)_vv'(r)
        bkt::cdotu_batch(&M_cc_tile(0,0), ng_keep_pad, ntile,
                         &x_vv(0,0,0), ng_sphere, nvv, ng_sphere, bkt::raw(bare_sphere_d));
        bkt::cdotu_gather_batch(&M_cc_tile(0,0), ng_keep_pad, ntile, bkt::raw(wrow_keep_d),
                                &x_vv_rows(0,0,0), nrow_max, nvv, nrow, bkt::raw(bare_rows_d));
        bkt::region_sums_batch(&M_cc_tile(0,0), ng_keep_pad, ntile, bkt::raw(wrow_keep_d),
                               &t_vv(0,0,0), &t0_vv(0,0,0), nrow_max, nvv,
                               nrow, ihead_row, bkt::raw(wing_d), bkt::raw(body_d));
        timer.lap(Section::contract);
        bkt::copy(bare_sphere_d.begin(), bare_sphere_d.begin() + ntile*nvv, bare_sphere_h.data());
        bkt::copy(bare_rows_d.begin(),   bare_rows_d.begin()   + ntile*nvv, bare_rows_h.data());
        bkt::copy(wing_d.begin(),        wing_d.begin()        + ntile*nvv, wing_h.data());
        bkt::copy(body_d.begin(),        body_d.begin()        + ntile*nvv, body_h.data());
        timer.lap(Section::copy_out);

        for (size_t p = tile_begin; p < tile_end; ++p) {
          const size_t ic = p / nc, jc = p % nc;
          const cplx M_cc_head = M_cc_head_h[p - tile_begin];
          for (size_t iv = 0; iv < nv; ++iv) {
            for (size_t jv = 0; jv < nv; ++jv) {
              const size_t e = (p - tile_begin) * nvv + iv * nv + jv;
              // head = M_cc'(G_h) t0(r_h); at q = 0 with head_average the bare
              // W(0;0,0) is replaced by its mini-BZ average.
              cplx head = M_cc_head * t0_head(iv,jv);
              if (head_average && eps_q.is_q0)
                head = M_cc_head * std::conj(M_vv_head(iv,jv)) * W_head_avg;
              // wing = M_cc'(G_h) (t - t0)(r_h) + sum_{r != r_h} M_cc'(G_r) t0(r)
              // body = sum_{r != r_h} M_cc'(G_r) (t - t0)(r) + bare_sphere - bare_rows
              cplx wing = M_cc_head * (t_head(iv,jv) - t0_head(iv,jv));
              wing += wing_h[e];
              cplx body = body_h[e];
              body += bare_sphere_h[e] - bare_rows_h[e];
              if (drop_q0_wing && eps_q.is_q0) wing = cplx(0.0, 0.0);

              Kd_head(i1,i2,iv,ic,jv,jc) = prefactor * head;
              Kd_wing(i1,i2,iv,ic,jv,jc) = prefactor * wing;
              Kd_body(i1,i2,iv,ic,jv,jc) = prefactor * body;
            }
          }
        }
        timer.lap(Section::assemble);
      }

      ledger.finished(i1, i2);
      timer.lap(Section::save);
      if (ledger.stopped()) break;

    }  // pairs of this q

    // Revert this q's keep-list extension.
    for (const size_t g : gkeep_added) keep_index_of[g] = -1;
    gkeep.resize(ng_sphere);
    if (ledger.stopped()) break;
  }  // q

  // 8. What the run did.
  const size_t n_left = ledger.close(MPI_COMM_WORLD);
  timer.report(unkr, MPI_COMM_WORLD);
  size_t n_umklapp_total = 0;
  MPI_Reduce(&n_umklapp, &n_umklapp_total, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::cout << "    umklapp: " << n_umklapp_total << " pairs of this run had Gumk != 0\n";
  if (n_left > 0) return;

  // 9. Collect the tiles on rank 0 and write Kd = head + wing + body.
  const size_t nel_root = (rank == 0) ? nel_full : 0;       // the full kernel lives on rank 0 only
  std::vector<cplx> Kd_head_full_raw(nel_root), Kd_wing_full_raw(nel_root);
  std::vector<cplx> Kd_body_full_raw(nel_root), Kd_total_raw(nel_root);
  collect_kernel_tiles(Kd_head_raw.data(), nel_tile, Kd_head_full_raw.data(), grid, nk, nvc2, rank, size);
  collect_kernel_tiles(Kd_wing_raw.data(), nel_tile, Kd_wing_full_raw.data(), grid, nk, nvc2, rank, size);
  collect_kernel_tiles(Kd_body_raw.data(), nel_tile, Kd_body_full_raw.data(), grid, nk, nvc2, rank, size);

  if (rank == 0) {
    for (size_t i = 0; i < nel_full; ++i)
      Kd_total_raw[i] = Kd_head_full_raw[i] + Kd_wing_full_raw[i] + Kd_body_full_raw[i];
    std::cout << "\n    Writing BSE direct kernel to kd.bkt.h5\n";
    bkt::write_kd("kd.bkt.h5", Kd_head_full_raw.data(), Kd_wing_full_raw.data(),
                  Kd_body_full_raw.data(), Kd_total_raw.data(),
                  nk, nv, nc, cfg.val_bnd_min, cfg.cond_bnd_min,
                  cfg.bare_coulomb_cutoff, cfg.q0_wing);
  }
  ledger.remove_parts(MPI_COMM_WORLD);
}

} // namespace bkt
