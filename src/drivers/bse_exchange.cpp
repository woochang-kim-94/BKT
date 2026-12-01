#include <mpi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "bkt/drivers/bse_exchange.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/dvec.hpp"
#include "bkt/fft/fftw.hpp"
#include "bkt/vcoul_generator.hpp"
#include "bkt/bkt_io.hpp"
#include "bkt/math_utils.hpp"
#include "bkt/kernel_tiles.hpp"
#include "bkt/pair_ledger.hpp"
#include "bkt/section_timer.hpp"

namespace bkt {

namespace {

/**
 * @brief Form factors of one k-point on the sphere, for the transitions
 *        p = iv*nc + ic in [p_begin, p_end):
 *
 *   M_vc(k, G) = <v,k| e^{-i(Q+G).r} |c,k+Q> = FFT_-[ sum_pol conj(u^pol_vk(r)) u^pol_c,k+Q(r) e^{-i G0.r} ]
 *
 * into M_out (p_end - p_begin, ng_sphere). The stored conduction state sits
 * at idx(k) with k+Q = k_idx + U, so its periodic part carries
 * u_{c,k+Q} = e^{-i U.r} u_{c,idx(k)}: G0 = +U (formalism 11.2). At Q = 0,
 * G0 = 0.
 */
struct FormFactorVC {
  UnkrCache& unkr;
  const PairGrid& grid;
  const FiniteQMap& qmap;
  const bkt::fft::FFTDriver& fft3_r2g;
  size_t v0, c0, nc, npol, nr1, nr2, nr3;
  cplx* M_box;                          // (nr1, nr2, nr3) staging
  cplx *phase_r1, *phase_r2, *phase_r3; // e^{-i G0.r}, factorised
  const size_t* gkeep;                  // the sphere, as an index list
  size_t ng_sphere;

  void build(size_t ik, size_t p_begin, size_t p_end, cplx* M_out) const {
    const size_t nfft = nr1 * nr2 * nr3;
    const size_t gk = grid.need[ik];
    const size_t kloc_cond = qmap.trivial ? ik : grid.local_of(qmap.idx[gk]);
    if (kloc_cond >= grid.need.size())
      throw std::runtime_error("finite-Q partner of a local k-point is not resident; "
                               "the pair grid did not widen `need` correctly");
    int Gumk[3] = {0, 0, 0};
    if (!qmap.trivial)
      for (int j = 0; j < 3; ++j) Gumk[j] = qmap.umk[gk][size_t(j)];
    const bool has_umklapp = (Gumk[0] || Gumk[1] || Gumk[2]);
    if (has_umklapp) {
      bkt::phase_table(Gumk[0], nr1, phase_r1);
      bkt::phase_table(Gumk[1], nr2, phase_r2);
      bkt::phase_table(Gumk[2], nr3, phase_r3);
    }
    for (size_t p = p_begin; p < p_end; ++p) {
      const size_t iv = p / nc, ic = p % nc;
      // M_box(r) = sum_pol conj(u_vk(r)) u_c,k+Q(r)
      const auto u_v = unkr.at(ik, v0+iv);
      const auto u_c = unkr.at(kloc_cond, c0+ic);
      bkt::conj_mul_to_tmp(&u_v(0,0), &u_c(0,0), M_box, nfft);
      for (size_t ip = 1; ip < npol; ++ip)
        bkt::conj_mul_acc_to_tmp(&u_v(ip,0), &u_c(ip,0), M_box, nfft);
      if (has_umklapp) bkt::phase_apply(M_box, phase_r1, phase_r2, phase_r3, nr1, nr2, nr3);
      // M_vc(k, G) = FFT_-[ M_box ], compressed onto the sphere
      fft3_r2g.exec(M_box, M_box, 1.0);
      bkt::gather_idx(M_box, gkeep, ng_sphere, M_out + (p - p_begin) * ng_sphere);
    }
  }
};

// Sections of the pair loop, for the timer.
struct Section { enum : size_t { formfactor_vc, contract, copy_out, save }; };
const std::vector<std::string> section_names = {
  "u(r) + M_vc product + FFT", "batched contractions", "copy-out", "save to kx.parts" };

} // namespace

void run_bse_exchange(const Config& cfg,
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
  const size_t nbnd = cfg.nbnd;
  const size_t npol = cfg.npol;
  const size_t nk   = kpts.nk;

  // 1. Band windows: inclusive 1-based in the input, 0-based here, relative
  //    to the band window that was read (cfg.band_offset).
  if (cfg.val_bnd_min == 0 || cfg.cond_bnd_min == 0) {
    throw std::runtime_error("bse_exchange requires val_bands and cond_bands, "
                             "e.g. \"val_bands = 45 46\" and \"cond_bands = 47 48\"");
  }
  const size_t b0 = cfg.band_offset;
  if (cfg.val_bnd_min <= b0 || cfg.cond_bnd_min <= b0 ||
      cfg.val_bnd_max - b0 > nbnd || cfg.cond_bnd_max - b0 > nbnd) {
    if (rank == 0)
      std::cerr << "    band window is not inside the bands that were read\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const size_t v0 = cfg.val_bnd_min  - 1 - b0, nv = cfg.val_bnd_max  - cfg.val_bnd_min  + 1;
  const size_t c0 = cfg.cond_bnd_min - 1 - b0, nc = cfg.cond_bnd_max - cfg.cond_bnd_min + 1;

  // This rank's tile of (k1, k2) pairs; kloc indexes the resident k-points.
  const size_t nrow_t = grid.rows.size(), ncol_t = grid.cols.size(), nkloc = grid.need.size();
  std::vector<size_t> kloc_row(nrow_t), kloc_col(ncol_t);
  for (size_t i = 0; i < nrow_t; ++i) kloc_row[i] = grid.local_of(grid.rows[i]);
  for (size_t i = 0; i < ncol_t; ++i) kloc_col[i] = grid.local_of(grid.cols[i]);

  if (rank == 0) {
    std::cout << "    Starting BSE exchange kernel\n";
    std::cout << "      valence  bands " << cfg.val_bnd_min  << ".." << cfg.val_bnd_max
              << "  (nv = " << nv << ")\n";
    std::cout << "      conduction bands " << cfg.cond_bnd_min << ".." << cfg.cond_bnd_max
              << "  (nc = " << nc << ")\n";
  }

  // 2. Bare Coulomb vbar(G) = v(Q + G) and the G-sphere.
  //    The exchange momentum transfer is the exciton momentum Q (formalism
  //    11.2): the transition density conj(psi_v) psi_c carries Q whichever
  //    side the label shift sits on. At Q = 0 the head v(G=0) is zeroed; at
  //    Q != 0 |Q+G| never vanishes and the head is kept.
  const bkt::Trunc trunc = bkt::trunc_from(cfg.truncation);
  const double zc = (trunc == bkt::Trunc::slab) ? bkt::slab_zc(latt.avec) : 0.0;
  auto gvecs_FFT = bkt::Gvectors(latt, cfg.FFTgrid);
  auto gvecs_bohr = gvecs_FFT.bohr();
  std::array<double,3> Q_bohr{0.0, 0.0, 0.0};          // exciton momentum, Bohr^-1
  for (int a = 0; a < 3; ++a)
    for (int j = 0; j < 3; ++j)
      Q_bohr[size_t(a)] += qmap.shift[size_t(j)] * latt.bvec[size_t(j)][size_t(a)];
  const bool Q_zero = (Q_bohr[0] == 0.0 && Q_bohr[1] == 0.0 && Q_bohr[2] == 0.0);
  const VcoulAt vbar_at{Q_bohr[0], Q_bohr[1], Q_bohr[2], /*vq0=*/0.0, trunc == bkt::Trunc::slab, zc, Q_zero};

  // The G-sum is cut at |Q + G|^2 <= bare_coulomb_cutoff (Ry), the argument
  // v is evaluated at; BerkeleyGW's ecutg. The kept G are listed in gkeep and
  // only they are ever read, so the form factors are stored on the sphere.
  std::vector<size_t> gkeep;
  if (cfg.bare_coulomb_cutoff > 0.0) {
    gkeep.reserve(nfft / 8);
    for (size_t ig = 0; ig < nfft; ++ig) {
      const double qx = Q_bohr[0] + gvecs_bohr(ig,0);
      const double qy = Q_bohr[1] + gvecs_bohr(ig,1);
      const double qz = Q_bohr[2] + gvecs_bohr(ig,2);
      const double qg2 = qx*qx + qy*qy + qz*qz;
      if (!(qg2 > cfg.bare_coulomb_cutoff)) gkeep.push_back(ig);
    }
  } else {
    gkeep.resize(nfft);
    for (size_t ig = 0; ig < nfft; ++ig) gkeep[ig] = ig;
  }
  const size_t ng_sphere = gkeep.size();
  if (rank == 0) {
    std::cout << "      bare Coulomb cutoff: ";
    if (cfg.bare_coulomb_cutoff > 0.0)
      std::cout << cfg.bare_coulomb_cutoff << " Ry  (" << ng_sphere << " of " << nfft << " G kept)\n";
    else
      std::cout << "none (full FFT box, " << nfft << " G)\n";
    std::cout << std::endl;
  }

  // 3. Buffers, allocated once for the run. Every buffer a primitive touches
  //    is a bkt::dvec (device-resident in the CUDA build).
  //    Two residencies of the form factors (vc_tile, chosen by the planner):
  //    resident -- M_vc(k, G) of every k this rank's pairs start from, built
  //    once, and a pair loop without transforms; tiled -- per pair, nstore
  //    form factors of k1 held while those of k2 pass through ntile at a time.
  const size_t nvc      = nv * nc;
  const size_t nvc2     = nvc * nvc;
  const size_t nel_full = nk * nk * nvc2;
  const size_t nel_tile = nrow_t * ncol_t * nvc2;
  const bool   resident = (cfg.vc_tile == 0);
  const size_t nstore   = (resident || cfg.vc_store == 0) ? nvc : std::min(cfg.vc_store, nvc);
  const size_t ntile    = resident ? nvc : std::min(cfg.vc_tile, nvc);
  bkt::dvec<size_t> gkeep_d(ng_sphere);                 // the sphere, as an index list
  bkt::dvec<double> gvecs_bohr_d(3*nfft);               // (nfft, 3) G in Bohr^-1
  bkt::dvec<double> vbar_d(nfft);                       // vbar(G) = v(Q+G) on the box
  bkt::dvec<double> vbar_sphere_d(ng_sphere);           // vbar on the sphere
  bkt::dvec<cplx>   Mvc_d(resident ? nkloc * nvc * ng_sphere : 0);   // resident: M_vc(k, G), (nkloc, nv*nc, ng_sphere)
  bkt::dvec<cplx>   M_store_d(resident ? 0 : nstore * ng_sphere);    // tiled: M_vc(k1, G), (nstore, ng_sphere)
  bkt::dvec<cplx>   M_tile_d(resident ? 0 : ntile * ng_sphere);      // tiled: M_v'c'(k2, G), (ntile, ng_sphere)
  bkt::dvec<cplx>   M_box_d(nfft);                      // (nr1, nr2, nr3) staging
  bkt::dvec<cplx>   phase_r1_d(nr1), phase_r2_d(nr2), phase_r3_d(nr3);   // e^{-i G0.r}, factorised
  double* vbar_sphere = bkt::raw(vbar_sphere_d);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn> Mvc(bkt::raw(Mvc_d), nkloc, nvc, ng_sphere);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> M_store(bkt::raw(M_store_d), nstore, ng_sphere);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> M_tile(bkt::raw(M_tile_d), ntile, ng_sphere);
  // The tile is assembled on the host, one contraction result at a time
  // (WK: batched contraction writing the tile on the device, gpu notes 5.4).
  std::vector<cplx> Kx_raw(nel_tile);                   // this rank's tile
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn>
    Kx(Kx_raw.data(), nrow_t, ncol_t, nvc, nvc);        // (k1, k2, vc, v'c')
  std::vector<cplx> Kx_full_raw((rank == 0) ? nel_full : 0);   // the full kernel lives on rank 0 only
  bkt::dvec<cplx>   Kx_block_d(nstore * ntile);         // one batched contraction, (nstore, ntile)
  std::vector<cplx> Kx_block_h(nstore * ntile);         // the same, copied out
  bkt::copy(gkeep.begin(), gkeep.end(), gkeep_d.begin());
  bkt::copy(gvecs_FFT.bohr_data(), gvecs_FFT.bohr_data() + 3*nfft, gvecs_bohr_d.begin());
  bkt::vcoul_box(bkt::raw(gvecs_bohr_d), nfft, vbar_at, bkt::raw(vbar_d));   // vbar(G) = v(Q+G)
  bkt::gather_idx(bkt::raw(vbar_d), bkt::raw(gkeep_d), ng_sphere, vbar_sphere);

  const double dvol = latt.vol / double(nfft);   // real-space volume element, per FFT
  const double inv_vol = 1.0 / latt.vol;
  const double prefactor = dvol * dvol * inv_vol;
  auto fft3_r2g = bkt::fft::FFTDriver(nr1, nr2, nr3, -1, bkt::omp_threads(), bkt::fft::plan_flags(cfg.fft_plan));
  const FormFactorVC formfactor{unkr, grid, qmap, fft3_r2g, v0, c0, nc, npol, nr1, nr2, nr3,
                                bkt::raw(M_box_d), bkt::raw(phase_r1_d), bkt::raw(phase_r2_d),
                                bkt::raw(phase_r3_d), bkt::raw(gkeep_d), ng_sphere};
  if (rank == 0 && !resident)
    std::cout << std::format("      (v,c) tiled: {0} of {1} form factors of k1 held, those of k2 "
                             "in tiles of {2}\n\n", nstore, nvc, ntile);

  // 4. Restart. Finished pairs are saved in kx.parts as the run goes; the
  //    pairs found there, of this same calculation, are read back into the
  //    tile and left out of the pair loop.
  PairLedger ledger("kx.parts", cfg, /*with_screening=*/false, {"Kx"}, {Kx_raw.data()},
                    grid, nk, nvc2, MPI_COMM_WORLD);

  SectionTimer timer(section_names);
  ledger.start();
  timer.start();

  if (resident) {
    // 5. Form factors resident. M_vc(k, G) on the sphere, for every k this
    //    rank's pairs start from: one FFT per (k, v, c). The rest of `need`
    //    is resident only as a k+Q partner.
    std::vector<size_t> k_to_build(kloc_row);
    k_to_build.insert(k_to_build.end(), kloc_col.begin(), kloc_col.end());
    std::sort(k_to_build.begin(), k_to_build.end());
    k_to_build.erase(std::unique(k_to_build.begin(), k_to_build.end()), k_to_build.end());
    if (ledger.n_todo() == 0) k_to_build.clear();
    for (const size_t ik : k_to_build) formfactor.build(ik, 0, nvc, &Mvc(ik, 0, 0));
    timer.lap(Section::formfactor_vc);

    //    Pair loop. No FFTs. All (v,c) x (v',c') of a pair in one batched call:
    //      Kx(k1,k2,v,c,v',c') = dvol^2/vol * sum_G conj(M_vc(k1,G)) vbar(G) M_v'c'(k2,G)
    ledger.start();
    for (size_t ipair = 0; ipair < nrow_t * ncol_t && !ledger.stopped(); ++ipair) {
      const size_t i1 = ipair / ncol_t, i2 = ipair % ncol_t;
      if (ledger.done(i1, i2)) continue;
      bkt::contract_conjl_batch(&Mvc(kloc_row[i1], 0, 0), ng_sphere, nvc,
                                &Mvc(kloc_col[i2], 0, 0), ng_sphere, nvc,
                                vbar_sphere, prefactor, ng_sphere, bkt::raw(Kx_block_d));
      timer.lap(Section::contract);
      bkt::copy(Kx_block_d.begin(), Kx_block_d.end(), &Kx(i1, i2, 0, 0));   // (v,c,v',c') row-major, as stored
      timer.lap(Section::copy_out);
      ledger.finished(i1, i2);
      timer.lap(Section::save);
    }
  } else {
    // 5. Form factors tiled. For each k1 and each store of its form factors,
    //    every k2 passes through in tiles:
    //      Kx(k1,k2,vc,v'c') = dvol^2/vol * sum_G conj(M_vc(k1,G)) vbar(G) M_v'c'(k2,G)
    //    for vc in the store and v'c' in the tile. A pair is finished when
    //    the last store of its k1 has met it.
    for (size_t i1 = 0; i1 < nrow_t && !ledger.stopped(); ++i1) {
      bool row_done = true;
      for (size_t i2 = 0; i2 < ncol_t; ++i2) row_done = row_done && ledger.done(i1, i2);
      if (row_done) continue;
      for (size_t a_begin = 0; a_begin < nvc && !ledger.stopped(); a_begin += nstore) {
        const size_t a_end = std::min(a_begin + nstore, nvc), na = a_end - a_begin;
        formfactor.build(kloc_row[i1], a_begin, a_end, &M_store(0, 0));
        timer.lap(Section::formfactor_vc);
        for (size_t i2 = 0; i2 < ncol_t && !ledger.stopped(); ++i2) {
          if (ledger.done(i1, i2)) continue;
          for (size_t b_begin = 0; b_begin < nvc; b_begin += ntile) {
            const size_t b_end = std::min(b_begin + ntile, nvc), nb = b_end - b_begin;
            formfactor.build(kloc_col[i2], b_begin, b_end, &M_tile(0, 0));
            timer.lap(Section::formfactor_vc);
            bkt::contract_conjl_batch(&M_store(0, 0), ng_sphere, na, &M_tile(0, 0), ng_sphere, nb,
                                      vbar_sphere, prefactor, ng_sphere, bkt::raw(Kx_block_d));
            timer.lap(Section::contract);
            bkt::copy(Kx_block_d.begin(), Kx_block_d.begin() + na * nb, Kx_block_h.data());
            for (size_t a = 0; a < na; ++a)
              std::copy_n(&Kx_block_h[a * nb], nb, &Kx(i1, i2, a_begin + a, b_begin));
            timer.lap(Section::copy_out);
          }
          if (a_end == nvc) {
            ledger.finished(i1, i2);
            timer.lap(Section::save);
          }
        }
      }
    }
  }

  // 6. What the run did.
  const size_t n_left = ledger.close(MPI_COMM_WORLD);
  timer.report(unkr, MPI_COMM_WORLD);
  if (n_left > 0) return;

  // 7. Collect the tiles on rank 0 and write Kx(k1, k2, v, c, v', c').
  collect_kernel_tiles(Kx_raw.data(), nel_tile, Kx_full_raw.data(), grid, nk, nvc2, rank, size);
  if (rank == 0) {
    std::cout << "\n    Writing BSE exchange kernel to kx.bkt.h5\n";
    bkt::write_kx("kx.bkt.h5", Kx_full_raw.data(), nk, nv, nc,
                  cfg.val_bnd_min, cfg.cond_bnd_min, cfg.bare_coulomb_cutoff);
  }
  ledger.remove_parts(MPI_COMM_WORLD);
}

} // namespace bkt
