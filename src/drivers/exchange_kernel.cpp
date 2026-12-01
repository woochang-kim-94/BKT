#include <mpi.h>
#include <chrono>
#include <format>
#include <iostream>
#include "bkt/drivers/exchange_kernel.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/dvec.hpp"
#include "bkt/fft/fftw.hpp"
#include "bkt/vcoul_generator.hpp"
#include "bkt/bkt_io.hpp"
#include "bkt/math_utils.hpp"

namespace bkt {

void run_exchange_kernel(const Config& cfg,
                         const Lattice& latt,
                         const Kpoints& kpts,
                         const Kpoints& qpts,
                         UnkrCache& unkr,
                         int rank,
                         int size)
{
  const size_t nr1 = cfg.FFTgrid[0], nr2 = cfg.FFTgrid[1], nr3 = cfg.FFTgrid[2];
  const size_t nfft = nr1 * nr2 * nr3;
  const size_t nbnd = cfg.nbnd;
  const size_t npol = cfg.npol;
  const size_t nk = kpts.nk, nq = qpts.nk;

  // 1. Setup: bare Coulomb, FFT plans, buffers.
  //      Kexx(k,q,a,b,i,j) = dvol^2/vol * sum_G conj(M_aq,ik(G)) v(k-q+G) M_bq,jk(G)
  //      M_nq,mk(G) = FFT_-[ sum_pol conj(u^pol_nq(r)) u^pol_mk(r) ]
  const double dvol = latt.vol / double(nfft);   // real-space volume element, per FFT
  const double inv_vol = 1.0 / latt.vol;
  const bkt::Trunc trunc = bkt::trunc_from(cfg.truncation);
  const double zc = (trunc == bkt::Trunc::slab) ? bkt::slab_zc(latt.avec) : 0.0;
  auto gvecs_FFT = bkt::Gvectors(latt, cfg.FFTgrid);
  bkt::dvec<double> vqg_d(nfft);          // v(k-q+G) on the box, Ha.Bohr^3
  bkt::dvec<cplx>   Mconj_ai_d(nfft);     // conj(M_aq,ik(G)), (nr1, nr2, nr3)
  bkt::dvec<cplx>   M_bj_d(nfft);         // M_bq,jk(G)
  bkt::dvec<double> gvecs_bohr_d(3*nfft);   // (nfft, 3) G in Bohr^-1
  bkt::copy(gvecs_FFT.bohr_data(), gvecs_FFT.bohr_data() + 3*nfft, gvecs_bohr_d.begin());
  cplx* Mconj_ai_raw = bkt::raw(Mconj_ai_d);
  cplx* M_bj_raw     = bkt::raw(M_bj_d);
  auto fft3_r2g  = bkt::fft::FFTDriver(nr1, nr2, nr3, -1, bkt::omp_threads(), bkt::fft::plan_flags(cfg.fft_plan));  // e^{-iG.r}
  auto ifft3_r2g = bkt::fft::FFTDriver(nr1, nr2, nr3, +1, bkt::omp_threads(), bkt::fft::plan_flags(cfg.fft_plan));  // e^{+iG.r}
  std::vector<cplx> Kexx_raw(nk * nq * nbnd * nbnd * nbnd * nbnd);   // (nk, nq, a, b, i, j)
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> Kexx(Kexx_raw.data(), nk, nq, nbnd, nbnd, nbnd, nbnd);

  if (rank == 0) {
    std::cout << "    Starting EXX tensor computation \n";
  }

  // 2. Pair loop, (k, q) round-robin over ranks.
  const size_t total_pairs = nk * nq;
  for (size_t pair = rank; pair < total_pairs; pair += size) {
    auto t_pair_start = std::chrono::steady_clock::now();
    const size_t ik = pair / nq;
    const size_t iq = pair % nq;
    if (rank == 0) {
      std::cout << "\n";
      std::cout << "    --------------------------------------------------\n";
      std::cout << "    Starting computing Kexx for ik = " << ik+1 << " and iq = " << iq+1 << "\n";
    }
    // v(k-q+G); the momentum transfer is k - q, umklapp is absorbed by the box.
    std::array<double,3> kmq_bohr = {kpts.bohr[ik][0] - qpts.bohr[iq][0],
                                     kpts.bohr[ik][1] - qpts.bohr[iq][1],
                                     kpts.bohr[ik][2] - qpts.bohr[iq][2]};
    const bool kmq_zero = (kmq_bohr[0] == 0.0 && kmq_bohr[1] == 0.0 && kmq_bohr[2] == 0.0);
    bkt::vcoul_box(bkt::raw(gvecs_bohr_d), nfft,
                   VcoulAt{kmq_bohr[0], kmq_bohr[1], kmq_bohr[2], 0.0, trunc == bkt::Trunc::slab, zc, kmq_zero},
                   bkt::raw(vqg_d));

    for (size_t a = 0; a < nbnd; a++ ) {
      for (size_t i = 0; i < nbnd; i++) {
        // conj(M_aq,ik(G)) = FFT_+[ sum_pol conj(u_ik(r)) u_aq(r) ]  -- the
        // conjugate of the form factor comes out of the opposite-sign FFT
        // of the conjugated product, so no explicit conj() is taken.
        const auto u_ik = unkr.at(ik, i);
        const auto u_aq = unkr.at(iq, a);
        bkt::conj_mul_to_tmp(&u_ik(0,0), &u_aq(0,0), Mconj_ai_raw, nfft);
        for (size_t ip = 1; ip < npol; ip++) {
          bkt::conj_mul_acc_to_tmp(&u_ik(ip,0), &u_aq(ip,0), Mconj_ai_raw, nfft);
        }
        ifft3_r2g.exec(Mconj_ai_raw, Mconj_ai_raw, 1.0);
        for (size_t b = 0; b < nbnd; b++) {
          for (size_t j = 0; j < nbnd; j++) {
            // M_bq,jk(G) = FFT_-[ sum_pol conj(u_bq(r)) u_jk(r) ]
            const auto u_bq = unkr.at(iq, b);
            const auto u_jk = unkr.at(ik, j);
            bkt::conj_mul_to_tmp(&u_bq(0,0), &u_jk(0,0), M_bj_raw, nfft);
            for (size_t ip = 1; ip < npol; ip++) {
              bkt::conj_mul_acc_to_tmp(&u_bq(ip,0), &u_jk(ip,0), M_bj_raw, nfft);
            }
            fft3_r2g.exec(M_bj_raw, M_bj_raw, 1.0);
            // Kexx = dvol^2/vol * sum_G conj(M_aq,ik(G)) v(k-q+G) M_bq,jk(G)
            Kexx(ik,iq,a,b,i,j) = bkt::kexx_elem(Mconj_ai_raw, M_bj_raw, bkt::raw(vqg_d), dvol*dvol*inv_vol, nfft);
          }
        }
      }
    }
    auto t_pair_end = std::chrono::steady_clock::now();
    if (rank == 0) {
      std::cout << "\n";
      std::cout << "    Finished computing Kexx for ik = " << ik+1 << " and iq = " << iq+1 << "\n";
      std::chrono::duration<double> elapsed = t_pair_end - t_pair_start;
      std::cout << std::format("    Time taken: {0:0.3f} seconds", elapsed.count()) << std::endl;
      std::cout << "    --------------------------------------------------\n";
    }
  } // end of pair loop

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::cout << "    Finished EXX tensor loop \n" << std::endl;
  }

  // 3. Every rank holds the full tensor with only its pairs filled; sum onto
  //    rank 0 (disjoint pairs, so the sum places rather than accumulates).
  if (rank == 0) {
    MPI_Reduce(MPI_IN_PLACE, Kexx_raw.data(), nk * nq * nbnd * nbnd * nbnd * nbnd * 2,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  } else {
    MPI_Reduce(Kexx_raw.data(), nullptr, nk * nq * nbnd * nbnd * nbnd * nbnd * 2,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  }

  // 4. Write Kexx(k, q, a, b, i, j).
  if (rank == 0) {
    std::cout << "\n    Writing Kexx tensor to kexx.bkt.h5\n";
    bkt::write_kexx("kexx.bkt.h5", Kexx_raw.data(), nk, nq, nbnd);
  }
}

} // namespace bkt
