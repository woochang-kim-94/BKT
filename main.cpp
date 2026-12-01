#include <mpi.h>
#include <ctime>
#include <chrono>
#include <iomanip>
#include <format>
#include <algorithm>
#include <execution>
#include <omp.h>
#include <H5Cpp.h>
#include "bkt/common.hpp"
#include "bkt/input.hpp"
#include "bkt/pairgrid.hpp"
#include "bkt/finiteq.hpp"
#include "bkt/lattice.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/fft/fftw.hpp"
#include "bkt/wavevectors.hpp"
#include "bkt/vcoul_generator.hpp"
#include "bkt/bkt_io.hpp"
#include "bkt/math_utils.hpp"
#include "bkt/unkr_cache.hpp"
#include "bkt/wfc_io.hpp"
#include "bkt/dvec.hpp"
#include "bkt/planner.hpp"
#include "bkt/device.hpp"
#include "bkt/git_commit.hpp"
#include "bkt/epsinv.hpp"
#include "bkt/drivers/exchange_kernel.hpp"
#include "bkt/drivers/bse_exchange.hpp"
#include "bkt/epsmat.hpp"
#include "bkt/drivers/bse_direct.hpp"



template<class Duration>
void print_hms_no_ms(Duration d) {
    using namespace std::chrono;
    auto secs = duration_cast<seconds>(d).count();
    auto h = secs / 3600;
    auto m = (secs % 3600) / 60;
    auto s = secs % 60;
    std::cout << "     Elapsed: "
              << std::setw(2) << std::setfill('0') << h << ':'
              << std::setw(2) << std::setfill('0') << m << ':'
              << std::setw(2) << std::setfill('0') << s << '\n';
}


int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  bkt::bind_device(MPI_COMM_WORLD);
  std::time_t now = std::time(nullptr);
  auto init_time = std::chrono::steady_clock::now();
  if (rank == 0) {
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
  }


  // 1. Read input file
  std::string input_file = (argc > 1) ? argv[1] : "bkt.inp";
  if (rank == 0) {
    std::cout << "     Reading input from: " << input_file << "\n";
  }

  // 1.1 Parse
  bkt::Config cfg = bkt::parse_input(input_file);

  // The BSE drivers touch only the band window, so nbnd is derived here rather
  // than read: whatever the input said would be overwritten anyway. Done before
  // the echo below so what is printed is the window actually used.
  if (cfg.calculation == "bse_exchange" || cfg.calculation == "bse_direct") {
    if (cfg.val_bnd_min == 0 || cfg.cond_bnd_min == 0)
      throw std::runtime_error(cfg.calculation + " requires val_bands and cond_bands");
    const size_t bmin = std::min(cfg.val_bnd_min, cfg.cond_bnd_min);
    const size_t bmax = std::max(cfg.val_bnd_max, cfg.cond_bnd_max);
    cfg.band_offset = bmin - 1;
    cfg.nbnd = bmax - bmin + 1;
  }
  if (rank == 0) {
    std::cout << "     prefix: " << cfg.prefix << "\n";
    std::cout << "     carrier_type: " << cfg.carrier_type << "\n";
    std::cout << "     noncolin: " << std::boolalpha << cfg.noncolin << "\n";
    std::cout << "     npol: " << cfg.npol << "\n";
    std::cout << "     nk: " << cfg.nk << "\n";
    std::cout << "     nbnd: " << cfg.nbnd << "\n";
    std::cout << "     FFT grid: " << cfg.FFTgrid[0] << " " << cfg.FFTgrid[1] << " " << cfg.FFTgrid[2] << "\n";
    std::cout << "     screening_parameter: " << cfg.screening_parameter << "\n";
    std::cout << "     use_saveKexx: " << cfg.use_saveKexx << "\n";
    std::cout << "     debug: " << cfg.debug << "\n";
    std::cout << "     algo: " << cfg.algo << "\n";
    std::cout << "     calculation: " << cfg.calculation << "\n";
    std::cout << "     celldm(1): " << cfg.celldm1 << " (Bohr)\n\n";
    std::cout << "\n";
    std::cout << "     Number of threads: " << bkt::omp_threads() << "\n";
    std::cout << "     Number of MPI processes: " << size << "\n\n";
  }


  // 2. Lattice and k-points
  size_t nr1 = cfg.FFTgrid[0], nr2 = cfg.FFTgrid[1], nr3 = cfg.FFTgrid[2];
  size_t nfft = nr1 * nr2 * nr3;
  bkt::Lattice latt = bkt::Lattice(cfg.avec);
  bkt::Kpoints kpts = bkt::Kpoints(latt, cfg.kpts_crys, cfg.nk);
  // for now we use the same grid for q points
  bkt::Kpoints qpts = bkt::Kpoints(latt, cfg.kpts_crys, cfg.nk);
  if (rank == 0) {
    std::cout << "     CELL_PARAMETERS (Bohr):\n";
    std::cout << std::setprecision(NUM_DIGITS);
    for (int r = 0; r < 3; ++r) {
      std::cout << "     "
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][0]
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][1]
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][2]
      << "\n";
    }
    std::cout << "\n";
  
    std::cout << "     CELL_PARAMETERS (Angstrom):\n";
    std::cout << std::setprecision(NUM_DIGITS);
    for (int r = 0; r < 3; ++r) {
      std::cout << "     "
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][0] * bkt::phys::BOHR2ANG
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][1] * bkt::phys::BOHR2ANG
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.avec[r][2] * bkt::phys::BOHR2ANG
      << "\n";
    }
    std::cout << "\n";

    std::cout << "     RECIPROCAL LATTICE VECTORS (2pi/alat):\n";
    std::cout << std::setprecision(NUM_DIGITS);
    for (int r = 0; r < 3; ++r) {
      std::cout << "     "
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.bvec[r][0] * (latt.alat * 0.5 / bkt::phys::PI)
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.bvec[r][1] * (latt.alat * 0.5 / bkt::phys::PI)
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << latt.bvec[r][2] * (latt.alat * 0.5 / bkt::phys::PI)
      << "\n";
    }
    std::cout << "\n";

    // 2.1 k-grid
    std::cout << "     K_POINTS (crystal coords):\n";
    for (size_t ik = 0; ik < cfg.nk; ik++) {
      std::cout << "     "
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << kpts.crys[ik][0]
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << kpts.crys[ik][1]
      << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
      << kpts.crys[ik][2]
      << "\n";
    }
    std::cout << std::endl;
  }
  
  // 3. Wavefunctions
  // 3.1 Which bands and which k-points this rank needs.
  // A BSE run touches only the band window, so read only that. The reader
  // below skips straight to band_offset, and the drivers index relative to it.
  if (rank == 0 && (cfg.calculation == "bse_exchange" || cfg.calculation == "bse_direct"))
    std::cout << "     reading bands " << cfg.band_offset + 1 << ".."
              << cfg.band_offset + cfg.nbnd << " only\n";
  size_t nbnd = cfg.nbnd; 
  // Spinor wavefunctions carry npol = 2 components per band, stored by QE as
  // [up(ng), dn(ng)] contiguously within each band row. Every array below keeps
  // the component as its own axis, sitting immediately outside the grid axes.
  const size_t npol = cfg.npol;
  // Which k-points this rank actually needs. The BSE drivers split the (k1,k2)
  // pair space over a 2D process grid, so a rank sees only nk/pr + nk/pc of
  // them and its wavefunction footprint FALLS as ranks are added. Drivers that
  // are not pair-decomposed keep every k, which is the old behaviour.
  const bool pair_driver = (cfg.calculation == "bse_exchange" ||
                            cfg.calculation == "bse_direct");
  bkt::PairGrid grid = pair_driver ? bkt::make_pair_grid(cfg.nk, rank, size)
                                   : bkt::make_full_grid(cfg.nk);
  // Finite exciton momentum pairs the valence state at k with the conduction
  // state at k + Q (the literature convention, not BerkeleyGW's valence
  // shift), so a rank needs the k + Q partners of its rows and columns as
  // well. The physical Q is applied unchanged.
  const bkt::FiniteQMap qmap = bkt::make_qmap(kpts, cfg.exciton_Q);
  if (!qmap.trivial && pair_driver) {
    std::vector<size_t> ext = grid.need;
    for (size_t i : grid.need) ext.push_back(qmap.idx[i]);
    std::sort(ext.begin(), ext.end());
    ext.erase(std::unique(ext.begin(), ext.end()), ext.end());
    grid.need = ext;
  }
  const size_t nkloc = grid.need.size();
  std::vector<size_t> unkr_ng(nkloc, 0);        // (nkloc) G-vectors per needed k-point
  if (rank == 0 && !qmap.trivial) {
    size_t nu = 0; for (const auto& u : qmap.umk) if (u[0]||u[1]||u[2]) ++nu;
    std::cout << std::format("     exciton Q = ({0:.9f} {1:.9f} {2:.9f})  [BerkeleyGW "
                             "exciton_Q_shift would be ({3:.9f} {4:.9f} {5:.9f}), its negative; "
                             "note BGW also shifts the OTHER side -- compare via the k -> k+Q "
                             "permutation, formalism 11.1]\n",
                             cfg.exciton_Q[0], cfg.exciton_Q[1], cfg.exciton_Q[2],
                             -cfg.exciton_Q[0], -cfg.exciton_Q[1], -cfg.exciton_Q[2]);
    std::cout << std::format("     valence at k, conduction at k+Q; {0} of {1} k-points "
                             "need an umklapp to close\n", nu, kpts.nk);
  }
  if (rank == 0 && pair_driver) {
    std::cout << std::format("     pair grid {0}x{1}: each rank holds {2} of {3} k-points\n",
                             grid.pr, grid.pc, nkloc, cfg.nk);
  }
  // The wavefunction file is the authoritative store. u_nk(G) is read per
  // k-point on demand into a host pool and u_nk(r) is produced on demand from
  // it; both pools are sized by the planner below.
  bkt::UnkrCache unkr(nkloc, nbnd, npol, nr1, nr2, nr3, latt.vol,
                      [&](size_t kloc, cplx* unkg, int* miller) {
                        bkt::read_unkg(cfg.prefix, grid.need[kloc], cfg.band_offset,
                                       nbnd, npol, unkr_ng[kloc], unkg, miller); },
                      bkt::fft::plan_flags(cfg.fft_plan), bkt::omp_threads());
  // 3.2 Size of u_nk(G) at each needed k-point, from the file headers. Every
  //     rank reads its own k-points; QE stores one file per k-point, so there
  //     is nothing to broadcast and no rank-0 bottleneck.
  for (size_t ikloc = 0; ikloc < nkloc; ikloc++) {
    unkr_ng[ikloc] = bkt::read_ng(cfg.prefix, grid.need[ikloc], cfg.band_offset, nbnd, npol);
    unkr.set_ng(ikloc, unkr_ng[ikloc]);
  }

  // 4. Memory planner. Resolves the capacity keys the input left unset
  //    (cc_tile, u_cache, k_cache, vc_tile, vc_store) from the problem shape
  //    and the memory the job was given. Explicit input values always win.
  //    No capacity changes a bit of the output, which is what licenses an
  //    automatic choice; the plan is printed so the log documents it.
  if (pair_driver || cfg.calculation == "exchange_kernel") {
    const bkt::MemoryPlan plan = bkt::plan_memory(cfg, latt, grid, unkr, rank, MPI_COMM_WORLD);
    unkr.set_capacity(cfg.u_cache, cfg.k_cache);
    if (rank == 0) bkt::print_plan(plan, cfg, unkr);

    // With every k-point resident the files are read now, as one step.
    // The choice is per rank (ranks hold different numbers of k-points), so
    // the collective calls are outside it: every rank must reach them.
    const bool all_resident = (unkr.nkslot() == nkloc);
    if (rank == 0 && all_resident) std::cout << "     Starting reading wavefunctions\n";
    if (all_resident) unkr.preload();
    int n_bounded = all_resident ? 0 : 1, n_bounded_total = 0;
    MPI_Reduce(&n_bounded, &n_bounded_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0 && all_resident)
      std::cout << std::format("     Finished reading wavefunctions ({0:0.1f} MiB of u(G) resident)\n",
                               double(plan.unkg_pool_bytes) / (1024.0*1024.0));
    if (rank == 0)
      std::cout << std::format("     {0} of {1} ranks hold a bounded u(G) pool and read per "
                               "k-point on demand\n\n", n_bounded_total, size);
  }

  // 5. The calculation
  if (cfg.calculation == "exchange_kernel") {
    bkt::run_exchange_kernel(cfg, latt, kpts, qpts, unkr, rank, size);
  } else if (cfg.calculation == "bse_exchange") {
    bkt::run_bse_exchange(cfg, latt, kpts, unkr, grid, qmap, rank, size);
  } else if (cfg.calculation == "bse_direct") {
    bkt::run_bse_direct(cfg, latt, kpts, unkr, grid, qmap, rank, size);
  } else if (cfg.calculation == "eps_check") {
    // Diagnostic: read the dielectric matrices, run the G-index self-check and
    // report. No kernel is computed. Useful on its own when a direct-term
    // comparison disagrees and the question is whether the mapping is at fault.
    if (rank == 0) {
      auto eps = bkt::read_epsmat(cfg.epsmat_file, cfg.eps0mat_file, cfg.FFTgrid, true);
      std::cout << "     epsmat: q-points and matrix dimensions\n";
      for (size_t iq = 0; iq < eps.nq; ++iq) {
        std::cout << std::format("       q{0:<3} = ({1:9.6f} {2:9.6f} {3:9.6f})  nmtx = {4}{5}\n",
                                 iq, eps.qpts[iq][0], eps.qpts[iq][1], eps.qpts[iq][2],
                                 eps.nmtx[iq], eps.is_q0[iq] ? "   [from eps0mat]" : "");
      }
      // every k-k' the kernel will ask for must be present
      size_t missing = 0;
      for (size_t ik = 0; ik < kpts.nk; ++ik)
        for (size_t jk = 0; jk < kpts.nk; ++jk) {
          std::array<double,3> q{kpts.crys[ik][0]-kpts.crys[jk][0],
                                 kpts.crys[ik][1]-kpts.crys[jk][1],
                                 kpts.crys[ik][2]-kpts.crys[jk][2]};
          if (eps.find_q(q) == eps.nq) ++missing;
        }
      std::cout << "     epsmat: k-k' coverage " << (kpts.nk*kpts.nk - missing)
                << "/" << kpts.nk*kpts.nk << " pairs matched\n";
      if (missing) std::cout << "     WARNING: " << missing << " pairs have no epsilon\n";
    }
  } else {
    if (rank == 0) {
      std::cerr << "     Unknown calculation: " << cfg.calculation << "\n";
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
  }



  // Elapsed time in hh:mm:ss
  std::cout << std::noshowpos;
  auto final_time = std::chrono::steady_clock::now();
  auto total_elapsed = final_time - init_time;
  if (rank == 0) {
    print_hms_no_ms(total_elapsed);
  }
  now = std::time(nullptr);
  if (rank == 0) {
    std::cout << "\n\n\n";
    std::cout << "     This run was terminated on: " << std::asctime(std::localtime(&now)) << "\n";
    std::cout << "=------------------------------------------------------------------------------=\n";
    std::cout << "   JOB DONE. \n";
    std::cout << "=------------------------------------------------------------------------------=\n";
  }
  MPI_Finalize();
  return 0;
}
