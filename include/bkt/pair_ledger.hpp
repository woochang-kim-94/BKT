#pragma once
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <string>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/input.hpp"
#include "bkt/pairgrid.hpp"
#include "bkt/kernel_parts.hpp"
#include "bkt/fingerprint.hpp"

namespace bkt {

/**
 * @brief Which of this rank's (k1, k2) pairs are done, and what happens when
 *        one is finished.
 *
 * A pair driver holds its results in tiles, one per region of the kernel,
 * each (nrow, ncol, nvc2) over the rank's rows and columns of the pair
 * table. The ledger is given those tiles. At the start it reads back the
 * pairs a previous run of the same calculation left in the part files
 * (KernelParts) and marks them done; the driver skips them. When the driver
 * finishes a pair it says so, and the ledger saves the pair's blocks, counts
 * it, and reports every 5% of rank 0's pairs.
 *
 * max_pairs (input, 0 = no limit) stops the rank after that many pairs of
 * this run, which is how the restart is tested.
 */
class PairLedger {
public:
  /**
   * @param dir      directory of the part files, e.g. "kd.parts"
   * @param regions  dataset name of each tile, e.g. {"Kd_head", "Kd_wing", "Kd_body"}
   * @param tiles    the tiles, one pointer per region, each (nrow, ncol, nvc2)
   */
  PairLedger(const std::string& dir, const Config& cfg, bool with_screening,
             const std::vector<std::string>& regions, std::vector<cplx*> tiles,
             const PairGrid& grid, size_t nk, size_t nvc2, MPI_Comm comm)
    : parts_(dir, shared_fingerprint(cfg, with_screening, comm), nk, nvc2, regions, comm),
      tiles_(std::move(tiles)), grid_(grid), nvc2_(nvc2), max_pairs_(cfg.max_pairs),
      done_(grid.rows.size() * grid.cols.size(), 0)
  {
    MPI_Comm_rank(comm, &rank_);
    const size_t ncol = grid_.cols.size();
    size_t n_found = 0, n_found_total = 0;
    for (size_t ipair = 0; ipair < done_.size(); ++ipair) {
      const size_t i1 = ipair / ncol, i2 = ipair % ncol;
      if (!parts_.has(grid_.rows[i1], grid_.cols[i2])) continue;
      parts_.restore(grid_.rows[i1], grid_.cols[i2], blocks(i1, i2));
      done_[ipair] = 1;
      ++n_found;
    }
    n_todo_ = done_.size() - n_found;
    MPI_Reduce(&n_found, &n_found_total, 1, MPI_UNSIGNED_LONG, MPI_SUM, 0, comm);
    if (rank_ != 0) return;
    if (parts_.nforeign() > 0)
      std::cout << std::format("      restart: {0} part file(s) in {1} belong to another "
                               "calculation and are ignored\n", parts_.nforeign(), dir);
    if (parts_.nunreadable() > 0)
      std::cout << std::format("      restart: {0} file(s) in {1} cannot be read as part "
                               "files and are ignored\n", parts_.nunreadable(), dir);
    if (n_found_total > 0)
      std::cout << std::format("      restart: {0} of {1} pairs found in {2} and not recomputed\n",
                               n_found_total, nk * nk, dir);
  }

  /** @brief Was pair (i1, i2) of this rank's tile finished by an earlier run? */
  bool done(size_t i1, size_t i2) const { return done_[i1 * grid_.cols.size() + i2] != 0; }
  /** @brief Pairs this rank has to compute in this run. */
  size_t n_todo() const { return n_todo_; }
  /** @brief max_pairs reached with pairs left: the driver leaves its loop. */
  bool stopped() const { return stopped_; }

  /** @brief The pair loop begins: the clock of the progress report starts. */
  void start() { t_start_ = std::chrono::steady_clock::now(); }

  /** @brief Pair (i1, i2) is complete in the tiles. */
  void finished(size_t i1, size_t i2) {
    const std::vector<cplx*> b = blocks(i1, i2);
    parts_.save(grid_.rows[i1], grid_.cols[i2], std::vector<const cplx*>(b.begin(), b.end()));
    ++n_new_;
    const size_t n_report = std::max(size_t(1), (n_todo_ + 19) / 20);   // every 5%
    if (rank_ == 0 && (n_new_ % n_report == 0 || n_new_ == n_todo_)) {
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start_).count();
      std::cout << std::format("      progress, rank 0: {0} of {1} pairs ({2:0.0f}%) in {3:0.0f} s, "
                               "{4:0.2f} s per pair, about {5:0.0f} s to go\n", n_new_, n_todo_,
                               100.0 * double(n_new_) / double(n_todo_), el, el / double(n_new_),
                               el / double(n_new_) * double(n_todo_ - n_new_));
    }
    stopped_ = (max_pairs_ > 0 && n_new_ >= max_pairs_ && n_new_ < n_todo_);
  }

  /**
   * @brief The pair loop has ended: what is pending goes to disk and the
   *        ranks agree on what is left. Collective; rank 0 prints.
   * @return pairs left over all ranks; 0 means the kernel is complete.
   */
  size_t close(MPI_Comm comm) {
    parts_.flush();
    MPI_Barrier(comm);
    size_t n_left = n_todo_ - n_new_, n_new_total = 0, n_left_total = 0;
    MPI_Allreduce(&n_new_, &n_new_total,  1, MPI_UNSIGNED_LONG, MPI_SUM, comm);
    MPI_Allreduce(&n_left, &n_left_total, 1, MPI_UNSIGNED_LONG, MPI_SUM, comm);
    if (rank_ == 0) {
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start_).count();
      std::cout << std::format("    Pair loop: {0} pairs in {1:0.3f} s, {2} left\n",
                               n_new_total, el, n_left_total);
      if (n_left_total > 0)
        std::cout << "    Stopped by max_pairs. The finished pairs are saved; "
                     "run again to continue.\n";
    }
    return n_left_total;
  }

  /** @brief The kernel is written: the part files have served. Collective. */
  void remove_parts(MPI_Comm comm) {
    MPI_Barrier(comm);
    parts_.remove_all();
  }

private:
  // rank 0 reads the files the fingerprint samples; every rank gets the value
  static uint64_t shared_fingerprint(const Config& cfg, bool with_screening, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    uint64_t f = (rank == 0) ? fingerprint_kernel(cfg, with_screening) : 0;
    MPI_Bcast(&f, 1, MPI_UINT64_T, 0, comm);
    return f;
  }
  // the (nvc2) block of pair (i1, i2) in each tile
  std::vector<cplx*> blocks(size_t i1, size_t i2) const {
    std::vector<cplx*> b(tiles_.size());
    for (size_t r = 0; r < tiles_.size(); ++r)
      b[r] = tiles_[r] + (i1 * grid_.cols.size() + i2) * nvc2_;
    return b;
  }

  KernelParts parts_;
  std::vector<cplx*> tiles_;            // per region: (nrow, ncol, nvc2)
  const PairGrid& grid_;
  size_t nvc2_;
  size_t max_pairs_;
  std::vector<char> done_;              // (nrow * ncol) finished by an earlier run
  size_t n_todo_{0};
  size_t n_new_{0};                     // pairs finished in this run
  bool stopped_{false};
  int rank_{0};
  std::chrono::steady_clock::time_point t_start_{std::chrono::steady_clock::now()};
};

} // namespace bkt
