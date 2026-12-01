#pragma once
#include <mpi.h>
#include <chrono>
#include <format>
#include <iostream>
#include <string>
#include <vector>
#include "bkt/dvec.hpp"
#include "bkt/unkr_cache.hpp"

namespace bkt {

/**
 * @brief Wall time of a loop by section, accumulated on this rank.
 *
 * lap(s) charges the time since the previous mark to section s, so a loop
 * body is timed by one call at the end of each step. On the device it waits
 * for the queue first: the time lands on the section that issued the work.
 */
class SectionTimer {
public:
  explicit SectionTimer(std::vector<std::string> names)
    : names_(std::move(names)), seconds_(names_.size(), 0.0) {}

  void start() { bkt::sync(); mark_ = std::chrono::steady_clock::now(); }
  void lap(size_t s) {
    bkt::sync();
    const auto now = std::chrono::steady_clock::now();
    seconds_[s] += std::chrono::duration<double>(now - mark_).count();
    mark_ = now;
  }

  /**
   * @brief Print every section as seconds per rank, mean and maximum over
   *        the ranks, then what the wavefunction cache did inside them:
   *        u(G) read from file, a band of u(G) staged for the kernels,
   *        u(r) fields built. Collective; rank 0 prints.
   */
  void report(const UnkrCache& unkr, MPI_Comm comm) const {
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    std::vector<double> sec(seconds_);
    sec.push_back(unkr.seconds_read());
    sec.push_back(unkr.seconds_stage());
    std::vector<double> sec_sum(sec.size(), 0.0), sec_max(sec.size(), 0.0);
    MPI_Reduce(sec.data(), sec_sum.data(), int(sec.size()), MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(sec.data(), sec_max.data(), int(sec.size()), MPI_DOUBLE, MPI_MAX, 0, comm);
    const unsigned long count[2] = {unkr.misses(), unkr.k_reads()};
    unsigned long count_total[2] = {0, 0};
    MPI_Reduce(count, count_total, 2, MPI_UNSIGNED_LONG, MPI_SUM, 0, comm);
    if (rank != 0) return;

    std::vector<std::string> label(names_);
    label.push_back("  of which u(G) file read");
    label.push_back("  of which u(G) staging");
    std::cout << "    Pair loop by section, s per rank (mean, max over ranks):\n";
    for (size_t s = 0; s < label.size(); ++s)
      std::cout << std::format("      {0:26s} {1:10.3f} {2:10.3f}\n", label[s],
                               sec_sum[s] / double(size), sec_max[s]);
    std::cout << std::format("      u(r) fields built: {0}, k-points read: {1} (all ranks)\n",
                             count_total[0], count_total[1]);
  }

private:
  std::vector<std::string> names_;
  std::vector<double> seconds_;
  std::chrono::steady_clock::time_point mark_;
};

} // namespace bkt
