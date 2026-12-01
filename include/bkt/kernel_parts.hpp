#pragma once
#include <mpi.h>
#include <H5Cpp.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/git_commit.hpp"


namespace bkt {

/**
 * @brief Finished (k1, k2) pairs of a kernel on disk: saved while the run
 *        goes, found again by the run that continues it.
 *
 * A part file holds n pairs: `pairs` (n, 2), the global k1 and k2, and one
 * dataset per region of shape (n, nvc2, 2), a pair's block exactly as it sits
 * in the kernel. Its attributes say which calculation it belongs to (the
 * fingerprint) and what wrote it (code version, backend). A file is written
 * under a temporary name and renamed when it is closed, so a file with the
 * final name is complete; a run that is killed leaves at most one temporary
 * file per rank, which is never read. A file with the final name that cannot
 * be read as a part file all the same (damaged, or not ours) is ignored and
 * counted, and its pairs are computed again.
 *
 * Files are keyed by pair, not by rank: a run may continue with a different
 * rank count, and a pair found in ANY part file of the same fingerprint is
 * done. Runs only add files. They are removed when the kernel has been
 * written.
 */
class KernelParts {
public:
  static constexpr size_t flush_bytes   = size_t(256) << 20;   // close a file at this size
  static constexpr double flush_seconds = 600.0;                // or this long after the last

  KernelParts(std::string dir, uint64_t fingerprint, size_t nk, size_t nvc2,
              std::vector<std::string> regions, MPI_Comm comm)
    : dir_(std::move(dir)), fingerprint_(fingerprint), nk_(nk), nvc2_(nvc2),
      regions_(std::move(regions)), comm_(comm), pending_(regions_.size())
  {
    MPI_Comm_rank(comm_, &rank_);
    // one tag per run, so files of different runs never share a name
    long long tag = 0;
    if (rank_ == 0) {
      std::filesystem::create_directories(dir_);
      tag = std::chrono::duration_cast<std::chrono::seconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();
    }
    MPI_Bcast(&tag, 1, MPI_LONG_LONG, 0, comm_);
    run_tag_ = tag;
    index();
    last_flush_ = std::chrono::steady_clock::now();
  }

  /** @brief Is the pair in a part file of this calculation? */
  bool has(size_t k1, size_t k2) const { return where_.count(k1 * nk_ + k2) > 0; }
  /** @brief Part files of OTHER calculations found in the directory (ignored). */
  size_t nforeign() const { return nforeign_; }
  /** @brief Files in the directory that could not be read as part files (ignored). */
  size_t nunreadable() const { return nunreadable_; }

  /** @brief Read a saved pair's blocks, one (nvc2) destination per region. */
  void restore(size_t k1, size_t k2, const std::vector<cplx*>& dst) {
    const auto [ifile, row] = where_.at(k1 * nk_ + k2);
    if (ifile != open_file_) {
      file_ = H5::H5File(files_[ifile], H5F_ACC_RDONLY);
      open_file_ = ifile;
    }
    for (size_t r = 0; r < regions_.size(); ++r) {
      H5::DataSet d = file_.openDataSet(regions_[r]);
      H5::DataSpace space = d.getSpace();
      hsize_t off[3] = {hsize_t(row), 0, 0}, count[3] = {1, hsize_t(nvc2_), 2};
      space.selectHyperslab(H5S_SELECT_SET, count, off);
      H5::DataSpace mem(3, count);
      d.read(dst[r], H5::PredType::NATIVE_DOUBLE, mem, space);
    }
  }

  /** @brief Hand over a finished pair; it reaches the disk at the next flush. */
  void save(size_t k1, size_t k2, const std::vector<const cplx*>& src) {
    pending_pairs_.push_back((long long)k1);
    pending_pairs_.push_back((long long)k2);
    for (size_t r = 0; r < regions_.size(); ++r)
      pending_[r].insert(pending_[r].end(), src[r], src[r] + nvc2_);
    const double since = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - last_flush_).count();
    if (pending_bytes() >= flush_bytes || since >= flush_seconds) flush();
  }

  /** @brief Write what is pending as one complete part file. */
  void flush() {
    const size_t n = pending_pairs_.size() / 2;
    if (n == 0) return;
    const std::string name = std::format("{0}/part.{1}.r{2:05d}.{3:05d}.h5",
                                         dir_, run_tag_, rank_, nwritten_);
    const std::string tmp = name + ".tmp";
    {
      H5::H5File f(tmp, H5F_ACC_TRUNC);
      H5::DataSpace sc(H5S_SCALAR);
      f.createAttribute("fingerprint", H5::PredType::NATIVE_UINT64, sc)
       .write(H5::PredType::NATIVE_UINT64, &fingerprint_);
      const unsigned long long nk = nk_, nvc2 = nvc2_;
      f.createAttribute("nk",   H5::PredType::NATIVE_ULLONG, sc).write(H5::PredType::NATIVE_ULLONG, &nk);
      f.createAttribute("nvc2", H5::PredType::NATIVE_ULLONG, sc).write(H5::PredType::NATIVE_ULLONG, &nvc2);
      auto str_attr = [&](const char* key, const std::string& v) {
        H5::StrType st(H5::PredType::C_S1, v.size() + 1);
        f.createAttribute(key, st, sc).write(st, v.c_str());
      };
      str_attr("git_commit", GIT_COMMIT_HASH);
#if defined(BKT_CUDA)
      str_attr("backend", "cuda");
#else
      str_attr("backend", "cpu");
#endif
      const hsize_t pdims[2] = {hsize_t(n), 2};
      f.createDataSet("pairs", H5::PredType::NATIVE_LLONG, H5::DataSpace(2, pdims))
       .write(pending_pairs_.data(), H5::PredType::NATIVE_LLONG);
      const hsize_t dims[3] = {hsize_t(n), hsize_t(nvc2_), 2};
      for (size_t r = 0; r < regions_.size(); ++r)
        f.createDataSet(regions_[r], H5::PredType::NATIVE_DOUBLE, H5::DataSpace(3, dims))
         .write(reinterpret_cast<const double*>(pending_[r].data()), H5::PredType::NATIVE_DOUBLE);
    }
    std::filesystem::rename(tmp, name);
    written_.push_back(name);
    ++nwritten_;
    pending_pairs_.clear();
    for (auto& p : pending_) p.clear();
    last_flush_ = std::chrono::steady_clock::now();
  }

  /**
   * @brief Remove the part files of this calculation, the ones found at the
   *        start and the ones this run wrote on every rank, and the directory
   *        if nothing else is in it. Call on every rank once the kernel is
   *        written.
   */
  void remove_all() {
    std::error_code ec;
    for (const auto& f : written_) std::filesystem::remove(f, ec);
    if (rank_ == 0)
      for (const auto& f : files_) std::filesystem::remove(f, ec);
    MPI_Barrier(comm_);
    if (rank_ == 0) std::filesystem::remove(dir_, ec);   // fails, harmlessly, if not empty
  }

private:
  size_t pending_bytes() const {
    return (pending_pairs_.size() / 2) * regions_.size() * nvc2_ * sizeof(cplx);
  }

  // Rank 0 reads the directory; every rank gets the same table.
  void index() {
    std::vector<long long> table;          // (ifile, k1, k2, row) per saved pair
    std::string names;                     // file names, '\n' separated
    unsigned long long nforeign = 0, nunreadable = 0;
    if (rank_ == 0) {
      // Only the final name: "part.*.h5.tmp" is a file still being written,
      // or the remains of a run killed while writing it.
      std::vector<std::string> found;
      for (const auto& e : std::filesystem::directory_iterator(dir_))
        if (e.path().extension() == ".h5") found.push_back(e.path().string());
      std::sort(found.begin(), found.end());
      long long ifile = 0;
      H5::Exception::dontPrint();
      for (const auto& path : found) {
        uint64_t fp = 0;
        unsigned long long nk = 0, nvc2 = 0;
        std::vector<long long> pairs;
        hsize_t dims[2] = {0, 0};
        bool readable = true;
        try {
          H5::H5File f(path, H5F_ACC_RDONLY);
          f.openAttribute("fingerprint").read(H5::PredType::NATIVE_UINT64, &fp);
          f.openAttribute("nk").read(H5::PredType::NATIVE_ULLONG, &nk);
          f.openAttribute("nvc2").read(H5::PredType::NATIVE_ULLONG, &nvc2);
          H5::DataSet d = f.openDataSet("pairs");
          readable = (d.getSpace().getSimpleExtentNdims() == 2);
          if (readable) d.getSpace().getSimpleExtentDims(dims);
          readable = readable && dims[1] == 2;
          // every region must hold one block per listed pair
          for (size_t r = 0; readable && r < regions_.size(); ++r) {
            H5::DataSpace rs = f.openDataSet(regions_[r]).getSpace();
            hsize_t rd[3] = {0, 0, 0};
            readable = (rs.getSimpleExtentNdims() == 3);
            if (readable) rs.getSimpleExtentDims(rd);
            readable = readable && rd[0] == dims[0] && rd[1] == nvc2 && rd[2] == 2;
          }
          if (readable) {
            pairs.resize(size_t(dims[0]) * 2);
            d.read(pairs.data(), H5::PredType::NATIVE_LLONG);
          }
        } catch (const H5::Exception&) {
          readable = false;
        }
        if (!readable) { ++nunreadable; continue; }
        if (fp != fingerprint_ || nk != nk_ || nvc2 != nvc2_) { ++nforeign; continue; }
        for (size_t i = 0; i < size_t(dims[0]); ++i) {
          table.push_back(ifile); table.push_back(pairs[2*i]);
          table.push_back(pairs[2*i + 1]); table.push_back((long long)i);
        }
        names += path + "\n";
        ++ifile;
      }
    }
    unsigned long long sizes[4] = {table.size(), names.size(), nforeign, nunreadable};
    MPI_Bcast(sizes, 4, MPI_UNSIGNED_LONG_LONG, 0, comm_);
    table.resize(size_t(sizes[0]));
    names.resize(size_t(sizes[1]));
    nforeign_ = size_t(sizes[2]);
    nunreadable_ = size_t(sizes[3]);
    if (!table.empty()) MPI_Bcast(table.data(), int(table.size()), MPI_LONG_LONG, 0, comm_);
    if (!names.empty()) MPI_Bcast(names.data(), int(names.size()), MPI_CHAR, 0, comm_);

    for (size_t b = 0, e; (e = names.find('\n', b)) != std::string::npos; b = e + 1)
      files_.push_back(names.substr(b, e - b));
    for (size_t i = 0; i + 3 < table.size(); i += 4)     // the first file that has a pair wins
      where_.emplace(size_t(table[i+1]) * nk_ + size_t(table[i+2]),
                     std::make_pair(size_t(table[i]), size_t(table[i+3])));
  }

  std::string dir_;
  uint64_t fingerprint_;
  size_t nk_, nvc2_;
  std::vector<std::string> regions_;
  MPI_Comm comm_;
  int rank_{0};
  long long run_tag_{0};
  // found at the start
  std::vector<std::string> files_;
  std::unordered_map<size_t, std::pair<size_t, size_t>> where_;   // pair -> (file, row)
  size_t nforeign_{0}, nunreadable_{0};
  H5::H5File file_;
  size_t open_file_{size_t(-1)};
  // written by this run
  std::vector<long long> pending_pairs_;          // (n, 2)
  std::vector<std::vector<cplx>> pending_;        // per region: (n, nvc2)
  std::vector<std::string> written_;
  size_t nwritten_{0};
  std::chrono::steady_clock::time_point last_flush_;
};

} // namespace bkt
