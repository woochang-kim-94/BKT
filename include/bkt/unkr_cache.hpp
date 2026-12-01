#pragma once
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/dvec.hpp"
#include "bkt/mdspan.hpp"
#include "bkt/fft/fftw.hpp"
#include "bkt/math_utils.hpp"

namespace bkt {

/**
 * @brief Two bounded pools behind one call: u_nk(G) per k-point on the host,
 *        read from the wavefunction file on demand, and the periodic Bloch
 *        functions u_nk(r) on the FFT box, built from it on demand.
 *
 * The authoritative store is the wavefunction file. A k-point's compact
 * u_nk(G), exactly as read, with its FFT-box offsets, occupies one of
 * `k_capacity` host slots (LRU); k_capacity = 0 means one slot per local
 * k-point, all read at setup by preload(). A field
 * u_nk(r) = (1/sqrt(vol)) * FFT_+[u_nk(G) scattered onto the box] is built
 * when a form-factor build asks for it, kept in one of `capacity` slots
 * (LRU, a bkt::dvec so the pool is device-resident in the CUDA build), and
 * rebuilt after eviction; capacity = 0 means one slot per (k, band). To build
 * a field, that one band of u(G) is staged on the device; the u(G) pool
 * itself never leaves the host.
 *
 * The same file through the same plan gives the same field bitwise, so the
 * two capacities decide WHICH reads and transforms run and never a value.
 *
 * A form-factor build holds two fields at once, and LRU never evicts either
 * of the two most recently used, so any capacity >= 2 is safe: the first
 * view stays valid while the second field is produced. Views are otherwise
 * invalidated by later at() calls. The u(G) pool has no such constraint (a
 * field, once built, no longer needs its u(G)), but k_capacity >= 2 keeps
 * the two k-points of a pair from evicting each other.
 *
 * Normalisation: int_cell |u_nk(r)|^2 dr = 1, i.e. the FFT output is scaled
 * by 1/sqrt(vol) elementwise.
 */
class UnkrCache {
public:
  /**
   * @brief Reads k-point kloc from its file into caller-owned storage:
   *        unkg (nbnd, npol, ng) and miller (ng, 3). See bkt::read_unkg.
   */
  using Loader = std::function<void(size_t kloc, cplx* unkg, int* miller)>;

  /**
   * @brief Construct with the local k-count, band window, spinor count, FFT
   *        grid, cell volume (Bohr^3) and the reader. Nothing is allocated
   *        here: the pools are sized by set_capacity(), after set_ng() has
   *        told the cache how large a k-point is and the planner has chosen.
   */
  UnkrCache(size_t nkloc, size_t nbnd, size_t npol,
            size_t nr1, size_t nr2, size_t nr3,
            double vol, Loader load, unsigned plan_flags, int nthreads)
    : nkloc_(nkloc), nbnd_(nbnd), npol_(npol),
      nr1_(nr1), nr2_(nr2), nr3_(nr3), nfft_(nr1 * nr2 * nr3),
      inv_sqrt_vol_(1.0 / std::sqrt(vol)),
      load_(std::move(load)),
      fft_(int(npol), int(nr1), int(nr2), int(nr3), +1, nthreads, plan_flags),
      ng_(nkloc, 0), kslot_of_(nkloc, npos), k_lru_pos_(nkloc)
  {}
  UnkrCache(const UnkrCache&) = delete;
  UnkrCache& operator=(const UnkrCache&) = delete;

  /** @brief Number of G-vectors of local k-point kloc, from its file's header. */
  void set_ng(size_t kloc, size_t ng) {
    assert(unkg_pool_.empty() && "UnkrCache::set_ng after the pools were allocated");
    ng_[kloc] = ng;
    ng_max_ = std::max(ng_max_, ng);
  }

  /**
   * @brief Resolve both capacities (planner or input) and allocate the pools
   *        and the staging buffers. Allocation happens here, at planner time,
   *        never inside the pair loop.
   */
  void set_capacity(size_t capacity, size_t k_capacity) {
    assert(unkr_pool_.empty() && "UnkrCache::set_capacity called twice");
    capacity_ = capacity;
    k_capacity_ = k_capacity;
    nslot_ = nslot();
    if (nslot_ < 2)
      throw std::runtime_error("u_cache must be 0 (unbounded) or >= 2: a form-factor "
                               "build holds two fields at once");
    // u(r) pool of nslot fields, each (npol, nr1, nr2, nr3) row-major.
    unkr_pool_.assign(nslot_ * npol_ * nfft_, cplx(0,0));
    // u(G) pool of nkslot k-points, each (nbnd, npol, ng_max), and their
    // FFT-box offsets (ng_max); host.
    unkg_pool_.assign(nkslot() * nbnd_ * npol_ * ng_max_, cplx(0,0));
    offsets_pool_.assign(nkslot() * ng_max_, 0);
    miller_.assign(ng_max_ * 3, 0);
    // The band being transformed and its k-point's offsets, staged for the kernels.
    unkg_band_d_.assign(npol_ * ng_max_, cplx(0,0));
    offsets_d_.assign(ng_max_, 0);
  }

  /** @brief Read every local k-point now. Only when the u(G) pool holds them all. */
  void preload() {
    assert(nkslot() == nkloc_ && "UnkrCache::preload with a bounded u(G) pool");
    for (size_t kloc = 0; kloc < nkloc_; ++kloc) unkg_slot(kloc);
  }

  /**
   * @brief u_nk(r) for local k-point kloc and band, as a (npol, nfft) view;
   *        spinor component ip is &field(ip, 0). Valid until a later at()
   *        evicts it (see the class note).
   */
  using Field = bkt::mdspan<const cplx, bkt::dyn, bkt::dyn>;
  Field at(size_t kloc, size_t band) { return Field(field_ptr(kloc, band), npol_, nfft_); }

  /** @brief Transforms performed so far; misses() - distinct fields = rebuilds. */
  size_t misses() const { return misses_; }
  /** @brief k-points read from file so far; k_reads() - distinct k-points = re-reads. */
  size_t k_reads() const { return k_reads_; }
  double seconds_read()  const { return seconds_read_; }    // wavefunction files
  double seconds_stage() const { return seconds_stage_; }   // u(G) band to the device
  size_t nslot()  const { return capacity_ == 0 ? nkloc_ * nbnd_ : capacity_; }
  size_t nkslot() const { return k_capacity_ == 0 ? nkloc_ : std::min(k_capacity_, nkloc_); }
  size_t nfields() const { return nkloc_ * nbnd_; }
  size_t nkloc() const { return nkloc_; }
  size_t field_bytes() const { return npol_ * nfft_ * sizeof(cplx); }
  /** @brief Host bytes of one k-point of u(G): coefficients + box offsets. */
  size_t k_bytes() const { return nbnd_ * npol_ * ng_max_ * sizeof(cplx) + ng_max_ * sizeof(size_t); }
  /** @brief Bytes staged for the kernels: one band of u(G) + one k-point's offsets. */
  size_t stage_bytes() const { return npol_ * ng_max_ * sizeof(cplx) + ng_max_ * sizeof(size_t); }

private:
  static constexpr size_t npos = size_t(-1);

  const cplx* field_ptr(size_t kloc, size_t band) {
    assert(!unkr_pool_.empty() && "UnkrCache: capacity never resolved before the first at()");
    const size_t key = kloc * nbnd_ + band;
    auto it = map_.find(key);
    if (it != map_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second.second);   // touch
      return bkt::raw(unkr_pool_) + it->second.first * npol_ * nfft_;
    }
    ++misses_;
    size_t slot;
    if (map_.size() < nslot_) {
      slot = map_.size();
    } else {
      const size_t victim = lru_.back();
      lru_.pop_back();
      slot = map_.at(victim).first;
      map_.erase(victim);
    }
    fill(slot, kloc, band);
    lru_.push_front(key);
    map_.emplace(key, std::make_pair(slot, lru_.begin()));
    return bkt::raw(unkr_pool_) + slot * npol_ * nfft_;
  }

  static size_t wrap_index(int g, size_t n) {
    int m = g % int(n); if (m < 0) m += int(n); return size_t(m);
  }

  // The host slot holding k-point kloc, read from its file if it is not resident.
  size_t unkg_slot(size_t kloc) {
    assert(ng_[kloc] > 0 && "UnkrCache: set_ng never called for this k-point");
    if (kslot_of_[kloc] != npos) {
      k_lru_.splice(k_lru_.begin(), k_lru_, k_lru_pos_[kloc]);   // touch
      return kslot_of_[kloc];
    }
    size_t kslot;
    if (k_lru_.size() < nkslot()) {
      kslot = k_lru_.size();
    } else {
      const size_t victim = k_lru_.back();
      k_lru_.pop_back();
      kslot = kslot_of_[victim];
      kslot_of_[victim] = npos;
      if (kloc_staged_ == victim) kloc_staged_ = npos;
    }
    const auto t0 = std::chrono::steady_clock::now();
    load_(kloc, unkg_pool_.data() + kslot * nbnd_ * npol_ * ng_max_, miller_.data());
    // FFT-box offset of each G: zero-centred Miller index wrapped into
    // [0, nr), row-major (r1, r2, r3) with r3 fastest.
    size_t* offsets = offsets_pool_.data() + kslot * ng_max_;
    for (size_t ig = 0; ig < ng_[kloc]; ++ig) {
      const size_t ix = wrap_index(miller_[3*ig + 0], nr1_);
      const size_t iy = wrap_index(miller_[3*ig + 1], nr2_);
      const size_t iz = wrap_index(miller_[3*ig + 2], nr3_);
      offsets[ig] = (ix * nr2_ + iy) * nr3_ + iz;
    }
    seconds_read_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++k_reads_;
    k_lru_.push_front(kloc);
    k_lru_pos_[kloc] = k_lru_.begin();
    kslot_of_[kloc] = kslot;
    return kslot;
  }

  // One band of u(G), (npol, ng), and its k-point's offsets, onto the device.
  void stage(size_t kloc, size_t band) {
    const size_t kslot = unkg_slot(kloc);
    const size_t ng = ng_[kloc];
    bkt::sync();
    const auto t0 = std::chrono::steady_clock::now();
    // read_unkg's layout is (nbnd, npol, ng) with the file's ng, not ng_max
    const cplx* band_g = unkg_pool_.data() + kslot * nbnd_ * npol_ * ng_max_ + band * npol_ * ng;
    bkt::copy(band_g, band_g + npol_ * ng, unkg_band_d_.begin());
    if (kloc_staged_ != kloc) {
      const size_t* offsets = offsets_pool_.data() + kslot * ng_max_;
      bkt::copy(offsets, offsets + ng, offsets_d_.begin());
      kloc_staged_ = kloc;
    }
    bkt::sync();
    seconds_stage_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // u_nk(r) = inv_sqrt_vol * FFT_+[ u_nk(G) scattered onto the box ], per component
  void fill(size_t slot, size_t kloc, size_t band) {
    cplx* box = bkt::raw(unkr_pool_) + slot * npol_ * nfft_;
    bkt::zero(box, npol_ * nfft_);                          // slots are reused
    const size_t ng = ng_[kloc];
    stage(kloc, band);
    for (size_t ip = 0; ip < npol_; ++ip)
      bkt::scatter_idx(bkt::raw(unkg_band_d_) + ip * ng,
                       bkt::raw(offsets_d_), ng, box + ip * nfft_);
    fft_.exec(box, box, 1.0);
    bkt::scale_inplace(box, inv_sqrt_vol_, npol_ * nfft_);
  }

  size_t nkloc_, nbnd_, npol_, nr1_, nr2_, nr3_, nfft_;
  double inv_sqrt_vol_;
  Loader load_;
  size_t capacity_{0}, k_capacity_{0};
  size_t nslot_{0};
  bkt::fft::BatchFFTDriver fft_;                 // batch over npol components
  std::vector<size_t> ng_;                       // (nkloc) G-vectors per k-point
  size_t ng_max_{0};
  // u(G) pool, host
  std::vector<cplx>   unkg_pool_;                // (nkslot, nbnd, npol, ng_max), compact u(G)
  std::vector<size_t> offsets_pool_;             // (nkslot, ng_max) FFT-box offsets
  std::vector<int>    miller_;                   // (ng_max, 3) scratch of the reader
  std::vector<size_t> kslot_of_;                 // (nkloc) host slot, npos if not resident
  std::list<size_t>   k_lru_;                    // resident k-points, most recent at the front
  std::vector<std::list<size_t>::iterator> k_lru_pos_;
  size_t k_reads_{0};
  double seconds_read_{0.0}, seconds_stage_{0.0};
  // staged for the kernels
  bkt::dvec<cplx>   unkg_band_d_;                // (npol, ng_max) the band being transformed
  bkt::dvec<size_t> offsets_d_;                  // (ng_max) offsets of k-point kloc_staged_
  size_t kloc_staged_{npos};
  // u(r) pool
  bkt::dvec<cplx> unkr_pool_;                    // (nslot, npol, nr1, nr2, nr3)
  std::list<size_t> lru_;                        // most recent at the front
  std::unordered_map<size_t, std::pair<size_t, std::list<size_t>::iterator>> map_;
  size_t misses_{0};
};

} // namespace bkt
