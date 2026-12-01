#pragma once
#include <mpi.h>
#include <unistd.h>
#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <format>
#include <iostream>
#include <string>
#include <vector>
#include "bkt/types.hpp"
#include "bkt/input.hpp"
#include "bkt/lattice.hpp"
#include "bkt/wavevectors.hpp"
#include "bkt/pairgrid.hpp"
#include "bkt/epsinv.hpp"
#include "bkt/unkr_cache.hpp"
#if defined(BKT_CUDA)
  #include <cuda_runtime.h>
#endif

namespace bkt {

struct RankBudget {
  size_t bytes;        // per-rank budget, safety factor applied
  int local_ranks;     // ranks sharing this node
  std::string source;  // where the node limit came from
};

/**
 * @brief Per-rank memory budget from the job's ALLOCATION -- never from
 *        instantaneous free memory (free memory is a moving
 *        target, and P ranks that each read it each believe they own the
 *        node). The node limit is what the job was granted: the cgroup limit
 *        Slurm encloses every job in, else SLURM_MEM_PER_NODE, else physical
 *        RAM as the last resort (a capacity, not an availability). Divided
 *        by the ranks actually sharing the node (shared-memory split, no
 *        Slurm dependency), times a safety factor.
 */
inline RankBudget detect_rank_budget(MPI_Comm comm, double safety = 0.85) {
  MPI_Comm shm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
  int lr = 1;
  MPI_Comm_size(shm, &lr);
  MPI_Comm_free(&shm);

  size_t node = 0;
  std::string src;

  // cgroup v2: /proc/self/cgroup is "0::<path>"; the memory limit may sit on
  // an ancestor (Slurm nests job/step cgroups), so walk upwards until a
  // numeric memory.max appears.
  {
    std::ifstream f("/proc/self/cgroup");
    std::string line, path;
    while (std::getline(f, line))
      if (line.rfind("0::", 0) == 0) { path = line.substr(3); break; }
    while (!path.empty() && node == 0) {
      std::ifstream m("/sys/fs/cgroup" + path + "/memory.max");
      std::string v;
      if (m && std::getline(m, v) && v != "max") {
        node = std::stoull(v);
        src = "cgroup memory.max";
      }
      const auto p = path.rfind('/');
      if (p == std::string::npos || p == 0) break;
      path.erase(p);
    }
  }
  if (node == 0) {  // cgroup v1
    std::ifstream m("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    std::string v;
    if (m && std::getline(m, v)) {
      const unsigned long long x = std::stoull(v);
      if (x < (1ULL << 60)) { node = size_t(x); src = "cgroup v1 limit"; }
    }
  }
  if (node == 0) {
    if (const char* e = std::getenv("SLURM_MEM_PER_NODE")) {
      node = size_t(std::stoull(e)) << 20;   // MB
      src = "SLURM_MEM_PER_NODE";
    }
  }
  if (node == 0) {
    node = size_t(sysconf(_SC_PHYS_PAGES)) * size_t(sysconf(_SC_PAGE_SIZE));
    src = "physical RAM (no allocation limit found)";
  }
  return { size_t(double(node) * safety) / size_t(lr), lr, src };
}

/**
 * @brief Per-rank device memory budget: the free memory of the device this
 *        rank is bound to, divided by the ranks on this node bound to the
 *        SAME device, times a safety factor. The device is identified by its
 *        UUID, not by its index: under per-task GPU binding every rank sees
 *        one device with index 0, and they are different devices. Read after
 *        the FFT plans exist, so their workspace is already counted as used.
 *        bytes = 0 in the CPU build: there is no second memory and the host
 *        budget covers everything.
 */
inline RankBudget detect_device_budget(MPI_Comm comm, double safety = 0.9) {
#if defined(BKT_CUDA)
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev);
  MPI_Comm shm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
  int lr = 1;
  MPI_Comm_size(shm, &lr);
  const int nuuid = int(sizeof(prop.uuid.bytes));
  std::vector<char> uuids(size_t(lr) * size_t(nuuid));
  MPI_Allgather(prop.uuid.bytes, nuuid, MPI_CHAR, uuids.data(), nuuid, MPI_CHAR, shm);
  MPI_Comm_free(&shm);
  int sharing = 0;
  for (int r = 0; r < lr; ++r)
    if (std::memcmp(uuids.data() + size_t(r) * size_t(nuuid), prop.uuid.bytes, size_t(nuuid)) == 0)
      ++sharing;

  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return { size_t(double(free_b) * safety) / size_t(sharing), sharing,
           "cudaMemGetInfo free, x0.9" };
#else
  (void)comm; (void)safety;
  return { 0, 0, "host" };
#endif
}

/**
 * @brief What the planner found and chose, in bytes per rank.
 *
 * Two sides. The kernel side is what the primitives touch: the device in the
 * CUDA build, host memory in the CPU build. The host side is everything
 * else. In the CPU build there is one memory and the host budget covers both.
 */
struct MemoryPlan {
  RankBudget host, device;
  bool   on_device{false};          // the kernel side is a device
  size_t ng_sphere{0}, nfft{0};     // the bare Coulomb sphere, of the FFT box
  size_t nkloc{0};                  // k-points this rank uses
  size_t host_fixed{0};             // host residents that no key controls
  size_t kernel_fixed{0};           // kernel-side residents that no key controls
  size_t unkg_pool_bytes{0};        // u(G) pool, host (k_cache)
  size_t formfactor_bytes{0};       // M_cc' tile (cc_tile) or M_vc store and tile (vc_store, vc_tile)
  bool   auto_k_cache{false}, auto_u_cache{false}, auto_cc_tile{false};
  bool   auto_vc_tile{false}, auto_vc_store{false};
};

/**
 * @brief Resolve the capacity keys left on Config::knob_auto, in cfg.
 *
 * Sizes are counted per element: a complex number (cplx_b), a real
 * (real_b), an index (index_b). What is charged where:
 *
 *   kernel side, fixed   the FFT-box scratch -- one x and one M on the box,
 *                        v(q+G), the G vectors in Bohr^-1; the staged band
 *                        of u(G); for bse_direct one eps^-1(q) block in CSR,
 *                        the pair-lifetime store x, t, t0, x_rows of all
 *                        (v,v'), and one M_vv' slice
 *   host, fixed          for bse_direct the FFT-box -> keep-list map and
 *                        eps^-1(q) as read; the rank's kernel tiles; on
 *                        rank 0 the full kernels
 *   host, k_cache        the u(G) pool
 *   kernel side, tiles   M_cc' (cc_tile), or M_vc (vc_store, vc_tile)
 *   kernel side, u_cache the u(r) pool, which gets what is left
 *
 * The form-factor tile is compute-free (every form factor is built once
 * whatever the tile), so it gets a quarter of what is available at most and
 * the u(r) pool, whose size does buy back transforms, gets the rest.
 */
inline MemoryPlan plan_memory(Config& cfg, const Lattice& latt, const PairGrid& grid,
                              const UnkrCache& unkr, int rank, MPI_Comm comm)
{
  constexpr size_t cplx_b = sizeof(cplx), real_b = sizeof(double), index_b = sizeof(size_t);
  const bool direct   = (cfg.calculation == "bse_direct");
  const bool exchange = (cfg.calculation == "bse_exchange");

  MemoryPlan plan;
  plan.auto_u_cache  = (cfg.u_cache  == Config::knob_auto);
  plan.auto_cc_tile  = (cfg.cc_tile  == Config::knob_auto);
  plan.auto_k_cache  = (cfg.k_cache  == Config::knob_auto);
  plan.auto_vc_tile  = (cfg.vc_tile  == Config::knob_auto);
  plan.auto_vc_store = (cfg.vc_store == Config::knob_auto);
  plan.host   = detect_rank_budget(comm);
  plan.device = detect_device_budget(comm);
  plan.on_device = plan.device.bytes > 0;
  plan.nkloc = unkr.nkloc();

  // Problem shape. The bare sphere is counted by the test the drivers apply.
  const size_t nfft = cfg.FFTgrid[0] * cfg.FFTgrid[1] * cfg.FFTgrid[2];
  size_t ng_sphere = nfft;
  if (cfg.bare_coulomb_cutoff > 0.0) {
    auto gvecs_FFT = Gvectors(latt, cfg.FFTgrid);   // owns the storage gvecs_bohr views
    auto gvecs_bohr = gvecs_FFT.bohr();
    ng_sphere = 0;
    for (size_t ig = 0; ig < nfft; ++ig) {
      const double gx = gvecs_bohr(ig,0), gy = gvecs_bohr(ig,1), gz = gvecs_bohr(ig,2);
      if (!(gx*gx + gy*gy + gz*gz > cfg.bare_coulomb_cutoff)) ++ng_sphere;
    }
  }
  plan.ng_sphere = ng_sphere;
  plan.nfft = nfft;
  const bool pair_driver = direct || exchange;
  const size_t nv = pair_driver ? cfg.val_bnd_max  - cfg.val_bnd_min  + 1 : cfg.nbnd;
  const size_t nc = pair_driver ? cfg.cond_bnd_max - cfg.cond_bnd_min + 1 : cfg.nbnd;

  // Fixed residents.
  size_t kernel_fixed = nfft * (2 * cplx_b + real_b + 3 * real_b) + unkr.stage_bytes();
  size_t host_fixed = 0;
  size_t ng_keep_pad = ng_sphere;                   // one M slice on the keep-list
  if (direct) {
    const auto epsinv = read_epsinv_index(cfg.w_file, cfg.FFTgrid, latt,
                                          trunc_from(cfg.truncation), false);
    size_t nrow_max = 0, nnz_max = 0;
    for (size_t iq = 0; iq < epsinv.q.size(); ++iq) {
      nrow_max = std::max(nrow_max, epsinv.nrow_hint[iq]);
      nnz_max  = std::max(nnz_max,  epsinv.nnz_hint[iq]);
    }
    ng_keep_pad = (ng_sphere + nrow_max + 7) & ~size_t(7);
    const size_t eps_block = nnz_max * (index_b + cplx_b)               // cols, vals
                           + nrow_max * (2 * index_b + cplx_b);         // rows, rowptr, colh
    kernel_fixed += eps_block
                  + nv * nv * (ng_sphere + 3 * nrow_max) * cplx_b       // x; t, t0, x_rows
                  + ng_keep_pad * cplx_b;                               // one M_vv'
    host_fixed   += eps_block + nfft * index_b;                         // as read; keep_index_of
  }
  if (pair_driver) {
    const size_t nvc2 = nv * nc * nv * nc;
    const size_t nregion = direct ? 3 : 1;                              // head, wing, body
    host_fixed += nregion * grid.rows.size() * grid.cols.size() * nvc2 * cplx_b;
    if (rank == 0)                                                      // the regions and their sum
      host_fixed += (nregion + (nregion > 1 ? 1 : 0)) * cfg.nk * cfg.nk * nvc2 * cplx_b;
  }
  plan.host_fixed = host_fixed;
  plan.kernel_fixed = kernel_fixed;

  // u(G) pool, host. Every local k-point resident if that fits; otherwise
  // as many as fit, at least the two of a pair. With one memory the
  // kernels' minimum (two fields, one M slice) is set aside first and the
  // pool takes half of what is left at most.
  const size_t fixed = host_fixed + (plan.on_device ? 0 : kernel_fixed);
  const size_t host_avail = plan.host.bytes > fixed ? plan.host.bytes - fixed : 0;
  const size_t kernel_min = 2 * unkr.field_bytes() + ng_keep_pad * cplx_b;
  const size_t unkg_room = plan.on_device ? host_avail
                         : (host_avail > kernel_min ? host_avail - kernel_min : 0);
  if (plan.auto_k_cache)
    cfg.k_cache = (plan.nkloc * unkr.k_bytes() <= unkg_room) ? 0
                : std::max(size_t(2), (plan.on_device ? unkg_room : unkg_room / 2) / unkr.k_bytes());
  plan.unkg_pool_bytes = (cfg.k_cache == 0 ? plan.nkloc : std::min(cfg.k_cache, plan.nkloc)) * unkr.k_bytes();

  // What is available to the form factors and the u(r) pool.
  const size_t avail = plan.on_device
                     ? (plan.device.bytes > kernel_fixed ? plan.device.bytes - kernel_fixed : 0)
                     : (host_avail > plan.unkg_pool_bytes ? host_avail - plan.unkg_pool_bytes : 0);
  // WK: on the device the batched contraction (thrust::reduce_by_key) holds
  // scratch of about one bit per term; the library does not document it.
  const size_t term_scratch_bits = plan.on_device ? 1 : 0;

  // bse_direct: tiles of M_cc', each row contracted against all nv^2 x.
  if (direct) {
    const size_t ncc = nc * nc;
    const size_t row = ng_keep_pad * cplx_b + nv * nv * ng_sphere * term_scratch_bits / 8;
    if (plan.auto_cc_tile)
      cfg.cc_tile = (ncc * row <= avail / 4) ? 0
                  : std::max(size_t(1), (avail / 4) / std::max(row, size_t(1)));
    plan.formfactor_bytes = (cfg.cc_tile == 0 ? ncc : cfg.cc_tile) * row;
  } else {
    cfg.cc_tile = 0;
  }

  // bse_exchange: M_vc(k, G). Resident for every local k-point if that
  // leaves room for two fields; otherwise, per pair, a store of k1's (half
  // of what is available at most, in equal parts) and a tile of k2's (a
  // quarter at most).
  if (exchange) {
    const size_t nvc = nv * nc, row = ng_sphere * cplx_b;
    const size_t term_scratch = ng_sphere * term_scratch_bits / 8;      // per (store row, tile row)
    const size_t resident_bytes = plan.nkloc * nvc * row + nvc * nvc * term_scratch;
    if (plan.auto_vc_tile && resident_bytes + 2 * unkr.field_bytes() <= avail) cfg.vc_tile = 0;
    if (cfg.vc_tile == 0) {
      cfg.vc_store = 0;
      plan.formfactor_bytes = resident_bytes;
    } else {
      if (plan.auto_vc_store) {
        const size_t nfit = std::max(size_t(1), (avail / 2) / row);     // rows that fit
        const size_t nstore_count = (nvc + nfit - 1) / nfit;            // stores per k-point
        cfg.vc_store = (nvc + nstore_count - 1) / nstore_count;
      }
      const size_t nstore = (cfg.vc_store == 0) ? nvc : std::min(cfg.vc_store, nvc);
      if (plan.auto_vc_tile)
        cfg.vc_tile = std::clamp((avail / 4) / (row + nstore * term_scratch), size_t(1), nvc);
      plan.formfactor_bytes = nstore * row + std::min(cfg.vc_tile, nvc) * (row + nstore * term_scratch);
    }
  } else {
    cfg.vc_tile = cfg.vc_store = 0;
  }

  // u(r) pool: what is left.
  if (plan.auto_u_cache) {
    const size_t left = avail > plan.formfactor_bytes ? avail - plan.formfactor_bytes : 0;
    cfg.u_cache = (unkr.nfields() * unkr.field_bytes() <= left) ? 0
                : std::max(size_t(2), left / unkr.field_bytes());
  }
  return plan;
}

/** @brief The plan, as the log records it. Call after UnkrCache::set_capacity. */
inline void print_plan(const MemoryPlan& plan, const Config& cfg, const UnkrCache& unkr) {
  const double GiB = 1024.0 * 1024.0 * 1024.0;
  auto from = [](bool chosen) { return chosen ? "" : " (input)"; };
  std::cout << std::format("     planner: host budget {0:0.2f} GiB/rank ({1}, {2} ranks/node, x0.85)\n",
                           double(plan.host.bytes) / GiB, plan.host.source, plan.host.local_ranks);
  if (plan.on_device)
    std::cout << std::format("     planner: device budget {0:0.2f} GiB/rank ({1}, {2} ranks/device)\n",
                             double(plan.device.bytes) / GiB, plan.device.source, plan.device.local_ranks);
  std::cout << std::format("     planner: fixed residents {0:0.2f} GiB host, {1:0.2f} GiB {2} "
                           "(sphere {3} of {4} G)\n", double(plan.host_fixed) / GiB,
                           double(plan.kernel_fixed) / GiB, plan.on_device ? "device" : "kernel side",
                           plan.ng_sphere, plan.nfft);
  std::cout << std::format("     planner: k_cache = {0}{1} ({2} of {3} k-points of u(G), {4:0.2f} GiB host)\n",
                           cfg.k_cache, from(plan.auto_k_cache), unkr.nkslot(), plan.nkloc,
                           double(plan.unkg_pool_bytes) / GiB);
  if (cfg.calculation == "bse_exchange")
    std::cout << std::format("     planner: vc_tile = {0}{1}  vc_store = {2}{3} ({4}, {5:0.2f} GiB)\n",
                             cfg.vc_tile, from(plan.auto_vc_tile), cfg.vc_store, from(plan.auto_vc_store),
                             cfg.vc_tile == 0 ? "M_vc resident for every k-point" : "M_vc tiled",
                             double(plan.formfactor_bytes) / GiB);
  std::cout << std::format("     planner: cc_tile = {0}{1}  u_cache = {2}{3} ({4} slots, {5:0.2f} GiB)\n",
                           cfg.cc_tile, from(plan.auto_cc_tile), cfg.u_cache, from(plan.auto_u_cache),
                           unkr.nslot(), double(unkr.nslot() * unkr.field_bytes()) / GiB);
}

} // namespace bkt
