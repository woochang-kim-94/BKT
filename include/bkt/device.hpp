#pragma once
#include <mpi.h>
#include <algorithm>
#include <format>
#include <iostream>
#include <string>
#include <vector>
#if defined(BKT_CUDA)
  #include <cuda_runtime.h>
#endif

namespace bkt {

/**
 * @brief Bind this rank to a device and say what the job runs on.
 *
 * One device per rank: the ranks of a node take the devices they see
 * round-robin by their node-local rank (gpu_backend_notes 4.4). Every
 * bkt::dvec allocated after this call lives on that device. The devices of
 * the job are counted by UUID over all ranks, because under per-task binding
 * a rank sees one device, which says nothing about the node or the job.
 * Nothing to do in the CPU build. Collective; rank 0 prints.
 */
inline void bind_device(MPI_Comm comm) {
#if defined(BKT_CUDA)
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  MPI_Comm node_comm;
  MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);
  int local_rank = 0, ndev = 0;
  MPI_Comm_rank(node_comm, &local_rank);
  MPI_Comm_free(&node_comm);
  cudaGetDeviceCount(&ndev);
  if (ndev < 1) {
    std::cerr << "no CUDA device visible to rank " << rank << "\n";
    MPI_Abort(comm, 1);
  }
  cudaSetDevice(local_rank % ndev);

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, local_rank % ndev);
  const int nuuid = int(sizeof(prop.uuid.bytes));
  std::vector<char> uuids(size_t(size) * size_t(nuuid));
  MPI_Allgather(prop.uuid.bytes, nuuid, MPI_CHAR, uuids.data(), nuuid, MPI_CHAR, comm);
  if (rank != 0) return;
  std::vector<std::string> device(static_cast<size_t>(size));
  for (int r = 0; r < size; ++r)
    device[size_t(r)].assign(uuids.data() + size_t(r) * size_t(nuuid), size_t(nuuid));
  std::sort(device.begin(), device.end());
  size_t ndevice = 0, nshare_max = 0, nshare = 0;      // distinct devices; most ranks on one
  for (size_t i = 0; i < device.size(); ++i) {
    nshare = (i > 0 && device[i] == device[i-1]) ? nshare + 1 : 1;
    if (nshare == 1) ++ndevice;
    nshare_max = std::max(nshare_max, nshare);
  }
  std::cout << std::format("     CUDA: {0} rank{1} on {2} device{3}, {4} per device\n",
                           size, size == 1 ? "" : "s", ndevice, ndevice == 1 ? "" : "s",
                           nshare_max == 1 ? std::string("one rank")
                                           : std::format("up to {0} ranks", nshare_max));
#else
  (void)comm;
#endif
}

} // namespace bkt
