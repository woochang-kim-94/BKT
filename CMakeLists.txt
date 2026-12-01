cmake_minimum_required(VERSION 3.10)
project(bkt)

# Use C++20 or later
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) 


# The git commit of the source, taken at BUILD time (a configure-time value
# goes stale with the first commit after it): bkt/git_commit.hpp, generated.
set(BKT_GENERATED ${CMAKE_BINARY_DIR}/generated)
add_custom_target(git_commit ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${BKT_GENERATED}/bkt/git_commit.hpp
          -P ${CMAKE_SOURCE_DIR}/cmake/git_commit.cmake
  BYPRODUCTS ${BKT_GENERATED}/bkt/git_commit.hpp
  COMMENT "git commit of the source")
include_directories(${BKT_GENERATED})

option(BKT_CUDA "Use <cuda/std/mdspan> backend" OFF)
# how to add compile definitions
if (BKT_CUDA)
  message(STATUS "Using CUDA mdspan backend")
  add_compile_definitions(BKT_CUDA=1)
else()
  message(STATUS "Using Kokkos mdspan backend")
  include_directories(${CMAKE_SOURCE_DIR}/external/mdspan/include)
endif()


#find out necessary libs
find_package(MPI REQUIRED)

# add global include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${FFTW_INC}) 
include_directories(${HDF5_DIR}/include/)
# Point to the vendored headers

# add global link directories
link_directories(${FFTW_DIR}) 

set(BKT_SOURCES_COMMON main.cpp src/fft/fftbox.cpp src/epsmat.cpp src/epsinv.cpp
    src/drivers/exchange_kernel.cpp src/drivers/bse_exchange.cpp src/drivers/bse_direct.cpp)

if (BKT_CUDA)
  # Device build (gpu_backend_notes v2): every translation unit is compiled as
  # CUDA C++ by nvcc with the host g++, because bkt::dvec is a
  # thrust::device_vector wherever it appears. Thrust definitions of the
  # primitives (math_utils_cuda.cpp) and cuFFT (cufft.cpp) replace the CPU
  # files. MPI comes from the Cray wrapper's own flags.
  # The MPI paths below come from the Cray compiler wrapper (CC); adapt them on other systems.
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if (NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)        # A100
  endif()
  set(CUFFT_DIR "/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/math_libs/13.2" CACHE PATH "cuFFT root (include/, lib64/)")
  execute_process(COMMAND CC --cray-print-opts=cflags OUTPUT_VARIABLE CRAY_CFLAGS OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND CC --cray-print-opts=libs   OUTPUT_VARIABLE CRAY_LIBS   OUTPUT_STRIP_TRAILING_WHITESPACE)
  string(REGEX MATCH "-I([^ ]*mpich[^ ]*)" _m "${CRAY_CFLAGS}")
  set(BKT_MPI_INC "${CMAKE_MATCH_1}")
  string(REGEX MATCH "-L([^ ]*mpich[^ ]*ofi[^ ]*lib)" _m "${CRAY_LIBS}")
  set(BKT_MPI_LIBDIR "${CMAKE_MATCH_1}")
  string(REGEX MATCH "-L([^ ]*mpich[^ ]*gtl[^ ]*lib)" _m "${CRAY_LIBS}")
  set(BKT_MPI_GTLDIR "${CMAKE_MATCH_1}")   # GPU transport layer: the gpu module sets MPICH_GPU_SUPPORT_ENABLED
  message(STATUS "CUDA build: MPI include ${BKT_MPI_INC}, libdir ${BKT_MPI_LIBDIR}, cuFFT ${CUFFT_DIR}")

  set(BKT_SOURCES ${BKT_SOURCES_COMMON} src/fft/cufft.cpp src/math_utils_cuda.cpp)
  set_source_files_properties(${BKT_SOURCES} PROPERTIES LANGUAGE CUDA)
  add_executable(bkt.x ${BKT_SOURCES})
  target_include_directories(bkt.x PRIVATE "${CMAKE_SOURCE_DIR}/include" "${BKT_MPI_INC}" "${CUFFT_DIR}/include" "${HDF5_DIR}/include")
  target_compile_options(bkt.x PRIVATE -O2 -Xcompiler=-fopenmp --extended-lambda)   # device lambdas in math_utils_cuda.cpp
  target_link_directories(bkt.x PRIVATE "${BKT_MPI_LIBDIR}" "${BKT_MPI_GTLDIR}" "${CUFFT_DIR}/lib64" "${HDF5_DIR}/lib")
  target_link_libraries(bkt.x mpi_gnu mpi_gtl_cuda hdf5_cpp hdf5 cufft gomp)
else() # g++
  find_package(OpenMP REQUIRED)
  add_executable(bkt.x ${BKT_SOURCES_COMMON} src/fft/fftw.cpp src/math_utils.cpp)
  target_include_directories(bkt.x PUBLIC "${CMAKE_SOURCE_DIR}/include")
  # BKT_FAST_MATH=ON is the production build. OFF is the strict-IEEE
  # comparison build: no fast-math, no FMA contraction, no LTO, no
  # -march=native, so two source trees compiled this way can be compared
  # bitwise. Per-binary determinism holds in both.
  option(BKT_FAST_MATH "Production flags (-Ofast -march=native -flto); OFF = strict IEEE" ON)
  if (BKT_FAST_MATH)
    target_compile_options(bkt.x PUBLIC
      -Ofast 
      -march=native 
      -funroll-loops 
      -ffast-math
      -flto=auto 
      -fopenmp
    )
  else()
    target_compile_options(bkt.x PUBLIC
      -O2
      -fno-fast-math
      -ffp-contract=off
      -fopenmp
    )
  endif()
  target_link_libraries(bkt.x hdf5 fftw3 fftw3_threads OpenMP::OpenMP_CXX MPI::MPI_CXX) # Linking double-precision threaded FFTW
endif()

add_dependencies(bkt.x git_commit)
