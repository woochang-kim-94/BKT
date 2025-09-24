cmake_minimum_required(VERSION 3.10)
project(bkt)

# Use C++20 or later
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) 


# Grab the git commit hash at configure time
execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  OUTPUT_VARIABLE GIT_COMMIT_HASH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Pass it to the compiler as a macro
add_definitions(-DGIT_COMMIT_HASH=\"${GIT_COMMIT_HASH}\")

option(BKT_CUDA "Use <cuda/std/mdspan> backend" ON)
# how to add compile definitions
if (BKT_CUDA)
  message(STATUS "Using CUDA mdspan backend")
  add_compile_definitions(BKT_CUDA=1)
else()
  message(STATUS "Using Kokkos mdspan backend")
  include_directories(${CMAKE_SOURCE_DIR}/external/mdspan/include)
endif()

# add global include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${FFTW_INC}) 
include_directories(${HDF5_DIR}/include/)
# Point to the vendored headers

# add global link directories
link_directories(${FFTW_DIR}) 

add_executable(bkt.x main.cpp src/fft/fftw.cpp)
target_include_directories(bkt.x PUBLIC
  "${CMAKE_SOURCE_DIR}/include")

target_compile_options(bkt.x PUBLIC
    -O3 -fast             # high opt
    -tp=native            # tune for host CPU
    -stdpar=multicore     # std::execution::par/par_unseq on CPU threads
    -Minfo=opt            # report vectorization/parallelization
  )

target_link_options(bkt.x PUBLIC
    -stdpar=multicore     # required at link for stdpar runtime
  )


target_link_libraries(bkt.x hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW
