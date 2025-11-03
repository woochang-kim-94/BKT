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

add_executable(bkt.x main.cpp src/fft/fftw.cpp src/math_utils.cpp)
target_include_directories(bkt.x PUBLIC
  "${CMAKE_SOURCE_DIR}/include")

if (BKT_CUDA) # nvc++
  target_compile_options(bkt.x PUBLIC
    -fast             # high opt
    -tp=zen3            # tune for host CPU
    -mp                 
    -stdpar     # std::execution::par/par_unseq on CPU threads
  )

target_link_options(bkt.x PUBLIC
    -stdpar     # required at link for stdpar runtime
  )


target_link_libraries(bkt.x hdf5 fftw3 fftw3_threads MPI::MPI_CXX) # Linking double-precision threaded FFTW
else() # g++-13
  find_package(OpenMP REQUIRED)
  target_compile_options(bkt.x PUBLIC
    -Ofast 
    -march=native 
    -funroll-loops 
    -ffast-math
    -flto=auto 
    -fopenmp
  )

target_link_options(bkt.x PUBLIC
  )

target_link_libraries(bkt.x hdf5 fftw3 fftw3_threads OpenMP::OpenMP_CXX MPI::MPI_CXX) # Linking double-precision threaded FFTW

endif()
