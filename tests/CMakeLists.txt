cmake_minimum_required(VERSION 3.10)
project(bkt_test)

# Use C++20 or later
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) 

option(BKT_CUDA "Use <cuda/std/mdspan> backend" OFF)
# how to add compile definitions
if (BKT_CUDA)
  message(STATUS "Using CUDA mdspan backend")
  add_compile_definitions(BKT_CUDA=1)
else()
  message(STATUS "Using Kokkos mdspan backend")
  include_directories(${CMAKE_SOURCE_DIR}/../external/mdspan/include)
endif()


# Grab the git commit hash at configure time
execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/..
  OUTPUT_VARIABLE GIT_COMMIT_HASH
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

# Pass it to the compiler as a macro
add_definitions(-DGIT_COMMIT_HASH=\"${GIT_COMMIT_HASH}\")

# add global include directories
include_directories(${CMAKE_SOURCE_DIR}/../include)
include_directories(${FFTW_INC}) 
include_directories(${HDF5_DIR}/include/)


# add global link directories
link_directories(${FFTW_DIR}) 



# For testing

##add_executable(env_test2 tests/env_test2.cpp)
##target_include_directories(env_test2 PRIVATE
##  "${CMAKE_SOURCE_DIR}/include"
##  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")
##target_link_libraries(env_test2 fftw3 fftw3_threads) # Linking double-precision threaded FFTW
##
##
##add_executable(env_test3 tests/env_test3.cpp)
##target_include_directories(env_test3 PRIVATE
##  "${CMAKE_SOURCE_DIR}/include"
##  "${HDF5_DIR}/include/"
##  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")
##
##target_link_libraries(env_test3 hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW
##
##
##add_executable(qe_io_test tests/qe_io_test.cpp)
##target_include_directories(qe_io_test PRIVATE
##  "${CMAKE_SOURCE_DIR}/include"
##  "${HDF5_DIR}/include/"
##  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")
##
##target_link_libraries(qe_io_test hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW


add_executable(batch3dfft_test.x batch3dfft_test.cpp ../src/fft/fftw.cpp)
target_include_directories(batch3dfft_test.x PRIVATE
  "${CMAKE_SOURCE_DIR}/../include"
  "${HDF5_DIR}/include/"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")
target_link_libraries(batch3dfft_test.x hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW

add_executable(vcoul_test.x vcoul_test.cpp)
target_include_directories(vcoul_test.x PRIVATE
"${CMAKE_SOURCE_DIR}/../include")

add_executable(struct_test.x struct_test.cpp)
target_include_directories(struct_test.x PRIVATE
"${CMAKE_SOURCE_DIR}/../include")

