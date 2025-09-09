cmake_minimum_required(VERSION 3.10)
project(blochtools)

# Use C++20 or later
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) 

# Setting for FFTW
include_directories(${FFTW_INC}) 
link_directories(${FFTW_DIR}) 


# For testing
add_executable(env_test tests/env_test.cpp)

target_include_directories(env_test PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include"
  "/global/cfs/cdirs/m2651/wkim/libs/xtl/include" 
  "/global/cfs/cdirs/m2651/wkim/libs/xtensor/include")

target_link_libraries(env_test fftw3 fftw3_threads) # Linking double-precision threaded FFTW


add_executable(env_test2 tests/env_test2.cpp)
target_include_directories(env_test2 PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")

target_link_libraries(env_test2 fftw3 fftw3_threads) # Linking double-precision threaded FFTW


add_executable(env_test3 tests/env_test3.cpp)
target_include_directories(env_test3 PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${HDF5_DIR}/include/"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")

target_link_libraries(env_test3 hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW


add_executable(qe_io_test tests/qe_io_test.cpp)
target_include_directories(qe_io_test PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${HDF5_DIR}/include/"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")

target_link_libraries(qe_io_test hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW
