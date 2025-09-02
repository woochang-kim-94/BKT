cmake_minimum_required(VERSION 3.10)
project(blochtools)

# Use C++20 or later
set(CMAKE_CXX_STANDARD 20)

# Setting for FFTW
include_directories(${FFTW_INC}) 
link_directories(${FFTW_DIR}) 


# For testing
add_executable(env_test tests/env_test.cpp)

target_include_directories(env_test PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "/global/cfs/cdirs/m2651/wkim/libs/xtl/include" 
  "/global/cfs/cdirs/m2651/wkim/libs/xtensor/include")

target_link_libraries(env_test fftw3 fftw3_threads) # Linking double-precision threaded FFTW
