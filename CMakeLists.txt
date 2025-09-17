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

# add global include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${FFTW_INC}) 
include_directories(${HDF5_DIR}/include/)

# add global link directories
link_directories(${FFTW_DIR}) 

add_executable(bkt.exe main.cpp src/fft/fftw.cpp)
target_include_directories(bkt.exe PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${HDF5_DIR}/include/"
  "/opt/cray/pe/fftw/3.3.10.8/x86_milan/include")

target_link_libraries(bkt.exe hdf5 fftw3 fftw3_threads) # Linking double-precision threaded FFTW
