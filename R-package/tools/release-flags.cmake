# R supplies optimization flags for each compiler through Makevars.
set(CMAKE_C_FLAGS_RELEASE "" CACHE STRING "C flags for Release builds" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "" CACHE STRING "C++ flags for Release builds" FORCE)
if(USE_CUDA)
  set(CMAKE_CUDA_FLAGS_RELEASE "" CACHE STRING "CUDA flags for Release builds" FORCE)
endif()
