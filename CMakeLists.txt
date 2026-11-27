cmake_minimum_required(VERSION 3.28)

# The current implementation is compiled only for sm_120a. Set and validate the
# architecture before CUDA compiler detection so CMake never injects a generic
# host-toolchain default or accepts an unsupported target.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a CACHE STRING "CUDA architectures to build")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "120a")
  message(FATAL_ERROR
    "NInfer supports only CMAKE_CUDA_ARCHITECTURES=120a; got "
    "'${CMAKE_CUDA_ARCHITECTURES}'")
endif()

project(ninfer LANGUAGES C CXX CUDA)

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_APPS "Build the NInfer CLI and server" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS cuda_link=1)
  set(CMAKE_JOB_POOL_LINK cuda_link)
endif()

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0 AND NOT NINFER_WINDOWS_PORT)
  message(FATAL_ERROR
    "NInfer requires CUDA 13.1 or newer; found CUDA compiler "
    "${CMAKE_CUDA_COMPILER_VERSION}")
endif()

set(NINFER_BUILD_MEDIA_ACQUIRE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_MEDIA_ACQUIRE ON)
endif()
if(NINFER_WINDOWS_PORT)
  set(NINFER_BUILD_MEDIA_ACQUIRE OFF)   # curl-free bring-up; URL media inputs unavailable
endif()

set(NINFER_BUILD_PROMPT_INPUT OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_PROMPT_INPUT ON)
endif()

set(NINFER_BUILD_SERVE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_SERVE ON)
endif()

if(MSVC)
  # windows.h min/max macros poison std::numeric_limits<>::max() everywhere;
  # /utf-8 makes MSVC read the UTF-8 Chinese literals correctly (C4819).
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
endif()

find_package(CUDAToolkit REQUIRED)
option(NINFER_WINDOWS_PORT "Native Windows bring-up: conda-toolchain FFmpeg+curl media, no pkgconfig" OFF)
if(NINFER_WINDOWS_PORT)
  # Native Windows: the real media decode/acquire build against the conda
  # toolchain's FFmpeg runtime (avcodec-60/avformat-60/avutil-58/swscale-7/
  # swresample-4) and libcurl dev package. MSVC import libs are generated from
  # the shipped .def files; DLLs resolve at load from Library/bin on PATH.
  set(NINFER_WIN_MEDIA_ROOT "E:/miniconda/Library" CACHE PATH
      "conda Library root providing FFmpeg + libcurl headers, import libs, DLLs")
  add_library(PkgConfig::FFMPEG INTERFACE IMPORTED)
  target_include_directories(PkgConfig::FFMPEG INTERFACE "${NINFER_WIN_MEDIA_ROOT}/include")
  set_property(TARGET PkgConfig::FFMPEG PROPERTY INTERFACE_LINK_LIBRARIES
    "${NINFER_WIN_MEDIA_ROOT}/lib/avformat.lib"
    "${NINFER_WIN_MEDIA_ROOT}/lib/avcodec.lib"
    "${NINFER_WIN_MEDIA_ROOT}/lib/avutil.lib"
    "${NINFER_WIN_MEDIA_ROOT}/lib/swscale.lib"
    "${NINFER_WIN_MEDIA_ROOT}/lib/swresample.lib")
  add_library(PkgConfig::LIBCURL INTERFACE IMPORTED)
  target_include_directories(PkgConfig::LIBCURL INTERFACE "${NINFER_WIN_MEDIA_ROOT}/include")
  set_property(TARGET PkgConfig::LIBCURL PROPERTY INTERFACE_LINK_LIBRARIES
    "${NINFER_WIN_MEDIA_ROOT}/lib/libcurl.lib")
  message(STATUS "NInfer Windows port: media decode/acquire real (conda ffmpeg+curl)")
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat>=58 libavcodec>=58 libavutil>=56 libswscale>=5)
  if(NINFER_BUILD_MEDIA_ACQUIRE)
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.81)
  endif()
endif()
find_package(Threads REQUIRED)

if(NINFER_BUILD_APPS OR BUILD_TESTING)
  # Product operational logging is an offline, repository-pinned dependency. Core-only builds do
  # not configure or link it.
  add_subdirectory(third_party/spdlog)
endif()

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
