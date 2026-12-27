cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(ZenoClusterAssets LANGUAGES C CXX)
endif()
get_filename_component(ZENO_CLUSTER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
# Retire the alternate source path from existing standalone experiment builds.
unset(ZENO_CLUSTER_MESHOPT_SOURCE_DIR CACHE)
if(NOT EXISTS "${ZENO_CLUSTER_ROOT}/projects/meshoptimizer/src/meshoptimizer.h")
  message(FATAL_ERROR "Initialize the CLAS dependency: git submodule update --init projects/meshoptimizer")
endif()
set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory("${ZENO_CLUSTER_ROOT}/projects/meshoptimizer" meshoptimizer EXCLUDE_FROM_ALL)
if(NOT EXISTS "${ZENO_CLUSTER_ROOT}/projects/zstd/lib/zstd.h")
  message(FATAL_ERROR "Initialize the cluster page codec: git submodule update --init projects/zstd")
endif()
# Build the codec without its install/uninstall targets, which conflict with
# OpenVDB's uninstall target in the parent project.
file(GLOB ZENO_CLUSTER_ZSTD_SOURCES CONFIGURE_DEPENDS
  "${ZENO_CLUSTER_ROOT}/projects/zstd/lib/common/*.c"
  "${ZENO_CLUSTER_ROOT}/projects/zstd/lib/compress/*.c"
  "${ZENO_CLUSTER_ROOT}/projects/zstd/lib/decompress/*.c")
add_library(zeno_cluster_zstd STATIC ${ZENO_CLUSTER_ZSTD_SOURCES})
target_include_directories(zeno_cluster_zstd PUBLIC "${ZENO_CLUSTER_ROOT}/projects/zstd/lib")
target_compile_definitions(zeno_cluster_zstd PRIVATE ZSTD_DISABLE_ASM ZSTD_LEGACY_SUPPORT=0)
add_library(zeno_texture_cache STATIC TextureTileCache.cpp)
add_library(zeno_host_texture_cache STATIC HostTextureCache.cpp TextureBlockReader.cpp)
target_compile_features(zeno_host_texture_cache PUBLIC cxx_std_17)
target_include_directories(zeno_host_texture_cache PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(zeno_host_texture_cache_test EXCLUDE_FROM_ALL HostTextureCacheTest.cpp)
add_executable(zeno_texture_upload_schedule_test EXCLUDE_FROM_ALL TextureUploadScheduleTest.cpp)
target_compile_features(zeno_texture_upload_schedule_test PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(zeno_host_texture_cache PUBLIC Threads::Threads)
target_link_libraries(zeno_host_texture_cache PRIVATE zeno_cluster_zstd)
target_link_libraries(zeno_host_texture_cache_test PRIVATE zeno_host_texture_cache)
target_compile_features(zeno_texture_cache PUBLIC cxx_std_17)
target_include_directories(zeno_texture_cache PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(zeno_texture_cache PUBLIC zeno_cluster_zstd)
add_executable(zeno_texture_cache_bake TextureCacheBake.cpp)
target_include_directories(zeno_texture_cache_bake PRIVATE "${ZENO_CLUSTER_ROOT}/zeno/tpls/include")
target_link_libraries(zeno_texture_cache_bake PRIVATE zeno_texture_cache)
add_executable(zeno_texture_cache_test EXCLUDE_FROM_ALL TextureTileCacheTest.cpp)
target_link_libraries(zeno_texture_cache_test PRIVATE zeno_texture_cache)
add_library(zeno_cluster_cache STATIC ClusterCache.cpp ClusterRtxmg.cpp)
target_compile_features(zeno_cluster_cache PUBLIC cxx_std_17)
target_include_directories(zeno_cluster_cache PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}" "${ZENO_CLUSTER_ROOT}/zeno/tpls/include")
target_link_libraries(zeno_cluster_cache PUBLIC meshoptimizer zeno_cluster_zstd Threads::Threads)
target_include_directories(zeno_cluster_cache PRIVATE "${ZENO_CLUSTER_ROOT}/projects/zstd/lib")
add_executable(zeno_cluster_bake ClusterBake.cpp)
target_link_libraries(zeno_cluster_bake PRIVATE zeno_cluster_cache)
target_include_directories(zeno_cluster_bake PRIVATE "${ZENO_CLUSTER_ROOT}/projects/meshoptimizer/demo")
include(cmake/ClusterLayerBake.cmake)
add_executable(zeno_cluster_repack ClusterRepack.cpp)
add_executable(zeno_cluster_import_rtxmg ClusterImportRtxmg.cpp)
add_executable(zeno_cluster_quality ClusterQuality.cpp)
add_executable(zeno_cluster_coverage_test ClusterCoverageTest.cpp)
add_executable(zeno_cluster_cache_reuse_test EXCLUDE_FROM_ALL ClusterCacheReuseTest.cpp)
add_executable(zeno_cluster_gas_batch_test EXCLUDE_FROM_ALL ClusterGasBatchTest.cpp)
target_compile_features(zeno_cluster_gas_batch_test PRIVATE cxx_std_17)
target_link_libraries(zeno_cluster_cache_reuse_test PRIVATE zeno_cluster_cache)
add_executable(zeno_cluster_adaptive_lod_test ClusterAdaptiveLodTest.cpp)
add_executable(zeno_cluster_texture_motion_test EXCLUDE_FROM_ALL TextureMotionTest.cpp)
add_executable(zeno_texture_budget_test EXCLUDE_FROM_ALL TextureBudgetTest.cpp)
target_compile_features(zeno_texture_budget_test PRIVATE cxx_std_17)
target_compile_features(zeno_cluster_texture_motion_test PRIVATE cxx_std_17)
if(MSVC)
  target_compile_options(zeno_cluster_texture_motion_test PRIVATE /UNDEBUG)
else()
  target_compile_options(zeno_cluster_texture_motion_test PRIVATE -UNDEBUG)
endif()
add_executable(zeno_cluster_texture_history_test EXCLUDE_FROM_ALL ClusterTextureHistoryTest.cpp)
add_executable(zeno_cluster_opacity_test EXCLUDE_FROM_ALL ClusterOpacityTest.cpp)
target_compile_features(zeno_cluster_adaptive_lod_test PRIVATE cxx_std_17)
target_link_libraries(zeno_cluster_coverage_test PRIVATE zeno_cluster_cache)
target_link_libraries(zeno_cluster_quality PRIVATE zeno_cluster_cache)
target_link_libraries(zeno_cluster_import_rtxmg PRIVATE zeno_cluster_cache)
target_link_libraries(zeno_cluster_repack PRIVATE zeno_cluster_cache)
target_include_directories(zeno_cluster_repack PRIVATE "${ZENO_CLUSTER_ROOT}/projects/zstd/lib")
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_CUDA_COMPILER_LOADED)
  enable_language(CUDA)
endif()
add_library(zeno_cluster_coverage_gpu STATIC ClusterCoverageGpu.cu)
target_link_libraries(zeno_cluster_coverage_gpu PUBLIC zeno_cluster_cache CUDA::cudart_static)
set_target_properties(zeno_cluster_coverage_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_compile_options(zeno_cluster_coverage_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--generate-line-info>)
target_link_libraries(zeno_cluster_quality PRIVATE zeno_cluster_coverage_gpu)
add_executable(zeno_cluster_coverage_gpu_test ClusterCoverageGpuTest.cpp)
target_link_libraries(zeno_cluster_coverage_gpu_test PRIVATE zeno_cluster_coverage_gpu)
add_library(zeno_cluster_runtime STATIC ClusterRuntime.cpp ClusterGpu.cu)
add_library(zeno_decoded_geometry_cache STATIC DecodedGeometryCache.cpp)
target_compile_features(zeno_decoded_geometry_cache PUBLIC cxx_std_17)
target_link_libraries(zeno_decoded_geometry_cache PUBLIC zeno_cluster_cache zeno_host_texture_cache)
add_executable(zeno_decoded_geometry_cache_test EXCLUDE_FROM_ALL DecodedGeometryCacheTest.cpp)
target_link_libraries(zeno_decoded_geometry_cache_test PRIVATE zeno_decoded_geometry_cache)
add_library(zeno_texture_feedback STATIC TextureFeedback.cu)
set_target_properties(zeno_texture_feedback PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_link_libraries(zeno_texture_feedback PUBLIC CUDA::cudart_static)
add_executable(zeno_texture_feedback_test EXCLUDE_FROM_ALL TextureFeedbackTest.cu)
add_executable(zeno_texture_pool_test EXCLUDE_FROM_ALL "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/TexturePoolResizeTest.cu")
set_target_properties(zeno_texture_pool_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_link_libraries(zeno_texture_pool_test PRIVATE CUDA::cudart_static)
set_target_properties(zeno_texture_feedback_test PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_link_libraries(zeno_texture_feedback_test PRIVATE zeno_texture_feedback)
target_compile_options(zeno_texture_feedback PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
set_target_properties(zeno_cluster_runtime PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_compile_options(zeno_cluster_runtime PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
target_include_directories(zeno_cluster_runtime PUBLIC
  "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/include")
target_link_libraries(zeno_cluster_runtime PUBLIC zeno_cluster_cache zeno_decoded_geometry_cache CUDA::cudart_static CUDA::cuda_driver)
target_link_libraries(zeno_cluster_runtime PRIVATE OptiXToolkit::Memory)
target_compile_definitions(zeno_cluster_runtime PUBLIC NOMINMAX)
if(TARGET zeno)
  add_library(zeno_water_queries STATIC WaterQuery.cu)
  set_target_properties(zeno_water_queries PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "75-real;89-real;75-virtual" POSITION_INDEPENDENT_CODE ON)
  target_include_directories(zeno_water_queries PRIVATE "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/include")
  target_link_libraries(zeno_water_queries PRIVATE CUDA::cudart_static CUDA::cufft)
  target_sources(zeno PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/WaterInteraction.cpp")
  target_link_libraries(zeno PRIVATE zeno_water_queries)
endif()

# Compile the isolated crystal raygen once, independent of editable materials.
find_program(ZENO_BIN2C bin2c HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
function(zeno_precipitation_ptx name symbol)
  set(ptx "${CMAKE_CURRENT_BINARY_DIR}/${name}Trace.ptx")
  set(header "${CMAKE_CURRENT_BINARY_DIR}/${name}Trace.inc")
  add_custom_command(OUTPUT "${header}"
    COMMAND "${CMAKE_CUDA_COMPILER}" --ptx --std=c++17 --gpu-architecture=compute_75
            "-I${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/include"
            "-I${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/SDK"
            -DNOMINMAX -o "${ptx}" "${CMAKE_CURRENT_SOURCE_DIR}/${name}Trace.cu"
    COMMAND "${CMAKE_COMMAND}" "-DBIN2C=${ZENO_BIN2C}" "-DPTX=${ptx}" "-DEMBEDDED=${header}" "-DSYMBOL=${symbol}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/EmbedSnow.cmake"
    DEPENDS ${name}Trace.cu ${ARGN} SnowIce.cuh WaterScene.h WaterDevice.h Waterfall.h WaterRain.h WaterWake.h
            WaterSettings.h WaterSurface.h EmbedSnow.cmake "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/RenderCamera.h"
    BYPRODUCTS "${ptx}" VERBATIM)
  set(${name}_header "${header}" PARENT_SCOPE)
endfunction()
zeno_precipitation_ptx(Snow snowPtx)
zeno_precipitation_ptx(Rain rainPtx RainStreak.cuh RainBatch.h RainOptics.cuh)
add_library(zeno_water_surface STATIC WaterSurface.cu WaterScene.cpp WaterReconstruction.cu WaterCaustics.cu WaterRain.cu
            "${Snow_header}" "${Rain_header}")
target_compile_features(zeno_water_surface PUBLIC cxx_std_17)
target_include_directories(zeno_water_surface PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/SDK")
set_target_properties(zeno_water_surface PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_link_libraries(zeno_water_surface PUBLIC zeno_cluster_runtime CUDA::cufft PRIVATE OptiXToolkit::Memory)
target_compile_options(zeno_water_surface PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)

# Immutable control topology is prepared once by Far. Evaluation and adaptive
# structured-cluster generation are CUDA work, including animated characters.
add_library(zeno_mega_surface STATIC MegaSceneSource.cpp MegaSurfaceTopology.cpp SnowSurface.cpp
  MegaSurfaceTextures.cpp MegaSurface.cu MegaSurfaceScene.cpp DdsCoarse.cu)
target_compile_features(zeno_mega_surface PUBLIC cxx_std_17)
set_target_properties(zeno_mega_surface PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_include_directories(zeno_mega_surface PRIVATE
  "${ZENO_CLUSTER_ROOT}/projects/MeshSubdiv/OpenSubdiv"
  "${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/SDK")
target_link_libraries(zeno_mega_surface PUBLIC zeno_cluster_runtime PRIVATE OptiXToolkit::Memory)
if(TARGET osd_dynamic_cpu)
  target_link_libraries(zeno_mega_surface PRIVATE osd_dynamic_cpu)
  target_compile_definitions(zeno_mega_surface PRIVATE ZENO_MEGA_SUBDIV_ENABLED=1)
elseif(TARGET osd_static_cpu)
  target_link_libraries(zeno_mega_surface PRIVATE osd_static_cpu)
  target_compile_definitions(zeno_mega_surface PRIVATE ZENO_MEGA_SUBDIV_ENABLED=1)
elseif(ZENO_WITH_MeshSubdiv)
  # MeshSubdiv is registered later by the parent project.
  target_link_libraries(zeno_mega_surface PRIVATE osd_static_cpu)
  target_compile_definitions(zeno_mega_surface PRIVATE ZENO_MEGA_SUBDIV_ENABLED=1)
else()
  target_compile_definitions(zeno_mega_surface PRIVATE ZENO_MEGA_SUBDIV_ENABLED=0)
endif()
target_compile_options(zeno_mega_surface PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
add_executable(zeno_cluster_smoke ClusterSmoke.cpp)
target_link_libraries(zeno_cluster_smoke PRIVATE zeno_cluster_runtime CUDA::nvrtc)
target_compile_definitions(zeno_cluster_smoke PRIVATE
  CLUSTER_OPTIX_INCLUDE="${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/include"
  CLUSTER_CUDA_INCLUDE="${CUDAToolkit_INCLUDE_DIRS}")
add_executable(zeno_cluster_validate ClusterValidate.cpp)
target_link_libraries(zeno_cluster_validate PRIVATE zeno_cluster_runtime CUDA::nvrtc)
target_compile_definitions(zeno_cluster_validate PRIVATE
  CLUSTER_OPTIX_INCLUDE="${ZENO_CLUSTER_ROOT}/zenovis/xinxinoptix/include"
  CLUSTER_CUDA_INCLUDE="${CUDAToolkit_INCLUDE_DIRS}")
if(MSVC)
  target_compile_options(zeno_cluster_cache PRIVATE /bigobj)
  target_compile_options(zeno_cluster_bake PRIVATE /bigobj)
  target_compile_options(zeno_cluster_quality PRIVATE /bigobj)
endif()
