cmake_minimum_required(VERSION 3.16)

if (MSVC)
    target_compile_options(zenovis PRIVATE /bigobj)
endif()

set(OPTIX_PATH ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(${CMAKE_SOURCE_DIR}/projects/rtxmg rtxmg)

enable_language(CUDA)
add_library(zeno_dlss_motion STATIC DlssMotionGpu.cu)
set_target_properties(zeno_dlss_motion PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "75-real;89-real;75-virtual")
target_link_libraries(zeno_dlss_motion PUBLIC CUDA::cudart_static)
target_compile_options(zeno_dlss_motion PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
target_link_libraries(zenovis PRIVATE zeno_dlss_motion)
target_link_libraries(zenovis PRIVATE zeno_cluster_runtime)
target_link_libraries(zenovis PRIVATE zeno_water_surface)
target_link_libraries(zenovis PRIVATE zeno_mega_surface)
target_link_libraries(zenovis PRIVATE zeno_texture_cache)
target_link_libraries(zenovis PRIVATE zeno_host_texture_cache)
target_link_libraries(zenovis PRIVATE zeno_texture_feedback)
target_sources(zenovis PRIVATE
  ${CMAKE_SOURCE_DIR}/zeno/include/zeno/types/AlternativeAttribute.h
  ChiefDesignerEXR.cpp
  ChiefDesignerEXR.h
  optixPathTracer.cpp
  optixPathTracer.h
  ClusterMaterials.cpp
  ClusterMaterials.h
  PathSamplingResources.cpp
  PathSamplingResources.h
  PathSamplingData.h
  PathSamplingLaunch.h
  PathSampling.h
  SobolBurley.h
  DlssDenoiser.cpp
  DlssDenoiser.h
  DlssLaunchParameters.h
  DlssMotion.h
  DlssReflectance.h
  DlssReflection.h
  DlssSceneMotion.cpp
  DlssSceneMotion.h
  DlssInstanceGraph.cpp
  DlssInstanceGraph.h
  RenderCamera.h
  DenoiserDisplay.cpp
  DenoiserDisplay.h
  DenoiserGuides.h
  DisplayColor.h
  NvrtcWorker.cpp
  NvrtcWorker.h
  NvrtcCompileProtocol.h
  VolumeDensityBake.cpp
  VolumeDensityBake.h
  optiXStuff.h
  Host.h

  Octree.cpp
  Octree.h
  optixVolume.cpp
  optixVolume.h
  optixSphere.cpp
  optixSphere.h
  optixTriMesh.h
  optixCommon.h
  Portal.h
  Shape.h
  EllipseShape.h
  SphericalEllipse.h
  SphericalEllipseLut.h
  XAS.h
  BCX.h

  Scene.cpp
  Scene.h

  LightTree.cpp
  LightTree.h
  LightBounds.cpp
  LightBounds.h
  LightsWrapper.h

  ies/ies.cpp
  ies/ies.h
  TypeCaster.cpp
  TypeCaster.h

  ShaderBuffer.h
  GeometryAux.h
  SharcLaunchParameters.h

  SDK/sutil/Aabb.h              SDK/sutil/Quaternion.h
  SDK/sutil/Camera.cpp          SDK/sutil/Record.h
  SDK/sutil/Camera.h            SDK/cuda/climits.h
  SDK/sutil/CUDAOutputBuffer.h  SDK/cuda/cstdint.h
  SDK/sutil/Exception.h         SDK/sutil/sutilapi.h
  SDK/sutil/GLDisplay.cpp       SDK/sutil/sutil.cpp
  SDK/sutil/GLDisplay.h         SDK/sutil/sutil.h
  SDK/sutil/Matrix.h            SDK/sutil/Trackball.cpp
  SDK/sutil/PPMLoader.cpp       SDK/sutil/Trackball.h
  SDK/sutil/PPMLoader.h         SDK/sutil/vec_math.h
  SDK/sutil/Preprocessor.h      SDK/sutil/WorkDistribution.h

  )

include(cmake/FastSamplingData.cmake)
zeno_embed_fast_sampling_data(zenovis)

set(ZENO_SHARC_ROOT "${CMAKE_SOURCE_DIR}/projects/SHARC" CACHE PATH
    "Path to the NVIDIA SHARC SDK checkout")

get_filename_component(ZENO_SHARC_ROOT "${ZENO_SHARC_ROOT}" ABSOLUTE)
set(_sharc_include_dir "${ZENO_SHARC_ROOT}/include")
if(NOT EXISTS "${_sharc_include_dir}/SharcCommon.h")
    message(FATAL_ERROR
        "The SHARC submodule is required. Initialize projects/SHARC or set "
        "ZENO_SHARC_ROOT to a SHARC SDK checkout.")
endif()
set(_sharc_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/sharc_cuda")
include(cmake/SharcCudaTransform.cmake)
zeno_prepare_sharc_cuda_headers(
    "${_sharc_include_dir}"
    "${_sharc_generated_dir}"
    _sharc_generated_headers)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/SharcCudaCompat.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/SharcDevice.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/SharcLaunchParameters.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/SharcResolve.cu"
    "${_sharc_include_dir}/HashGridCommon.h"
    "${_sharc_include_dir}/HashGridTypes.h"
    "${_sharc_include_dir}/SharcCommon.h"
    "${_sharc_include_dir}/SharcTypes.h")

target_sources(zenovis PRIVATE
    SharcCudaCompat.h
    SharcDevice.h
    SharcLaunchParameters.h
    SharcResources.cpp
    SharcResources.h)
# Host support is always compiled; render-time enablement comes from Params/PRD.
target_compile_definitions(zenovis PRIVATE ZENO_WITH_SHARC=1)

set(SHARC_NVRTC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/@SharcCudaCompat.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SharcDevice.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SharcResolve.cu
    ${_sharc_generated_dir}/@HashGridCommon.h
    ${_sharc_generated_dir}/@HashGridTypes.h
    ${_sharc_generated_dir}/@SharcCommon.h
    ${_sharc_generated_dir}/@SharcTypes.h)

file(GLOB curve_src "curve/*.h" "curve/*.cpp")
target_sources(zenovis PRIVATE ${curve_src})

if (NOT TARGET CUDA::cudart_static OR
    NOT TARGET CUDA::nvrtc OR
    NOT TARGET CUDA::cuda_driver)
    # FindCUDAToolkit currently probes every optional CUDA library even though
    # we only link the targets below. Limit those probes to the toolkit's own
    # explicit paths while the module runs. The function scope restores normal discovery automatically.
    function(_zeno_find_cuda_toolkit)
        # CUDA's static runtime needs the platform real-time library on Linux;
        # locate that one required system dependency before narrowing searches.
        if (UNIX AND NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "QNX")
            find_library(CUDAToolkit_rt_LIBRARY rt)
        endif()

        set(CMAKE_FIND_USE_CMAKE_PATH FALSE)
        set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH FALSE)
        set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH FALSE)
        set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)
        set(CMAKE_FIND_USE_INSTALL_PREFIX FALSE)
        set(CMAKE_FIND_USE_PACKAGE_REGISTRY FALSE)
        set(CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY FALSE)

        find_package(CUDAToolkit REQUIRED)

        foreach(_cuda_result IN ITEMS
                CUDAToolkit_FOUND
                CUDAToolkit_VERSION
                CUDAToolkit_INCLUDE_DIRS
                CUDAToolkit_LIBRARY_DIR
                CUDAToolkit_BIN_DIR
                CUDAToolkit_NVCC_EXECUTABLE)
            set(${_cuda_result} "${${_cuda_result}}" PARENT_SCOPE)
        endforeach()
    endfunction()

    message(STATUS "Finding CUDA Toolkit for Optix")
    _zeno_find_cuda_toolkit()
    message(STATUS "Found CUDA Toolkit ${CUDAToolkit_VERSION} for Optix")
else()
    message(STATUS "Reusing existing CUDA Toolkit targets for Optix")
endif()
target_link_libraries(zenovis PRIVATE CUDA::cudart_static CUDA::nvrtc CUDA::cuda_driver)
include(cmake/Dlss.cmake)

if (ZENO_SYSTEM_OPENVDB)
    message(FATAL_ERROR "Zeno Optix requires OpenVDB/nanoVDB as submodule, system installed OpenVDB is not supported. Please set ZENO_SYSTEM_OPENVDB=OFF, then run: git submodule update --init --recursive")
else() # ../../projects/zenvdb/openvdb/nanovdb
    get_filename_component(NVDB_PATH ${CMAKE_SOURCE_DIR}/projects/zenvdb/openvdb/nanovdb ABSOLUTE)
    message(${NVDB_PATH})
endif()

target_include_directories(zenovis PRIVATE volume)
target_include_directories(zenovis PRIVATE ${NVDB_PATH})

find_package(TBB CONFIG REQUIRED COMPONENTS tbb tbbmalloc)
target_link_libraries(zenovis PRIVATE TBB::tbb TBB::tbbmalloc)
target_include_directories(zenovis PRIVATE ${CMAKE_SOURCE_DIR}/projects/phmap)
target_include_directories(zenovis PRIVATE ${CMAKE_SOURCE_DIR}/projects/ordered-map/include)

set(OptiX_ROOT_DIR ${OPTIX_PATH} CACHE PATH "Path to OptiX" FORCE)

# xinxinoptix already found CUDA above and vendors the OptiX headers it uses.
# Publish that result in the form OTK expects so its nested project does not
# repeat the expensive CUDAToolkit/OptiX discovery through the vcpkg toolchain.
file(STRINGS "${OptiX_ROOT_DIR}/include/optix.h" _optix_version_line
    REGEX "^#define OPTIX_VERSION [0-9]+$")
string(REGEX MATCH "[0-9]+" _optix_version_number "${_optix_version_line}")
math(EXPR _optix_version_major "${_optix_version_number} / 10000")
math(EXPR _optix_version_minor "(${_optix_version_number} / 100) % 100")
math(EXPR _optix_version_patch "${_optix_version_number} % 100")
set(OPTIX_VERSION
    "${_optix_version_major}.${_optix_version_minor}.${_optix_version_patch}")
set(OptiX_VERSION "${OPTIX_VERSION}")
set(OptiX_INCLUDE_DIR "${OptiX_ROOT_DIR}/include")
target_include_directories(zeno_dlss_motion PRIVATE "${OptiX_INCLUDE_DIR}")
set(OptiX_FOUND TRUE)
if (NOT TARGET OptiX::OptiX)
    add_library(OptiX::OptiX INTERFACE IMPORTED GLOBAL)
    target_include_directories(OptiX::OptiX INTERFACE
        "${OptiX_INCLUDE_DIR}" "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_libraries(OptiX::OptiX INTERFACE ${CMAKE_DL_LIBS})
endif()

# OptiX Toolkit is a vendored implementation detail of xinxinoptix. Keep its
# optional standalone content out of every Zeno configure and default build.
set(OTK_USE_VCPKG OFF CACHE BOOL "Use vcpkg for OptiX Toolkit dependencies" FORCE)
set(OTK_FETCH_CONTENT OFF CACHE BOOL "Fetch OptiX Toolkit dependencies" FORCE)
set(OTK_BUILD_DOCS OFF CACHE BOOL "Build OptiX Toolkit documentation" FORCE)
set(OTK_BUILD_TESTS OFF CACHE BOOL "Build OptiX Toolkit tests" FORCE)
set(OTK_BUILD_EXAMPLES OFF CACHE BOOL "Build OptiX Toolkit examples" FORCE)
set(OTK_LIBRARIES "OmmBaking;DemandLoading" CACHE STRING "OptiX Toolkit libraries required by Zeno" FORCE)
set(OTK_USE_OPENEXR OFF CACHE BOOL "Use OTK OpenEXR readers" FORCE)
set(OTK_USE_OIIO OFF CACHE BOOL "Use OTK OpenImageIO readers" FORCE)

if (DEFINED CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit)
    set(_zeno_saved_disable_find_cudatoolkit
        "${CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit}")
    set(_zeno_had_disable_find_cudatoolkit TRUE)
endif()
set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit FALSE)
add_subdirectory(${CMAKE_SOURCE_DIR}/projects/optix-toolkit otk EXCLUDE_FROM_ALL)
target_link_libraries(zeno_texture_feedback PUBLIC OptiXToolkit::DemandLoading)
include(cmake/OtkBlockMipCompat.cmake)
zeno_otk_block_mip_compat()
zeno_otk_request_dispatch_compat()
zeno_otk_sync_events_compat()
include(cmake/OtkTextureBudget.cmake)
zeno_otk_texture_budget_compat()
include(cmake/OtkPendingTiles.cmake)
zeno_otk_pending_tiles_compat()
add_executable(zeno_texture_transfer_test EXCLUDE_FROM_ALL BatchedTextureUploadTest.cpp)
target_compile_features(zeno_texture_transfer_test PRIVATE cxx_std_17)
target_include_directories(zeno_texture_transfer_test PRIVATE "${CMAKE_SOURCE_DIR}/projects/rtxmg")
target_link_libraries(zeno_texture_transfer_test PRIVATE OptiXToolkit::DemandLoading CUDA::cuda_driver)
add_executable(zeno_texture_callback_test EXCLUDE_FROM_ALL TextureCallbackTest.cpp)
target_compile_features(zeno_texture_callback_test PRIVATE cxx_std_17)
target_include_directories(zeno_texture_callback_test PRIVATE "${CMAKE_SOURCE_DIR}/projects/rtxmg")
target_link_libraries(zeno_texture_callback_test PRIVATE OptiXToolkit::DemandLoading CUDA::cuda_driver)
target_include_directories(zeno_texture_pool_test PRIVATE "${CMAKE_SOURCE_DIR}/projects/rtxmg")
target_link_libraries(zeno_texture_pool_test PRIVATE OptiXToolkit::DemandLoading)
# TextureInfo.cpp in this SDK includes EXRReader.h even with its EXR reader
# disabled. Use the existing OpenEXR target for that header dependency.
target_link_libraries(ImageSource PRIVATE OpenEXR::OpenEXR)
if (_zeno_had_disable_find_cudatoolkit)
    set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit
        "${_zeno_saved_disable_find_cudatoolkit}")
else()
    unset(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit)
endif()
unset(_zeno_saved_disable_find_cudatoolkit)
unset(_zeno_had_disable_find_cudatoolkit)

target_link_libraries(zenovis PRIVATE OptiXToolkit::CuOmmBaking OptiXToolkit::DemandLoading)
target_include_directories(zenovis PRIVATE "${CMAKE_SOURCE_DIR}/projects/zstd/lib")

foreach(_otk_target CuOmmBaking DemandLoading)
    get_target_property(_incs ${_otk_target} INTERFACE_INCLUDE_DIRECTORIES)
    list(TRANSFORM _incs REPLACE "^${OptiX_ROOT_DIR}/include$"
        "$<BUILD_INTERFACE:${OptiX_ROOT_DIR}/include>;$<INSTALL_INTERFACE:include>")
    set_target_properties(${_otk_target} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_incs}")
endforeach()

target_include_directories(zenovis PRIVATE ${OPTIX_PATH}/include)

target_include_directories(zenovis PRIVATE SDK)
target_include_directories(zenovis PRIVATE SDK/cuda)
target_include_directories(zenovis PRIVATE SDK/sutil)
target_include_directories(zenovis PRIVATE .)
configure_file(sampleConfig.h.in ${CMAKE_CURRENT_BINARY_DIR}/sampleConfig.h @ONLY)
target_include_directories(zenovis PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

## The Chief Designer's Excellent Work BEG
if (NOT ZENO_WITH_Alembic)
    message(FATAL_ERROR "(Choice of the LK-99, Choice of the artists) The Chief Designer Peng requires you to enable -DZENO_WITH_Alembic=ON for building embed OpenEXR")
else()
    target_link_libraries(zenovis PRIVATE Alembic)
endif()
## The Chief Designer's Excellent Work END

if (NOT DEFINED CUDAToolkit_BIN_DIR)
    message(FATAL_ERROR "CUDAToolkit_BIN_DIR not defined")
endif()
set(CUDA_PATH ${CUDAToolkit_BIN_DIR}/..)
add_executable(zeno_dlss_motion_test EXCLUDE_FROM_ALL DlssMotionTest.cpp)
target_include_directories(zeno_dlss_motion_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})

if(WIN32)
    set(CUDA_BIN_DIR "${CUDAToolkit_BIN_DIR}")
    # Search in both CUDA 13 Layout (bin/x64/) and CUDA 12 Layout (bin/)
    file(GLOB NVRTC_DLLS
        "${CUDA_BIN_DIR}/x64/nvrtc64_*.dll"
        "${CUDA_BIN_DIR}/x64/nvrtc-builtins64_*.dll"
        "${CUDA_BIN_DIR}/nvrtc64_*.dll"
        "${CUDA_BIN_DIR}/nvrtc-builtins64_*.dll"
    )
     # Safety check to verify files were actually found
    if(NOT NVRTC_DLLS)
        message(FATAL_ERROR "NVRTC DLLs not found! Check your CUDA installation path.")
    endif()
    # Copy the DLLs into your build tree execution folder during standard builds
    file(COPY ${NVRTC_DLLS} DESTINATION "${CMAKE_BINARY_DIR}/bin")
    # Install the DLLs into the shipping package folder structure
    install(FILES ${NVRTC_DLLS} DESTINATION bin)
    file(GLOB CUFFT_DLLS "${CUDA_BIN_DIR}/x64/cufft64_*.dll" "${CUDA_BIN_DIR}/cufft64_*.dll")
    if(NOT CUFFT_DLLS)
        message(FATAL_ERROR "cuFFT DLLs not found! Check your CUDA installation path.")
    endif()
    file(COPY ${CUFFT_DLLS} DESTINATION "${CMAKE_BINARY_DIR}/bin")
    install(FILES ${CUFFT_DLLS} DESTINATION bin)
else()
    # Linux setup (.so files)
    get_target_property(NVRTC_SO CUDA::nvrtc LOCATION)
    get_filename_component(CUDA_SO_DIR "${NVRTC_SO}" DIRECTORY)
    file(GLOB NVRTC_SOS "${CUDA_SO_DIR}/libnvrtc.so*" "${CUDA_SO_DIR}/libnvrtc-builtins.so*")
    file(COPY ${NVRTC_SOS} DESTINATION "${CMAKE_BINARY_DIR}/bin")
    # install(FILES ${NVRTC_SOS} DESTINATION lib)
endif()

set(FILE_LIST
    ${CMAKE_CURRENT_SOURCE_DIR}/@PathSamplingLaunch.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@PathSampling.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterWake.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterRain.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@Waterfall.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@SnowAccumulation.h
    ${CMAKE_SOURCE_DIR}/zeno/src/nodes/@SnowBreakup.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@RainBatch.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@RainScene.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterDevice.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@MegaSurfaceDevice.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@MegaSurfaceSampling.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterSampling.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterFreezing.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@WaterIceOptics.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@StructuredTriangle.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@WaterGeometry.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@WaterCaustics.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@WaterReflection.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@MegaSurfaceGeometry.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SurfaceMotion.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@ClusterDevice.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@ClusterMaterialDevice.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@TextureDelivery.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@TextureResidency.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@TextureFootprint.h
    ${CMAKE_SOURCE_DIR}/projects/rtxmg/@TextureSampling.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterMaterialShader.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterTextureSampling.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterTextureSamplingImpl.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterTextureSampling.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterTextureFallback.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@ClusterTextureHistory.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SobolBurley.h
    ${OPTIX_PATH}/include/@optix.h
    ${OPTIX_PATH}/include/@optix_types.h
    ${OPTIX_PATH}/include/@optix_host.h
    ${OPTIX_PATH}/include/@optix_device.h
    ${OPTIX_PATH}/include/@internal/optix_device_impl.h
    ${OPTIX_PATH}/include/@internal/optix_device_impl_coop_vec.h
    ${OPTIX_PATH}/include/@internal/optix_device_impl_exception.h
    ${OPTIX_PATH}/include/@internal/optix_device_impl_transformations.h

    ${CUDA_PATH}/include/@cuda_fp16.h
    ${CUDA_PATH}/include/@cuda_fp16.hpp
    # ${CUDA_PATH}/include/@nvfunctional
    ${CUDA_PATH}/include/@math_constants.h
    ${CUDA_PATH}/include/@vector_types.h
    ${CUDA_PATH}/include/@vector_functions.h

    ${CMAKE_CURRENT_SOURCE_DIR}/@OptiXToolkit/ShaderUtil/Preprocessor.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@OptiXToolkit/ShaderUtil/SelfIntersectionAvoidance.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@OptiXToolkit/ShaderUtil/CudaSelfIntersectionAvoidance.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@OptiXToolkit/ShaderUtil/OptixSelfIntersectionAvoidance.h

    ${CMAKE_CURRENT_SOURCE_DIR}/OptiXToolkit/ShaderUtil/@SelfIntersectionAvoidanceTypes.h
    ${CMAKE_CURRENT_SOURCE_DIR}/OptiXToolkit/ShaderUtil/SelfIntersectionAvoidance/@SelfIntersectionAvoidanceImpl.h
    ${CMAKE_CURRENT_SOURCE_DIR}/OptiXToolkit/ShaderUtil/@SelfIntersectionAvoidance/CudaSelfIntersectionAvoidanceImpl.h
    ${CMAKE_CURRENT_SOURCE_DIR}/OptiXToolkit/ShaderUtil/@SelfIntersectionAvoidance/OptixSelfIntersectionAvoidanceImpl.h

    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/random.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/helpers.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/climits.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/cstdint.h

    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/curve.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/BufferView.h

    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@sutil/vec_math.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@sutil/Preprocessor.h
    #include <zeno/types/LightObject.h>
    ${CMAKE_SOURCE_DIR}/zeno/include/@zeno/types/LightObject.h
    ${CMAKE_SOURCE_DIR}/zeno/include/@zeno/types/AlternativeAttribute.h

    ${CMAKE_CURRENT_SOURCE_DIR}/@optixPathTracer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DlssLaunchParameters.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DlssMotion.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DlssReflectance.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DlssReflection.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@RenderCamera.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DenoiserDisplay.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@DenoiserGuides.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DisplayColor.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SharcLaunchParameters.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@TraceStuff.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@PTKernel.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@CallableDefault.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@CallableVolume.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@VolumeDensityBake.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@DeflMatShader.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@ShadingNormal.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Mnee.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@MneeMath.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@MneeOptix.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DisneyBRDF.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@DisneyBSDF.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@HairBSDF.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@zxxglslvec.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Bevel.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@IOMat.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@proceduralSky.h

    ${CMAKE_CURRENT_SOURCE_DIR}/@LightSelection.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@LightBounds.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@LightTree.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Octree.h

    ${CMAKE_CURRENT_SOURCE_DIR}/@GeometryAux.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Curves.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Portal.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@OSD.h

    ${CMAKE_CURRENT_SOURCE_DIR}/@Sampling.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Shape.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@PlanarLightGeometry.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@EllipseShape.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SphericalEllipse.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@SphericalEllipseLut.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@Light.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@Light.h
    ${CMAKE_CURRENT_SOURCE_DIR}/@volume.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/@volume.h

    ${NVDB_PATH}/@nanovdb/NanoVDB.h
    ${NVDB_PATH}/@nanovdb/util/Ray.h
    ${NVDB_PATH}/@nanovdb/util/HDDA.h
    # ${NVDB_PATH}/@nanovdb/util/Stencils.h
    ${NVDB_PATH}/@nanovdb/util/SampleFromVoxels.h
    )

list(APPEND FILE_LIST ${SHARC_NVRTC_FILES})
# Embed the demand sampler's device include closure. Do not add duplicate
# ShaderUtil include names: NVRTC rejects duplicate in-memory header names.
zeno_otk_nvrtc_headers(_otk_nvrtc_include)
target_compile_definitions(zeno_texture_feedback_test PRIVATE
    ZENO_TEXTURE_FOOTPRINT_HEADER="${_otk_nvrtc_include}OptiXToolkit/DemandLoading/Texture2D.h")
foreach(_otk_header DeviceContext.h LRU.h Paging.h Texture2D.h Texture2DFootprint.h
                    TextureCascade.h TextureSampler.h TileIndexing.h)
    if(_otk_header STREQUAL "Paging.h" OR _otk_header STREQUAL "TextureSampler.h" OR _otk_header STREQUAL "Texture2D.h" OR _otk_header STREQUAL "TileIndexing.h")
        list(APPEND FILE_LIST "${_otk_nvrtc_include}@OptiXToolkit/DemandLoading/${_otk_header}")
    else()
        list(APPEND FILE_LIST "${CMAKE_SOURCE_DIR}/projects/optix-toolkit/DemandLoading/DemandLoading/include/@OptiXToolkit/DemandLoading/${_otk_header}")
    endif()
endforeach()
list(APPEND FILE_LIST "${_otk_nvrtc_include}@OptiXToolkit/ImageSource/ImageHelpers.h")
list(APPEND FILE_LIST "${CMAKE_SOURCE_DIR}/projects/optix-toolkit/ShaderUtil/include/@OptiXToolkit/ShaderUtil/TextureUtil.h")

set(SHARC_NVRTC_TEST_FILES ${SHARC_NVRTC_FILES})
list(APPEND SHARC_NVRTC_TEST_FILES
    ${CUDA_PATH}/include/@cuda_fp16.h
    ${CUDA_PATH}/include/@cuda_fp16.hpp
    ${CUDA_PATH}/include/@vector_types.h
    ${CUDA_PATH}/include/@vector_functions.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@cuda/cstdint.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@sutil/vec_math.h
    ${CMAKE_CURRENT_SOURCE_DIR}/SDK/@sutil/Preprocessor.h)

set(NVRTC_BUNDLE_SOURCES)
set(SHARC_NVRTC_BUNDLE_SOURCES)
foreach (FILE_INFO IN ITEMS ${FILE_LIST})
    #string(REPLACE "/" "_" ESCAPED_FILE_NAME "${FILE_NAME}")
    string(MD5 ENCODED_FILE "${FILE_INFO}")
    string(REPLACE "@" ";" SEXY_LIST "${FILE_INFO}")
    list(GET SEXY_LIST 0 FILE_PATH)
    list(GET SEXY_LIST 1 FILE_NAME)
    set(FILE_PATH "${FILE_PATH}${FILE_NAME}")
    # Shader contents are embedded at configure time; edits must rerun CMake.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${FILE_PATH}")
    set(DUMMY_SOURCE_FILE ${CMAKE_CURRENT_BINARY_DIR}/${ENCODED_FILE}_bundle.cpp)
    # Use the same compiler input on Windows and in source snapshots. Raw
    # LF/CRLF differences otherwise invalidate the entire NVRTC header cache.
    file(READ "${FILE_PATH}" NVRTC_SOURCE_CONTENTS)
    string(REPLACE "\r\n" "\n" NVRTC_SOURCE_CONTENTS "${NVRTC_SOURCE_CONTENTS}")
    string(SHA256 NVRTC_SOURCE_HASH "${NVRTC_SOURCE_CONTENTS}")
    set(NVRTC_HASH_FILE "${DUMMY_SOURCE_FILE}.sha256")
    set(NVRTC_PREVIOUS_HASH "")
    if (EXISTS "${NVRTC_HASH_FILE}")
        file(READ "${NVRTC_HASH_FILE}" NVRTC_PREVIOUS_HASH)
    endif()
    if (NOT EXISTS "${DUMMY_SOURCE_FILE}" OR
        NOT "${NVRTC_SOURCE_HASH}" STREQUAL "${NVRTC_PREVIOUS_HASH}")

        message(STATUS "Encoding NVRTC header: ${FILE_PATH}")
        string(HEX "${NVRTC_SOURCE_CONTENTS}" HEX_CONTENTS)
        string(REGEX MATCHALL "([A-Za-z0-9][A-Za-z0-9])" SEPARATED_HEX "${HEX_CONTENTS}")
        list(JOIN SEPARATED_HEX ",\n0x" FORMATTED_HEX)
        string(PREPEND FORMATTED_HEX "0x")

        file(WRITE ${DUMMY_SOURCE_FILE} "/* generated from: ${FILE_PATH} */\n#include <vector>\n#include <sutil/sutil.h>\n\nnamespace sutil {\nstatic const unsigned char mydata[] = {\n${FORMATTED_HEX},\n0};\nstatic int helper = (getIncPathTab().push_back(\"${FILE_NAME}\"), getIncFileTab().push_back((const char *)mydata), 0);\n}")

        file(WRITE "${NVRTC_HASH_FILE}" "${NVRTC_SOURCE_HASH}")
    endif()
    list(APPEND NVRTC_BUNDLE_SOURCES ${DUMMY_SOURCE_FILE})
    if(ZENO_WITH_SHARC AND FILE_INFO IN_LIST SHARC_NVRTC_TEST_FILES)
        list(APPEND SHARC_NVRTC_BUNDLE_SOURCES ${DUMMY_SOURCE_FILE})
    endif()
    target_sources(zenovis PRIVATE ${DUMMY_SOURCE_FILE})
endforeach()

add_library(zeno_nvrtc_cache STATIC NvrtcCache.cpp NvrtcCache.h)
set_target_properties(zeno_nvrtc_cache PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(zeno_nvrtc_cache PUBLIC cxx_std_17)
target_link_libraries(zeno_nvrtc_cache PUBLIC CUDA::nvrtc ${CMAKE_DL_LIBS})
if(WIN32)
    find_package(cryptopp CONFIG REQUIRED)
    target_link_libraries(zeno_nvrtc_cache PUBLIC cryptopp::cryptopp)
else()
    target_link_libraries(zeno_nvrtc_cache PUBLIC cryptopp)
endif()
target_link_libraries(zenovis PRIVATE zeno_nvrtc_cache)

add_executable(zeno_nvrtc_helper
    NvrtcCompileHelper.cpp
    NvrtcCompileProtocol.h
    ${NVRTC_BUNDLE_SOURCES}
)
target_include_directories(zeno_nvrtc_helper PRIVATE
    SDK
    SDK/cuda
    SDK/sutil
    .
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(zeno_nvrtc_helper PRIVATE CUDA::nvrtc zeno_nvrtc_cache)
add_dependencies(zenovis zeno_nvrtc_helper)

set(_zeno_saved_vcpkg_applocal_deps "${VCPKG_APPLOCAL_DEPS}")
set(VCPKG_APPLOCAL_DEPS OFF)
add_executable(zeno_sharc_spike_test EXCLUDE_FROM_ALL
    SharcSpikeTest.cpp
    SharcResources.cpp
    NvrtcWorker.cpp
    ${SHARC_NVRTC_BUNDLE_SOURCES})
set(VCPKG_APPLOCAL_DEPS "${_zeno_saved_vcpkg_applocal_deps}")
unset(_zeno_saved_vcpkg_applocal_deps)
target_include_directories(zeno_sharc_spike_test PRIVATE
    SDK
    SDK/cuda
    SDK/sutil
    .
    ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(zeno_sharc_spike_test PRIVATE ZENO_WITH_SHARC=1)
if(MSVC)
    target_compile_options(zeno_sharc_spike_test PRIVATE /EHsc)
endif()
target_link_libraries(zeno_sharc_spike_test PRIVATE
    zeno_nvrtc_cache
    CUDA::cudart_static
    CUDA::nvrtc
    CUDA::cuda_driver)
