find_package(Qt5 COMPONENTS Widgets OpenGL Network REQUIRED)
find_package(Threads REQUIRED)

add_executable(zeno_viewport_frame_mailbox_test EXCLUDE_FROM_ALL
    ../zenoedit-tests/ViewportFrameMailboxTest.cpp)
target_include_directories(zeno_viewport_frame_mailbox_test PRIVATE viewport)
target_link_libraries(zeno_viewport_frame_mailbox_test PRIVATE Qt5::Core Qt5::Gui Threads::Threads)
target_compile_features(zeno_viewport_frame_mailbox_test PRIVATE cxx_std_17)

message(STATUS "Found Qt5 version ${Qt5_VERSION}: ${Qt5_DIR}")

#if (ZENO_WITH_PYTHON3)
#    find_package(Python3 COMPONENTS Development REQUIRED)
#endif()

#add_custom_target(
#    clean_resource_file
#    COMMAND ${CMAKE_COMMAND} -E remove -f ${PROJECT_BINARY_DIR}/ui/zenoedit/qrc_font.o
#    COMMAND ${CMAKE_COMMAND} -E remove -f ${PROJECT_BINARY_DIR}/ui/zenoedit/qrc_icons.o
#)

file(GLOB_RECURSE source CONFIGURE_DEPENDS *.h *.cpp *.ui)
file(GLOB_RECURSE resource CONFIGURE_DEPENDS *.qrc)
file(GLOB_RECURSE bigresource CONFIGURE_DEPENDS *icons.qrc *font.qrc)
FOREACH(item ${resource})
    IF(item IN_LIST bigresource)
        LIST(REMOVE_ITEM resource ${item})
    ENDIF(item IN_LIST bigresource)
ENDFOREACH(item)

qt5_add_big_resources(source ${bigresource})  # cihou msvc: fatal error C1060: compiler is out of heap space
qt5_add_resources(source ${resource})

if (ZENO_WIN32_RC)
    enable_language("RC")
    set (WIN32_RESOURCES ${CMAKE_CURRENT_SOURCE_DIR}/zenoedit.rc)
endif()

add_executable(zenoedit ${source} ${WIN32_RESOURCES})
option(ZENO_CAMERA_RECORDING_UI_TEST "Enable the camera recording integration test in zenoedit" OFF)
if (ZENO_CAMERA_RECORDING_UI_TEST)
    target_sources(zenoedit PRIVATE ../zenoedit-tests/CameraRecordingUiTest.cpp)
    set_property(SOURCE main.cpp APPEND PROPERTY COMPILE_DEFINITIONS ZENO_CAMERA_RECORDING_UI_TEST)
endif()
# Add a dependency to ensure that the resource file is deleted before being regenerated

# add_dependencies(zenoedit clean_resource_file)

set_property(TARGET zenoedit PROPERTY AUTOUIC ON)
set_property(TARGET zenoedit PROPERTY AUTOMOC ON)
set_property(TARGET zenoedit PROPERTY AUTORCC ON)
set_property(TARGET zenoedit PROPERTY WIN32_EXECUTABLE OFF)

if (ZENO_DEBUG_MSVC)
    zeno_dbg_msvc(zenoedit)
endif()

#BEGIN PYTHON IMPORT
if (ZENO_WITH_PYTHON3)
    #find_package(Python3 COMPONENTS Development REQUIRED)
    message(STATUS "python3 libraries for zenoedit: ${Python3_LIBRARIES}")
    message(STATUS "python3 include directories for zenoedit: ${Python3_INCLUDE_DIRS}")
    target_link_libraries(zenoedit PRIVATE ${Python3_LIBRARIES})
    target_include_directories(zenoedit PRIVATE ${Python3_INCLUDE_DIRS})
endif()
#ENDIF

if (NOT ZENO_MULTIPROCESS OR NOT ZENO_IPC_USE_TCP)
    find_package(Threads REQUIRED)
    target_link_libraries(zenoedit PRIVATE Threads::Threads)
endif()
target_link_libraries(zenoedit PRIVATE Qt5::Widgets Qt5::OpenGL Qt5::Network)

#find_package(FFMPEG REQUIRED COMPONENTS avformat avcodec swscale avutil swresample)
#target_link_libraries(zenoedit PRIVATE avformat avcodec swscale avutil swresample)

find_package(FFMPEG REQUIRED)
target_include_directories(zenoedit PRIVATE ${FFMPEG_INCLUDE_DIRS})
target_link_directories(zenoedit PRIVATE ${FFMPEG_LIBRARY_DIRS}) 
target_link_libraries(zenoedit PRIVATE ${FFMPEG_LIBRARIES})

if (WIN32)
    target_link_libraries(zenoedit PRIVATE Dbghelp Version)
    target_link_libraries(zenoedit PRIVATE ws2_32.lib winmm.lib wldap32.lib Advapi32.lib Crypt32.lib)
endif()
target_link_libraries(zenoedit PRIVATE zenoui zenoio zenomodel zenovis)
target_link_libraries(zenoedit PRIVATE zeno)
target_include_directories(zenoedit PRIVATE . .. ../zenoui ../include)
target_include_directories(zenoedit PRIVATE ${Qt5Widgets_PRIVATE_INCLUDE_DIRS})
if(ZENO_LIVESYNC)
    find_package(Crow CONFIG REQUIRED)
    target_link_libraries(zenoedit PRIVATE Crow::Crow)
    target_compile_definitions(zenoedit PRIVATE -DZENO_LIVESYNC)
endif()

if (WIN32)
    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_link_libraries(zenoedit PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/debug/libcrypto.lib
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/debug/libcurl.lib
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/debug/libssl.lib)
    else()
        target_link_libraries(zenoedit PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/release/libcrypto.lib
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/release/libcurl.lib
                ${CMAKE_CURRENT_SOURCE_DIR}/./thr/libs/x64/static/release/libssl.lib)
    endif()
endif()

target_include_directories(zenoedit PRIVATE . .. ./thr/include)


if (ZENO_MULTIPROCESS)
    target_compile_definitions(zenoedit PRIVATE -DZENO_MULTIPROCESS)
    if (ZENO_IPC_USE_TCP)
        target_compile_definitions(zenoedit PRIVATE -DZENO_IPC_USE_TCP)
    endif()
endif()

if (ZENO_OPTIX_PROC)
    target_compile_definitions(zenoedit PRIVATE -DZENO_OPTIX_PROC)
endif()

if (ZENO_HIDE_UI)
    target_compile_definitions(zenoedit PRIVATE -DZENO_HIDE_UI)
endif()

if (ZENO_WIN32_RC)
    target_compile_definitions(zenoedit PRIVATE -DZENO_WIN32_RC)
endif()

if (ZENO_NODESVIEW_OPTIM)
    target_compile_definitions(zenoedit PRIVATE -DZENO_NODESVIEW_OPTIM)
endif()

if (ZENO_INSTALL_TARGET)
    install(TARGETS zenoedit EXPORT ZenoTargets)
endif()

if (ZENO_WITH_PYTHON3)
    target_compile_definitions(zenoedit PRIVATE -DZENO_WITH_PYTHON3)
endif()


add_custom_command(TARGET zenoedit PRE_BUILD COMMAND ${CMAKE_COMMAND} -E copy_directory ${PROJECT_SOURCE_DIR}/hdr ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/hdr)