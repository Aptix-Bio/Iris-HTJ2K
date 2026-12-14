# Iris-HTJ2K: the HTJ2K codec of the Iris family (ITU-T T.814), its CPU path in Highway through Iris::SIMD.
# RTM Build_01 (development/PIPELINE.md, rules 3, 5 and 6).
cmake_minimum_required(VERSION 3.24)

# Release by default (PIPELINE.md, rule 5): a kernel built at -O0 runs many times slower, and a configure
# that names no build type would otherwise build it so.
get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "The build type; Release when none is named" FORCE)
endif()

project(IrisHtj2k VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/dependencies.cmake)
include(FetchContent)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(IRIS_HTJ2K_BUILD_TESTS "Build Iris-HTJ2K's tests (Catch2)" ${PROJECT_IS_TOP_LEVEL})

# Each dependency: an installed package if CMake finds one, else its pinned archive (CONTRIBUTING.md rule 8).
FetchContent_Declare(IrisHeaders
    URL      https://github.com/Aptix-Bio/Iris-Headers/archive/${IRIS_HTJ2K_DEP_HEADERS_COMMIT}.tar.gz
    URL_HASH SHA256=${IRIS_HTJ2K_DEP_HEADERS_SHA256}
    SYSTEM
    FIND_PACKAGE_ARGS CONFIG)
set(HWY_ENABLE_TESTS    OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB  OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL  OFF CACHE BOOL "" FORCE)
FetchContent_Declare(hwy
    URL      https://github.com/google/highway/archive/refs/tags/${IRIS_HTJ2K_DEP_HWY}.tar.gz
    URL_HASH SHA256=${IRIS_HTJ2K_DEP_HWY_SHA256}
    SYSTEM
    FIND_PACKAGE_ARGS ${IRIS_HTJ2K_DEP_HWY_MIN} CONFIG)
FetchContent_MakeAvailable(IrisHeaders hwy)
# A fetched Iris-Headers defines IrisHeaders and a fetched Highway hwy; installed, they are Iris::IrisHeaders
# and hwy::hwy. The library links the installed names.
if(NOT TARGET Iris::IrisHeaders)
    add_library(Iris::IrisHeaders ALIAS IrisHeaders)
endif()
if(NOT TARGET hwy::hwy)
    add_library(hwy::hwy ALIAS hwy)
endif()

# The warning set, as errors; MSVC's equivalent under cl and ClangCL.
if(MSVC)
    set(IRIS_HTJ2K_WARNINGS /W4 /WX)
else()
    set(IRIS_HTJ2K_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror)
endif()

# The library. Highway is a private dependency (CONTRIBUTING.md rule 4): the public header includes only the
# standard library and Iris-Headers.
add_library(IrisHtj2k STATIC src/IrisHtj2kTransforms.cpp src/IrisHtj2kBlock.cpp src/IrisHtj2kDecode.cpp)
add_library(Iris::Htj2k ALIAS IrisHtj2k)
target_include_directories(IrisHtj2k PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
# src/ too: each dynamically dispatched source names itself to Highway's foreach_target.h (HWY_TARGET_INCLUDE), which
# includes it again by that name; GCC and Clang search the include path for it, as MSVC need not.
target_include_directories(IrisHtj2k PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(IrisHtj2k PUBLIC Iris::IrisHeaders PRIVATE hwy::hwy)
target_compile_options(IrisHtj2k PRIVATE ${IRIS_HTJ2K_WARNINGS})
set_target_properties(IrisHtj2k PROPERTIES EXPORT_NAME Htj2k)

# The GPU stages (IrisHtj2kDevice.hpp; RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06): their
# shaders, compiled from Slang to SPIR-V and embedded in headers, and their recording functions, which run on the
# device a consumer supplies (DeviceQuestion_8). The library holds no Vulkan code. Off by default, so a consumer that
# does not ask for them needs no Slang compiler; every CI cell builds them.
option(IRIS_HTJ2K_GPU "Build the GPU stages' shaders and recording functions" OFF)
if(IRIS_HTJ2K_GPU)
    # slangc, a host tool at the pinned release: the one cmake/fetch_slang.cmake fetched into dependencies/, else the
    # Vulkan SDK's, or one on PATH.
    find_program(IRIS_HTJ2K_SLANGC slangc
                 HINTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/slang-${IRIS_HTJ2K_DEP_SLANG}/bin" "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    if(NOT IRIS_HTJ2K_SLANGC)
        message(FATAL_ERROR "IRIS_HTJ2K_GPU needs Slang's compiler, slangc ${IRIS_HTJ2K_DEP_SLANG}: searched PATH and "
                            "VULKAN_SDK ('$ENV{VULKAN_SDK}'). Install it, or configure with -DIRIS_HTJ2K_GPU=OFF.")
    endif()
    execute_process(COMMAND ${IRIS_HTJ2K_SLANGC} -v OUTPUT_VARIABLE slang_version ERROR_VARIABLE slang_version
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
    if(NOT slang_version STREQUAL IRIS_HTJ2K_DEP_SLANG)
        message(FATAL_ERROR "${IRIS_HTJ2K_SLANGC} is Slang '${slang_version}'; the shaders are pinned to ${IRIS_HTJ2K_DEP_SLANG}")
    endif()

    # Each stage's shader: Slang to SPIR-V, then its words into a header of their own, with the constants
    # defined here once, for slangc and for the header alike.
    set(IRIS_HTJ2K_GENERATED ${CMAKE_CURRENT_BINARY_DIR}/generated)
    set(shader_headers "")
    function(iris_htj2k_shader source name header)
        set(constants ${ARGN})
        set(spirv ${IRIS_HTJ2K_GENERATED}/${source}.spv)
        list(TRANSFORM constants PREPEND "-D" OUTPUT_VARIABLE slang_defines)
        add_custom_command(OUTPUT ${spirv}
            COMMAND ${IRIS_HTJ2K_SLANGC} ${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/${source}.slang ${slang_defines}
                    -target spirv -profile spirv_1_3 -stage compute -entry main -O2 -o ${spirv}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/${source}.slang
            COMMENT "slangc ${source}.slang"
            VERBATIM)
        add_custom_command(OUTPUT ${IRIS_HTJ2K_GENERATED}/${header}
            COMMAND ${CMAKE_COMMAND} -DSPIRV=${spirv} -DNAME=${name} -DOUTPUT=${IRIS_HTJ2K_GENERATED}/${header}
                    "-DCONSTANTS=${constants}" -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
            DEPENDS ${spirv} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
            VERBATIM)
        set(shader_headers ${shader_headers} ${IRIS_HTJ2K_GENERATED}/${header} PARENT_SCOPE)
    endfunction()
    # RTM Device_02: the inverse colour stage, its workgroup and pixels an invocation.
    iris_htj2k_shader(inverse_colour INVERSE_COLOUR IrisHtj2kShaderInverseColour.hpp WORKGROUP=64 PIXELS_AN_INVOCATION=4)
    # RTM Device_03: the HT cleanup stage, a code block an invocation.
    iris_htj2k_shader(ht_cleanup HT_CLEANUP IrisHtj2kShaderHtCleanup.hpp WORKGROUP=64)
    # RTM Device_04: the inverse wavelet stage, an output sample an invocation.
    iris_htj2k_shader(inverse_53 INVERSE_53 IrisHtj2kShaderInverse53.hpp WORKGROUP=256)
    add_custom_target(IrisHtj2kShaders DEPENDS ${shader_headers})

    target_sources(IrisHtj2k PRIVATE src/IrisHtj2kCleanupStage.cpp)
    add_dependencies(IrisHtj2k IrisHtj2kShaders)
    target_include_directories(IrisHtj2k PUBLIC $<BUILD_INTERFACE:${IRIS_HTJ2K_GENERATED}>)
endif()

if(IRIS_HTJ2K_BUILD_TESTS)
    FetchContent_Declare(Catch2
        URL      https://github.com/catchorg/Catch2/archive/refs/tags/v${IRIS_HTJ2K_DEP_CATCH2}.tar.gz
        URL_HASH SHA256=${IRIS_HTJ2K_DEP_CATCH2_SHA256}
        SYSTEM
        FIND_PACKAGE_ARGS 3 CONFIG)
    FetchContent_MakeAvailable(Catch2)
    if(catch2_SOURCE_DIR)
        list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
    endif()
    include(CTest)
    include(Catch)
    # RTM Transform_01, Transform_02: the kernels against T.800's equations. RTM Codestream_01, Tier2_01,
    # BlockDecode_01, FrameDecode_01: the frame decoder against T.800 and T.814.
    add_executable(IrisHtj2kTests tests/transforms_test.cpp tests/decode_test.cpp)
    # RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06: the stages' recording functions, on a
    # device that records their dispatches. The stages are held to the CPU kernels on a GPU where the device lives.
    if(IRIS_HTJ2K_GPU)
        target_sources(IrisHtj2kTests PRIVATE tests/stages_test.cpp)
    endif()
    target_link_libraries(IrisHtj2kTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain)
    target_compile_options(IrisHtj2kTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
    # Every case's bound: no test hangs a cell.
    catch_discover_tests(IrisHtj2kTests PROPERTIES TIMEOUT 180)
endif()

# The CMake package IrisHtj2k, for a consumer's find_package and Iris-Slide's port. Installed only when
# Iris-Headers and Highway were themselves found as installed packages, since the package names them as
# dependencies to find again and a fetched copy is installed nowhere.
get_target_property(headers_imported Iris::IrisHeaders IMPORTED)
get_target_property(hwy_imported hwy::hwy IMPORTED)
if(NOT (headers_imported AND hwy_imported) AND NOT PROJECT_IS_TOP_LEVEL)
    message(WARNING "Iris-HTJ2K installs no CMake package: Iris-Headers or Highway was fetched, not found as a package")
endif()
if(headers_imported AND hwy_imported)
    install(TARGETS IrisHtj2k EXPORT IrisHtj2kTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES include/IrisHtj2k.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    if(IRIS_HTJ2K_GPU)
        install(FILES include/IrisHtj2kDevice.hpp ${shader_headers}
                DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    endif()
    install(EXPORT IrisHtj2kTargets NAMESPACE Iris:: DESTINATION ${CMAKE_INSTALL_DATADIR}/IrisHtj2k)
    configure_package_config_file(cmake/IrisHtj2kConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/IrisHtj2kConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_DATADIR}/IrisHtj2k)
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/IrisHtj2kConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/IrisHtj2kConfig.cmake
                  ${CMAKE_CURRENT_BINARY_DIR}/IrisHtj2kConfigVersion.cmake
            DESTINATION ${CMAKE_INSTALL_DATADIR}/IrisHtj2k)
endif()
