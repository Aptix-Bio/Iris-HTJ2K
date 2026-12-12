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
add_library(IrisHtj2k STATIC src/IrisHtj2kTransforms.cpp)
add_library(Iris::Htj2k ALIAS IrisHtj2k)
target_include_directories(IrisHtj2k PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(IrisHtj2k PUBLIC Iris::IrisHeaders PRIVATE hwy::hwy)
target_compile_options(IrisHtj2k PRIVATE ${IRIS_HTJ2K_WARNINGS})
set_target_properties(IrisHtj2k PROPERTIES EXPORT_NAME Htj2k)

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
    # RTM Transform_01, Transform_02: the kernels against T.800's equations.
    add_executable(IrisHtj2kTests tests/transforms_test.cpp)
    target_link_libraries(IrisHtj2kTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain)
    target_compile_options(IrisHtj2kTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
    catch_discover_tests(IrisHtj2kTests)
endif()

# The CMake package IrisHtj2k, for a consumer's find_package and Iris-Slide's port. Installed only when
# Iris-Headers and Highway were themselves found as installed packages, since the package names them as
# dependencies to find again and a fetched copy is installed nowhere.
get_target_property(headers_imported Iris::IrisHeaders IMPORTED)
get_target_property(hwy_imported hwy::hwy IMPORTED)
if(headers_imported AND hwy_imported)
    install(TARGETS IrisHtj2k EXPORT IrisHtj2kTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES include/IrisHtj2k.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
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
