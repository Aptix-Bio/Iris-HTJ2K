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
target_link_libraries(IrisHtj2k PUBLIC Iris::IrisHeaders PRIVATE hwy::hwy)
target_compile_options(IrisHtj2k PRIVATE ${IRIS_HTJ2K_WARNINGS})
set_target_properties(IrisHtj2k PROPERTIES EXPORT_NAME Htj2k)

# The device layer (IrisHtj2kDevice.hpp; RTM Device_01, Device_02): the GPU stages' shaders, compiled
# from Slang to SPIR-V and embedded in a header, and the rudimentary Vulkan device that runs them.
# Off by default until the CI cells carry Slang's compiler and a Vulkan driver, so a consumer's build,
# Iris-Slide's port among them, is unchanged by it.
option(IRIS_HTJ2K_GPU "Build the GPU stages and the rudimentary Vulkan device" OFF)
if(IRIS_HTJ2K_GPU)
    # Sources only: neither project's own CMake runs (SOURCE_SUBDIR names no directory of theirs).
    FetchContent_Declare(VulkanHeaders
        URL      https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${IRIS_HTJ2K_DEP_VULKAN_HEADERS}.tar.gz
        URL_HASH SHA256=${IRIS_HTJ2K_DEP_VULKAN_HEADERS_SHA256}
        SOURCE_SUBDIR none
        SYSTEM
        FIND_PACKAGE_ARGS CONFIG)
    FetchContent_Declare(volk
        URL      https://github.com/zeux/volk/archive/refs/tags/${IRIS_HTJ2K_DEP_VOLK}.tar.gz
        URL_HASH SHA256=${IRIS_HTJ2K_DEP_VOLK_SHA256}
        SOURCE_SUBDIR none
        SYSTEM
        FIND_PACKAGE_ARGS CONFIG)
    FetchContent_MakeAvailable(VulkanHeaders volk)
    add_library(IrisHtj2kVulkanSources INTERFACE)
    if(TARGET Vulkan::Headers)
        target_link_libraries(IrisHtj2kVulkanSources INTERFACE Vulkan::Headers)
    else()
        target_include_directories(IrisHtj2kVulkanSources SYSTEM INTERFACE ${vulkanheaders_SOURCE_DIR}/include)
    endif()
    if(TARGET volk::volk_headers)
        target_link_libraries(IrisHtj2kVulkanSources INTERFACE volk::volk_headers)
    else()
        target_include_directories(IrisHtj2kVulkanSources SYSTEM INTERFACE ${volk_SOURCE_DIR})
    endif()

    # slangc, a host tool: the Vulkan SDK's, or one on PATH, at the pinned release.
    find_program(IRIS_HTJ2K_SLANGC slangc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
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
    add_custom_target(IrisHtj2kShaders DEPENDS ${shader_headers})

    target_sources(IrisHtj2k PRIVATE src/IrisHtj2kVulkan.cpp src/IrisHtj2kCleanupStage.cpp)
    # Vulkan's structures are filled by designated initializers that leave pNext and every field not
    # needed at its zero default, the API's own idiom; Clang's -Wmissing-designated-field-initializers
    # (in its -Wextra, and under ClangCL's /W4) would refuse each one, so it is turned off for this
    # one source. AppleClang matches too.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(src/IrisHtj2kVulkan.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-designated-field-initializers")
    endif()
    add_dependencies(IrisHtj2k IrisHtj2kShaders)
    target_include_directories(IrisHtj2k PUBLIC $<BUILD_INTERFACE:${IRIS_HTJ2K_GENERATED}>)
    # Compile-time only, so nothing of Vulkan enters the library's link interface; volk opens the
    # loader at run time, through dlopen where the platform needs a library for it.
    target_link_libraries(IrisHtj2k PRIVATE $<BUILD_INTERFACE:IrisHtj2kVulkanSources> PUBLIC ${CMAKE_DL_LIBS})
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
    # RTM Device_01, Device_02: the device layer, on the device this machine offers.
    if(IRIS_HTJ2K_GPU)
        target_sources(IrisHtj2kTests PRIVATE tests/device_test.cpp)
    endif()
    target_link_libraries(IrisHtj2kTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain)
    target_compile_options(IrisHtj2kTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
    # The device tests run under the Khronos validation layer: the Vulkan SDK's, added to the loader's
    # search where VULKAN_SDK names one, since a system loader lists only the layers registered with it.
    set(test_environment "")
    # The SDK keeps its layer manifests in Bin on Windows and in share/vulkan/explicit_layer.d elsewhere.
    if(IRIS_HTJ2K_GPU AND DEFINED ENV{VULKAN_SDK})
        file(TO_CMAKE_PATH "$ENV{VULKAN_SDK}" vulkan_sdk)
        if(WIN32)
            set(test_environment "VK_ADD_LAYER_PATH=${vulkan_sdk}/Bin")
        else()
            set(test_environment "VK_ADD_LAYER_PATH=${vulkan_sdk}/share/vulkan/explicit_layer.d")
        endif()
    endif()
    # Every case waits only through a bound (a device test's flush waits at most 10 s); the timeout
    # bounds the whole case too, so no test hangs a cell.
    catch_discover_tests(IrisHtj2kTests PROPERTIES ENVIRONMENT "${test_environment}" TIMEOUT 180)
    if(IRIS_HTJ2K_GPU)
        # RTM Device_01: the case with no driver, hidden from discovery, run with the loader pointed at
        # a driver manifest that does not exist, so it runs on every cell with or without a GPU.
        set(no_driver "${CMAKE_CURRENT_BINARY_DIR}/no_such_driver.json")
        add_test(NAME "With no Vulkan driver the device is not made and a warning says why"
                 COMMAND IrisHtj2kTests "With no Vulkan driver the device is not made and a warning says why")
        set_tests_properties("With no Vulkan driver the device is not made and a warning says why" PROPERTIES
            ENVIRONMENT "VK_DRIVER_FILES=${no_driver};VK_ICD_FILENAMES=${no_driver}" TIMEOUT 180)
    endif()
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
