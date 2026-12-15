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
add_library(IrisHtj2k STATIC src/IrisHtj2kTransforms.cpp src/IrisHtj2kBlock.cpp src/IrisHtj2kDecode.cpp src/IrisHtj2kTargets.cpp)
add_library(Iris::Htj2k ALIAS IrisHtj2k)
# include/ holds the codec's one public header, priv/ the device layer's (CONTRIBUTING.md rules 7 and 15); both are
# installed into one include directory, so a consumer includes either by its name alone.
target_include_directories(IrisHtj2k PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/priv>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
# src/ too: each dynamically dispatched source names itself to Highway's foreach_target.h (HWY_TARGET_INCLUDE), which
# includes it again by that name; GCC and Clang search the include path for it, as MSVC need not.
target_include_directories(IrisHtj2k PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(IrisHtj2k PUBLIC Iris::IrisHeaders PRIVATE hwy::hwy)
target_compile_options(IrisHtj2k PRIVATE ${IRIS_HTJ2K_WARNINGS})
set_target_properties(IrisHtj2k PROPERTIES EXPORT_NAME Htj2k)

# The GPU stages (priv/IrisHtj2kDevice.hpp; RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06): their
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
    # RTM Device_03: the HT cleanup stage, a code block an invocation. Its constants beside the workgroup are the one
    # list both sides take: a block's words and their fields and the statuses, which IrisHtj2kDevice.hpp reads from
    # the shader's header, and the CPU decoder's packing and limits (src/IrisHtj2kBlock.hpp), which
    # IrisHtj2kCleanupStage.cpp holds equal to these at compile time.
    iris_htj2k_shader(ht_cleanup HT_CLEANUP IrisHtj2kShaderHtCleanup.hpp WORKGROUP=64
        BLOCK_WORDS=8 BLOCK_WORD_OFFSET=0 BLOCK_WORD_LENGTH=1 BLOCK_WORD_SIZE=2 BLOCK_WORD_PLANES=3 BLOCK_WORD_FIRST=4 BLOCK_WORD_STRIDE=5
        BLOCK_HEIGHT_SHIFT=16 BLOCK_SIDE_MASK=65535 BLOCK_KMAX_SHIFT=8 BLOCK_PLANES_MASK=255
        STATUS_DECODED=0 STATUS_SEGMENT=1 STATUS_EXPONENT=2 STATUS_OVERRUN=3 STATUS_BLOCK=4
        SIDE_MAX=1024 SAMPLES_MAX=4096 KMAX_MAX=30 SCUP_MAX=4079 SCUP_LOW_BITS=4
        VLC_LENGTH_MASK=7 VLC_U_OFF_SHIFT=3 VLC_RHO_SHIFT=4 VLC_E_1_SHIFT=8 VLC_E_K_SHIFT=12 VLC_CODEWORD_BITS=7
        VLC_TABLE_ENTRIES=1024 VLC_STUFFING_AFTER=143 VLC_STUFFED_LSBS=127
        UVLC_INDEX_BITS=6 UVLC_TABLE_ENTRIES=320 UVLC_FIELD_MASK=15 UVLC_SUFFIX_SHIFT=4 UVLC_FIRST_SUFFIX_SHIFT=8
        UVLC_U0_SHIFT=12 UVLC_U1_SHIFT=16 EMAX_MIN=2 RHO_RIGHT_BITS=12 RHO_BOTTOM_BITS=10 RHO_ALL_BITS=15 MAGSGN_SLACK_BYTES=16
        MEL_STATE_MAX=12 MEL_LOW_STATES=8 MEL_NIBBLE_BITS=4 MEL_E_LOW=0x22111000 MEL_E_HIGH=0x54332
        UVLC_MODE_FIRST=1 UVLC_MODE_SECOND=2 UVLC_MODE_BOTH=3 UVLC_MODE_BOTH_MEL=4 BYTE_BITS=8 STUFFED_BYTE_BITS=7
        SAMPLE_TOP_LEFT=0 SAMPLE_BOTTOM_LEFT=1 SAMPLE_TOP_RIGHT=2 SAMPLE_BOTTOM_RIGHT=3)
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

    # The second implementations the round trip holds the decoder to (cmake/dependencies.cmake), static, their own
    # tools, tests and file-format support off. Set in a function's scope, so their options leave this project's
    # BUILD_TESTING and BUILD_SHARED_LIBS as they are; OpenJPH asks for CMake 3.12, whose option() would otherwise
    # override a variable set here (policy CMP0077).
    function(iris_htj2k_second_implementations)
        set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_TESTING OFF)
        set(BUILD_CODEC OFF)
        set(OJPH_BUILD_EXECUTABLES OFF)
        set(OJPH_ENABLE_TIFF_SUPPORT OFF)
        FetchContent_Declare(openjph
            URL      https://github.com/aous72/OpenJPH/archive/refs/tags/${IRIS_HTJ2K_DEP_OPENJPH}.tar.gz
            URL_HASH SHA256=${IRIS_HTJ2K_DEP_OPENJPH_SHA256}
            SYSTEM)
        FetchContent_Declare(openjpeg
            URL      https://github.com/uclouvain/openjpeg/archive/refs/tags/v${IRIS_HTJ2K_DEP_OPENJPEG}.tar.gz
            URL_HASH SHA256=${IRIS_HTJ2K_DEP_OPENJPEG_SHA256}
            SYSTEM)
        FetchContent_MakeAvailable(openjph openjpeg)
        set(openjpeg_SOURCE_DIR ${openjpeg_SOURCE_DIR} PARENT_SCOPE)
        set(openjpeg_BINARY_DIR ${openjpeg_BINARY_DIR} PARENT_SCOPE)
    endfunction()
    # RTM Transform_01, Transform_02: the kernels against T.800's equations. RTM Codestream_01, Tier2_01,
    # BlockDecode_01, FrameDecode_01: the frame decoder against T.800 and T.814.
    # RTM RoundTrip_01, RoundTrip_02, RoundTrip_03: frames encoded by OpenJPH (from JPEG 2000 lossless frames OpenJPEG
    # encodes and decodes, for the J2K chain and the RMS case), decoded by OpenJPEG and by every Highway target built here.
    add_executable(IrisHtj2kTests tests/transforms_test.cpp tests/decode_test.cpp tests/block_test.cpp tests/packet_test.cpp
                                  tests/roundtrip_frames.cpp tests/openjpeg_codec.cpp tests/roundtrip_test.cpp)
    # RTM Device_01, Device_02, Device_03, Device_04, Device_05, Device_06: the stages' recording functions, on a
    # device that records their dispatches.
    if(IRIS_HTJ2K_GPU)
        target_sources(IrisHtj2kTests PRIVATE tests/stages_test.cpp)
    endif()
    iris_htj2k_second_implementations()
    # OpenJPEG caches one output directory for every executable and library (EXECUTABLE_OUTPUT_PATH, LIBRARY_OUTPUT_PATH),
    # which this directory would otherwise read too; empty here, its targets are written where the generator puts them.
    set(EXECUTABLE_OUTPUT_PATH "")
    set(LIBRARY_OUTPUT_PATH "")
    # The round trip runs each SIMD target this build compiled through Iris::SIMD (simd_targets, choose_simd_target), so
    # no test includes Highway (CONTRIBUTING.md rule 4).
    target_link_libraries(IrisHtj2kTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain openjph openjp2)
    target_include_directories(IrisHtj2kTests SYSTEM PRIVATE ${openjpeg_SOURCE_DIR}/src/lib/openjp2 ${openjpeg_BINARY_DIR}/src/lib/openjp2)
    target_compile_options(IrisHtj2kTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
    # On wasm32 the heap grows past Emscripten's fixed 16 MiB: the round trip holds its frames' images and codestreams,
    # and OpenJPEG its working memory, together past it.
    if(EMSCRIPTEN)
        target_link_options(IrisHtj2kTests PRIVATE -sALLOW_MEMORY_GROWTH=1)
    endif()
    # Every case's bound: no test hangs a cell.
    catch_discover_tests(IrisHtj2kTests PROPERTIES TIMEOUT 180)

    # RTM Device_07: the stages' shaders run on a Vulkan device of the tests' own (tests/vulkan_test_device.hpp), against
    # the oracles and the round trip; their own executable, so a cell without a Vulkan driver builds and runs the rest.
    # Every Linux cell turns it on with Mesa's software driver, lavapipe; a machine with a GPU runs it there. The
    # library itself holds no Vulkan code (DeviceQuestion_8).
    option(IRIS_HTJ2K_TEST_VULKAN "Run the GPU stages' shaders on a Vulkan device in the tests" OFF)
    if(IRIS_HTJ2K_TEST_VULKAN)
        if(NOT IRIS_HTJ2K_GPU)
            message(FATAL_ERROR "IRIS_HTJ2K_TEST_VULKAN runs the GPU stages: configure with -DIRIS_HTJ2K_GPU=ON as well")
        endif()
        # Sources only: neither project's own CMake runs (SOURCE_SUBDIR names no directory of theirs).
        FetchContent_Declare(VulkanHeaders
            URL      https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/${IRIS_HTJ2K_DEP_VULKAN_HEADERS}.tar.gz
            URL_HASH SHA256=${IRIS_HTJ2K_DEP_VULKAN_HEADERS_SHA256}
            SOURCE_SUBDIR none
            SYSTEM)
        FetchContent_Declare(volk
            URL      https://github.com/zeux/volk/archive/refs/tags/${IRIS_HTJ2K_DEP_VOLK}.tar.gz
            URL_HASH SHA256=${IRIS_HTJ2K_DEP_VOLK_SHA256}
            SOURCE_SUBDIR none
            SYSTEM)
        FetchContent_MakeAvailable(VulkanHeaders volk)
        add_executable(IrisHtj2kGpuTests tests/gpu_oracle_test.cpp tests/roundtrip_frames.cpp tests/openjpeg_codec.cpp)
        target_link_libraries(IrisHtj2kGpuTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain openjph openjp2 ${CMAKE_DL_LIBS})
        target_include_directories(IrisHtj2kGpuTests SYSTEM PRIVATE ${vulkanheaders_SOURCE_DIR}/include ${volk_SOURCE_DIR}
                                   ${openjpeg_SOURCE_DIR}/src/lib/openjp2 ${openjpeg_BINARY_DIR}/src/lib/openjp2)
        target_compile_options(IrisHtj2kGpuTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
        catch_discover_tests(IrisHtj2kGpuTests PROPERTIES TIMEOUT 180)
    endif()

    # RTM RoundTrip_03: a real slide's frames, on a machine that holds it (cmake/integration_tests.cmake).
    option(IRIS_HTJ2K_INTEGRATION_TESTS "Build the integration tests, which read a local slide through libdicom" OFF)
    if(IRIS_HTJ2K_INTEGRATION_TESTS)
        include(${CMAKE_CURRENT_LIST_DIR}/cmake/integration_tests.cmake)
        iris_htj2k_integration_tests()
    endif()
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
        install(FILES priv/IrisHtj2kDevice.hpp ${shader_headers}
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
