# The integration tests (IRIS_HTJ2K_INTEGRATION_TESTS; RTM RoundTrip_03): a real slide's frames through the library, on
# a machine that holds the slide. libdicom (MIT) reads the slide's DICOM for these tests alone; the library and the unit
# tests never link it, and no CI cell builds them.
#
# libdicom builds with Meson, so FetchContent cannot build it; it is found as an installed package, the vcpkg port's
# CMake package (unofficial-libdicom, the port Iris-Slide links, libdicom 1.3.0 at Iris-Slide's vcpkg baseline) or else
# pkg-config's libdicom. Name the package's directory alone (-Dunofficial-libdicom_DIR=<vcpkg tree>/share/unofficial-libdicom),
# since a whole vcpkg tree on CMAKE_PREFIX_PATH would also stand its own Iris-Headers and Highway in for the pinned ones.
# A function, so its variables stay in its own scope.
function(iris_htj2k_integration_tests)
    find_package(unofficial-libdicom CONFIG QUIET)
    set(dicom unofficial::libdicom::dicom)
    if(NOT TARGET ${dicom})
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(libdicom QUIET IMPORTED_TARGET libdicom)
        endif()
        set(dicom PkgConfig::libdicom)
    endif()
    if(NOT TARGET ${dicom})
        message(FATAL_ERROR "IRIS_HTJ2K_INTEGRATION_TESTS needs libdicom: neither the CMake package unofficial-libdicom "
                            "(unofficial-libdicom_DIR '${unofficial-libdicom_DIR}') nor pkg-config's libdicom was found. Install it "
                            "(vcpkg install libdicom), or configure with -DIRIS_HTJ2K_INTEGRATION_TESTS=OFF.")
    endif()
    # Iris-Headers' Iris::Memory, the file access every Iris repository shares: its source compiled here, as Iris-Slide
    # compiles it, from the Iris-Headers this build fetched (or the source an installed package carries), without this
    # project's warning set, since it is Iris-Headers' code.
    if(NOT DEFINED irisheaders_SOURCE_DIR)
        set(irisheaders_SOURCE_DIR "${IrisHeaders_DIR}/source")
    endif()
    if(NOT EXISTS "${irisheaders_SOURCE_DIR}/src/IrisMemory.cpp")
        message(FATAL_ERROR "IRIS_HTJ2K_INTEGRATION_TESTS needs Iris-Headers' src/IrisMemory.cpp: not under '${irisheaders_SOURCE_DIR}'")
    endif()
    add_library(IrisHtj2kIrisMemory OBJECT "${irisheaders_SOURCE_DIR}/src/IrisMemory.cpp")
    target_include_directories(IrisHtj2kIrisMemory PUBLIC "${irisheaders_SOURCE_DIR}/priv")
    target_link_libraries(IrisHtj2kIrisMemory PUBLIC Iris::IrisHeaders)
    add_executable(IrisHtj2kIntegrationTests tests/rms_case_test.cpp tests/roundtrip_frames.cpp tests/openjpeg_codec.cpp)
    target_link_libraries(IrisHtj2kIntegrationTests PRIVATE Iris::Htj2k Catch2::Catch2WithMain openjph openjp2 ${dicom} IrisHtj2kIrisMemory)
    target_include_directories(IrisHtj2kIntegrationTests SYSTEM PRIVATE ${openjpeg_SOURCE_DIR}/src/lib/openjp2 ${openjpeg_BINARY_DIR}/src/lib/openjp2)
    target_compile_options(IrisHtj2kIntegrationTests PRIVATE ${IRIS_HTJ2K_WARNINGS})
    # With the tests' Vulkan device (IRIS_HTJ2K_TEST_VULKAN), the slide's frames also decode through the GPU stages.
    if(IRIS_HTJ2K_TEST_VULKAN)
        target_compile_definitions(IrisHtj2kIntegrationTests PRIVATE IRIS_HTJ2K_TEST_VULKAN)
        target_include_directories(IrisHtj2kIntegrationTests SYSTEM PRIVATE ${vulkanheaders_SOURCE_DIR}/include ${volk_SOURCE_DIR})
        target_link_libraries(IrisHtj2kIntegrationTests PRIVATE ${CMAKE_DL_LIBS})
    endif()
    # A whole slide takes minutes, so its bound is an hour; labelled, so `ctest -LE integration` leaves it out.
    catch_discover_tests(IrisHtj2kIntegrationTests PROPERTIES TIMEOUT 3600 LABELS integration)
endfunction()
