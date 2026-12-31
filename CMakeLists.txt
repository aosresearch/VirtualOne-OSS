cmake_minimum_required(VERSION 3.20)

project(Dm2qEmulator CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -g")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

add_compile_options(
    -fno-exceptions
    -fno-rtti
    -Wall
    -Wextra
    -Wno-unused-parameter
)

# For example -DDM2Q_SANITIZE=address,undefined
set(DM2Q_SANITIZE "" CACHE STRING "Comma-separated -fsanitize= list, for example address,undefined")
if(DM2Q_SANITIZE)
    add_compile_options(-fsanitize=${DM2Q_SANITIZE} -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${DM2Q_SANITIZE})
endif()

find_package(Threads REQUIRED)

file(GLOB EMULATOR_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)
list(REMOVE_ITEM EMULATOR_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/Main.cpp)

if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    enable_language(OBJCXX ASM)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(DM2Q_MCPU "native" CACHE STRING "-mcpu value; use apple-m1 for a binary that runs on every Apple silicon Mac")
    add_compile_options(-mcpu=${DM2Q_MCPU} $<$<CONFIG:Release>:-flto=thin>)
    add_link_options($<$<CONFIG:Release>:-flto=thin>)
    list(APPEND EMULATOR_SOURCES
        src/Platform/HvfMac.cpp
        src/Platform/Arm32Hvf.cpp
        src/Platform/Arm32Jit.cpp
        src/Platform/Arm32JitArm.cpp
        src/Platform/Arm32JitNeon.cpp
        src/Platform/Arm32JitOps.cpp
        src/Platform/Arm32JitThumb.cpp
        src/Platform/JitMemory.cpp
        src/Platform/HostVideoMac.cpp
        src/Platform/MetalGpu.mm
        src/Platform/GpuMetal.mm
        src/Platform/Ir3MslHost.mm
        src/Platform/MacInput.mm
        src/Platform/MacDisplay.mm)
    # Arm32Hvf.hpp is portable and no longer pulls in Hypervisor.framework for this file.
    set_source_files_properties(src/Platform/Arm32Hvf.cpp PROPERTIES COMPILE_OPTIONS "-include;Hypervisor/Hypervisor.h")

    add_library(dm2q-core STATIC ${EMULATOR_SOURCES})
    target_link_libraries(dm2q-core PUBLIC "-framework Hypervisor" "-framework AppKit" "-framework Metal" "-framework VideoToolbox" "-framework CoreMedia"
        "-framework CoreVideo" "-framework CoreFoundation" "-framework QuartzCore" "-framework IOSurface" "-framework Accelerate" "-framework SceneKit" compression)
    target_include_directories(dm2q-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/Include)
    target_link_libraries(dm2q-core PUBLIC Threads::Threads)

    add_executable(dm2q-emu src/Main.cpp)
    target_link_libraries(dm2q-emu PRIVATE dm2q-core)
    target_link_options(dm2q-emu PRIVATE "-Wl,-force_load,$<TARGET_FILE:dm2q-core>")
    add_custom_command(TARGET dm2q-emu POST_BUILD COMMAND codesign --force --sign -
        --entitlements ${CMAKE_CURRENT_SOURCE_DIR}/tools/macos/entitlements.plist $<TARGET_FILE:dm2q-emu>)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    option(DM2Q_ENABLE_VULKAN "Render with Vulkan; OFF builds GpuStubLinux.cpp" ON)
    # The CPU baseline: SSE4.2, AES-NI and PCLMULQDQ, which every x86-64 server and desktop CPU of the last decade has. The translator looks
    # for newer instructions at run time. Plain char is unsigned, as the guest's ABI has it.
    add_compile_options(-march=x86-64-v2 -maes -mpclmul -funsigned-char)

    # These emit AArch64 host code. On x86-64 X86Jit.cpp takes their place, and Arm32.cpp interprets 32-bit guest code.
    list(REMOVE_ITEM EMULATOR_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/A64Emitter.cpp)

    set(DM2Q_LINUX_SOURCES
        X86Backend.cpp
        X86Jit.cpp
        JitMemoryLinux.cpp
        HeadlessDisplayLinux.cpp
        HostVideoLinux.cpp)
    if(DM2Q_ENABLE_VULKAN)
        list(APPEND DM2Q_LINUX_SOURCES GpuVulkan.cpp GpuCpuCopy.cpp)
    else()
        list(APPEND DM2Q_LINUX_SOURCES GpuStubLinux.cpp)
    endif()
    foreach(source IN LISTS DM2Q_LINUX_SOURCES)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/Platform/${source}")
            list(APPEND EMULATOR_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/Platform/${source}")
        else()
            message(WARNING "src/Platform/${source} is not in this tree; dm2q-emu will not link without it")
        endif()
    endforeach()

    find_path(LZ4_INCLUDE_DIR lz4.h REQUIRED)
    find_library(LZ4_LIBRARY lz4 REQUIRED)

    add_library(dm2q-core STATIC ${EMULATOR_SOURCES})
    target_include_directories(dm2q-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/Include ${LZ4_INCLUDE_DIR})
    target_link_libraries(dm2q-core PUBLIC ${LZ4_LIBRARY} Threads::Threads rt ${CMAKE_DL_LIBS})

    if(DM2Q_ENABLE_VULKAN)
        find_package(Vulkan REQUIRED)
        # Debian and Ubuntu name the shared library plain "shaderc".
        find_library(SHADERC_LIBRARY NAMES shaderc_shared shaderc REQUIRED)
        target_link_libraries(dm2q-core PUBLIC Vulkan::Vulkan ${SHADERC_LIBRARY})
        target_compile_definitions(dm2q-core PUBLIC DM2Q_ENABLE_VULKAN=1 DM2Q_HAS_SHADERC=1)
    endif()

    # Optional: FFmpeg for guest video decode/encode, libpng for screenshots.
    find_package(PkgConfig)
    if(PkgConfig_FOUND)
        pkg_check_modules(FFMPEG IMPORTED_TARGET libavcodec libavutil libswscale)
        if(FFMPEG_FOUND)
            target_link_libraries(dm2q-core PUBLIC PkgConfig::FFMPEG)
            target_compile_definitions(dm2q-core PUBLIC DM2Q_HAVE_FFMPEG=1)
        endif()
    endif()
    find_package(PNG)
    if(PNG_FOUND)
        target_link_libraries(dm2q-core PUBLIC PNG::PNG)
        target_compile_definitions(dm2q-core PUBLIC DM2Q_HAVE_PNG=1)
    endif()

    add_executable(dm2q-emu src/Main.cpp)
    target_link_libraries(dm2q-emu PRIVATE -Wl,--whole-archive dm2q-core -Wl,--no-whole-archive)
else()
    message(FATAL_ERROR
        "dm2q-emu does not support ${CMAKE_SYSTEM_NAME} on ${CMAKE_SYSTEM_PROCESSOR}. It builds on:\n"
        "  - macOS on Apple silicon (Hypervisor.framework and Metal)\n"
        "  - Linux on x86-64 (binary translation and Vulkan)\n"
        "There is no Linux ARM64 backend. On another host, run the x86-64 container image from the Dockerfile; under emulation it is very slow.")
endif()

# Host tests that need neither a guest nor a GPU: ctest runs them.
enable_testing()

# Tests that check with assert keep it in every build type.
function(dm2q_keep_asserts target)
    target_compile_options(${target} PRIVATE -UNDEBUG)
endfunction()

# For tests that include one source file and stand in for only part of what it calls: the unused functions have to go.
function(dm2q_drop_unused target)
    target_compile_options(${target} PRIVATE -ffunction-sections -fno-lto)
    target_link_options(${target} PRIVATE $<IF:$<PLATFORM_ID:Darwin>,-Wl$<COMMA>-dead_strip,-Wl$<COMMA>--gc-sections>)
endfunction()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/X86JitDiffTest.cpp AND NOT APPLE)
    add_executable(X86JitDiffTest tests/X86JitDiffTest.cpp)
    target_link_libraries(X86JitDiffTest PRIVATE dm2q-core)
    add_test(NAME X86JitDiff COMMAND X86JitDiffTest)
endif()

# The interpreter, which X86JitDiffTest takes for the truth, against a real ARM64 CPU. x86-64 hosts can only replay a recording.
add_executable(NativeOracleTest tests/NativeOracleTest.cpp)
target_link_libraries(NativeOracleTest PRIVATE dm2q-core)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    add_test(NAME NativeOracle COMMAND NativeOracleTest)
    set_tests_properties(NativeOracle PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Known answers for the AES code of this host, and for the portable code.
add_executable(CryptoTest tests/CryptoTest.cpp src/Crypto.cpp)
target_include_directories(CryptoTest PRIVATE src/Include)
add_test(NAME Crypto COMMAND CryptoTest)
if(NOT APPLE)
    add_executable(CryptoPortableTest tests/CryptoTest.cpp src/Crypto.cpp)
    target_include_directories(CryptoPortableTest PRIVATE src/Include)
    target_compile_options(CryptoPortableTest PRIVATE -mno-aes -mno-pclmul)
    add_test(NAME CryptoPortable COMMAND CryptoPortableTest)
endif()

# 32-bit loads that fault half way and run again, in the interpreter and in the JIT.
add_executable(Arm32RestartTest tests/Arm32RestartTest.cpp)
target_link_libraries(Arm32RestartTest PRIVATE dm2q-core)
add_test(NAME Arm32Restart COMMAND Arm32RestartTest)

# The SIMD paths of PageHash.hpp, ShmFb.hpp and Scanout.cpp against plain code.
add_executable(VectorPathsTest tests/VectorPathsTest.cpp)
target_link_libraries(VectorPathsTest PRIVATE dm2q-core)
add_test(NAME VectorPaths COMMAND VectorPathsTest)

add_executable(ShaderTargetTest tests/ShaderTargetTest.cpp src/GpuVulkanGlsl.cpp src/Crypto.cpp)
target_include_directories(ShaderTargetTest PRIVATE src/Include)
add_test(NAME ShaderTarget COMMAND ShaderTargetTest)

# Includes GpuCpuCopy.cpp.
add_executable(GpuCpuCopyTest tests/GpuCpuCopyTest.cpp src/Surface.cpp src/Types.cpp)
target_include_directories(GpuCpuCopyTest PRIVATE src/Include)
add_test(NAME GpuCpuCopy COMMAND GpuCpuCopyTest)

if(NOT APPLE AND DM2Q_ENABLE_VULKAN)
    # Runs the copy and fill kernels on this host's Vulkan device and compares them with GpuCpuCopy.cpp.
    add_executable(CopyKernelTest tests/CopyKernelTest.cpp)
    target_include_directories(CopyKernelTest PRIVATE src/Platform)
    target_link_libraries(CopyKernelTest PRIVATE dm2q-core)
    add_test(NAME CopyKernel COMMAND CopyKernelTest)
    set_tests_properties(CopyKernel PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

    # Includes GpuVulkan.cpp to count its live Vulkan objects over many frames.
    add_executable(GpuResourceGrowthTest tests/GpuResourceGrowthTest.cpp)
    target_link_libraries(GpuResourceGrowthTest PRIVATE dm2q-core)
    foreach(copies 0 1)
        add_test(NAME GpuResourceGrowth-cpu-copy-${copies} COMMAND GpuResourceGrowthTest ${copies})
        set_tests_properties(GpuResourceGrowth-cpu-copy-${copies} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()

    # The renderer on the real driver.
    add_executable(LavapipeHostStepTest tests/LavapipeHostStepTest.cpp)
    target_link_libraries(LavapipeHostStepTest PRIVATE dm2q-core)
    add_test(NAME LavapipeHostStep COMMAND LavapipeHostStepTest)
    set_tests_properties(LavapipeHostStep PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()

# Includes GpuExec.cpp.
add_executable(Pm4Hardening tests/Pm4Hardening.cpp)
target_include_directories(Pm4Hardening PRIVATE src src/Include)
dm2q_keep_asserts(Pm4Hardening)
dm2q_drop_unused(Pm4Hardening)
add_test(NAME Pm4Hardening COMMAND Pm4Hardening)

add_executable(UartBudgetTest tests/UartBudgetTest.cpp src/Uart.cpp src/StateBlob.cpp src/Irq.cpp src/Log.cpp src/Types.cpp)
target_include_directories(UartBudgetTest PRIVATE src/Include)
target_link_libraries(UartBudgetTest PRIVATE Threads::Threads)
add_test(NAME UartBudget COMMAND UartBudgetTest)

# Measures how long a caller waits, so it runs alone.
add_executable(LogStallTest tests/LogStallTest.cpp src/Log.cpp)
target_include_directories(LogStallTest PRIVATE src/Include)
target_link_libraries(LogStallTest PRIVATE Threads::Threads)
add_test(NAME LogStall COMMAND LogStallTest)
set_tests_properties(LogStall PROPERTIES TIMEOUT 60 RUN_SERIAL TRUE)

add_executable(MdssRestoreTest tests/MdssRestoreTest.cpp src/Mdss.cpp src/Irq.cpp src/Types.cpp)
target_include_directories(MdssRestoreTest PRIVATE src/Include)
target_link_libraries(MdssRestoreTest PRIVATE Threads::Threads)
foreach(case queued-frame nothing-queued refusals)
    add_test(NAME MdssRestore-${case} COMMAND MdssRestoreTest ${case})
endforeach()

add_executable(GpuWriteAfterUnmapTest tests/GpuWriteAfterUnmapTest.cpp)
target_link_libraries(GpuWriteAfterUnmapTest PRIVATE dm2q-core)
add_test(NAME GpuWriteAfterUnmap COMMAND GpuWriteAfterUnmapTest)
set_tests_properties(GpuWriteAfterUnmap PROPERTIES TIMEOUT 60)

add_executable(VideoSnapshotTest tests/VideoSnapshotTest.cpp)
target_link_libraries(VideoSnapshotTest PRIVATE dm2q-core)
add_test(NAME VideoSnapshot COMMAND VideoSnapshotTest)
set_tests_properties(VideoSnapshot PROPERTIES TIMEOUT 60)

# Snapshots of a machine with stand-ins for its devices (tests/SnapshotHarness.hpp). RamAmplificationTest includes Snapshot.cpp.
add_executable(SnapshotTest tests/SnapshotTest.cpp src/Snapshot.cpp src/Memory.cpp)
add_executable(SnapshotBoundsTest tests/SnapshotBounds.cpp src/Snapshot.cpp src/Memory.cpp)
add_executable(RamAmplificationTest tests/RamAmplificationTest.cpp src/Memory.cpp)
set(SNAPSHOT_TESTS Snapshot SnapshotBounds RamAmplification)
if(NOT APPLE)
    add_executable(RewindTest tests/RewindTest.cpp src/Snapshot.cpp src/Memory.cpp)
    list(APPEND SNAPSHOT_TESTS Rewind)
endif()
foreach(name IN LISTS SNAPSHOT_TESTS)
    target_include_directories(${name}Test PRIVATE src src/Include ${LZ4_INCLUDE_DIR})
    target_link_libraries(${name}Test PRIVATE Threads::Threads $<IF:$<PLATFORM_ID:Darwin>,compression,${LZ4_LIBRARY}>)
    add_test(NAME ${name} COMMAND ${name}Test)
    set_tests_properties(${name} PROPERTIES TIMEOUT 120)
endforeach()

add_executable(DiskLayersTest tests/DiskLayersTest.cpp src/DiskLayers.cpp)
target_include_directories(DiskLayersTest PRIVATE src/Include)
add_test(NAME DiskLayers COMMAND DiskLayersTest)

add_executable(RealTimeClockTest tests/RealTimeClockTest.cpp src/Spmi.cpp src/PmicCatalog.cpp src/PmicPbs.cpp src/Clock.cpp)
target_include_directories(RealTimeClockTest PRIVATE src/Include)
target_link_libraries(RealTimeClockTest PRIVATE Threads::Threads)
add_test(NAME RealTimeClock COMMAND RealTimeClockTest)

# These include the source file that they test.
foreach(name TcpHardening ReoHardening)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE dm2q-core)
    dm2q_keep_asserts(${name})
    add_test(NAME ${name} COMMAND ${name})
endforeach()

add_executable(ShaderCacheTest tests/ShaderCache.cpp src/GpuVulkanGlsl.cpp src/Crypto.cpp)
target_include_directories(ShaderCacheTest PRIVATE src/Include)
dm2q_keep_asserts(ShaderCacheTest)
add_test(NAME ShaderCache COMMAND ShaderCacheTest)

# These supply their own Vulkan calls and clock. Only the headers are needed.
find_path(DM2Q_TEST_VULKAN_INCLUDE_DIR vulkan/vulkan.h HINTS ${Vulkan_INCLUDE_DIRS})
if(DM2Q_TEST_VULKAN_INCLUDE_DIR)
    foreach(name VulkanCompletion VulkanHostStep)
        add_executable(${name}Test tests/${name}Test.cpp src/Platform/GpuCpuCopy.cpp)
        target_include_directories(${name}Test PRIVATE src/Include ${DM2Q_TEST_VULKAN_INCLUDE_DIR})
        dm2q_keep_asserts(${name}Test)
        dm2q_drop_unused(${name}Test)
        # GNU ld keeps more of GpuVulkan.cpp than the test runs. What that calls stays unresolved, because no Vulkan loader is linked. The
        # x86-64 loader refuses such a file if it is position-independent ("unexpected PLT reloc type").
        target_link_options(${name}Test PRIVATE $<$<NOT:$<PLATFORM_ID:Darwin>>:-no-pie$<SEMICOLON>-Wl$<COMMA>--unresolved-symbols=ignore-all>)
        target_link_libraries(${name}Test PRIVATE Threads::Threads)
        add_test(NAME ${name} COMMAND ${name}Test)
        set_tests_properties(${name} PROPERTIES TIMEOUT 10)
    endforeach()
endif()

add_executable(HostChoicesTest tests/HostChoicesTest.cpp)
target_include_directories(HostChoicesTest PRIVATE src/Include)
dm2q_keep_asserts(HostChoicesTest)
add_test(NAME HostChoices COMMAND HostChoicesTest)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME Viewer COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_viewer.py)
endif()

if(NOT APPLE)
    add_executable(dm2q-display-source-test tools/linux/DisplaySourceTest.cpp)
    target_link_libraries(dm2q-display-source-test PRIVATE dm2q-core)
endif()
