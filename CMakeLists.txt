cmake_minimum_required(VERSION 3.24)
project(curb VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CURB_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(CURB_BUILD_TESTS "Build C++ unit tests and benchmarks" ON)
option(CURB_BUILD_PYTHON "Build Python nanobind extension module" ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wno-unused-parameter)
    if(CURB_SANITIZE)
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

add_library(curb INTERFACE)
target_include_directories(curb INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

include(FetchContent)

if(CURB_BUILD_TESTS)
    include(CTest)
    enable_testing()

    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.5.2
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(curb_test
        tests/test_main.cpp
        tests/test_fraksi.cpp
        tests/test_orderbook.cpp
        tests/test_fees.cpp
        tests/test_fifo_queue.cpp
        tests/test_feeds.cpp
        tests/test_async_inference.cpp
        tests/test_strategy.cpp
        tests/test_metrics.cpp
        tests/test_monte_carlo.cpp
        tests/test_engine.cpp
    )
    target_link_libraries(curb_test PRIVATE curb Catch2::Catch2WithMain)

    include(Catch)
    catch_discover_tests(curb_test)

    add_executable(test_compact_event tests/test_compact_event.cpp)
    target_link_libraries(test_compact_event PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_compact_event)

    add_executable(test_flat_orderbook tests/test_flat_orderbook.cpp)
    target_link_libraries(test_flat_orderbook PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_flat_orderbook)

    add_executable(test_symbol_registry tests/test_symbol_registry.cpp)
    target_link_libraries(test_symbol_registry PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_symbol_registry)

    add_executable(test_fast_fifo_queue_matcher tests/test_fast_fifo_queue_matcher.cpp)
    target_link_libraries(test_fast_fifo_queue_matcher PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_fast_fifo_queue_matcher)

    add_executable(test_stochastic_gateway tests/test_stochastic_gateway.cpp)
    target_link_libraries(test_stochastic_gateway PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_stochastic_gateway)

    add_executable(test_binary_mmap_feed tests/test_binary_mmap_feed.cpp)
    target_link_libraries(test_binary_mmap_feed PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_binary_mmap_feed)

    add_executable(test_parameterized_strategy tests/test_parameterized_strategy.cpp)
    target_link_libraries(test_parameterized_strategy PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_parameterized_strategy)

    add_executable(test_tensor_engine tests/test_tensor_engine.cpp)
    target_link_libraries(test_tensor_engine PRIVATE curb Catch2::Catch2WithMain)
    catch_discover_tests(test_tensor_engine)

    add_executable(benchmark_curb_tensor tests/benchmark_curb_tensor.cpp)
    target_link_libraries(benchmark_curb_tensor PRIVATE curb)
endif()

if(CURB_BUILD_PYTHON)
    find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
    FetchContent_Declare(
        nanobind
        GIT_REPOSITORY https://github.com/wjakob/nanobind.git
        GIT_TAG        v2.4.0
    )
    FetchContent_MakeAvailable(nanobind)

    nanobind_add_module(curb_py python/bindings.cpp)
    target_link_libraries(curb_py PRIVATE curb)
    install(TARGETS curb_py LIBRARY DESTINATION curb)
endif()
