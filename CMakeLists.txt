cmake_minimum_required(VERSION 3.24)
project(QuantEngine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic -Wno-unused-parameter)
endif()

include_directories(include)

include(CTest)
enable_testing()

include(FetchContent)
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
)

target_link_libraries(curb_test PRIVATE Catch2::Catch2WithMain)

include(Catch)
catch_discover_tests(curb_test)