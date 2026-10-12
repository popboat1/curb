#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <string_view>

// simple c++20 concept check to verify compiler version
template <typename T>
concept Numeric = std::integral<T> || std::floating_point<T>;

template <Numeric T>
T add(T a, T b) {
    return a + b;
}

TEST_CASE("Sanity: Compiler C++20 and Catch2 validation", "[sanity]") {
    REQUIRE(add(10, 20) == 30);
    REQUIRE(add(1.5, 2.5) == 4.0);
    
    std::string_view engine_name = "quant-core";
    REQUIRE(engine_name.starts_with("quant"));
}