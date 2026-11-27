#include <catch2/catch_test_macros.hpp>
#include <string>
#include <thread>
#include <vector>
#include "curb/core/symbol_registry.hpp"

// verify dense 0-based uint16_t symbol interning, view stability, and thread safety
TEST_CASE("SymbolRegistry: O(1) interning and lookup", "[core]") {
    curb::SymbolRegistry reg;
    uint16_t id1 = reg.intern("KOTA");
    uint16_t id2 = reg.intern("GIAA");
    uint16_t id3 = reg.intern("KOTA"); // duplicate

    REQUIRE(id1 == 0);
    REQUIRE(id2 == 1);
    REQUIRE(id3 == 0); // stable id
    REQUIRE(reg.lookup(id1) == "KOTA");
    REQUIRE(reg.lookup(id2) == "GIAA");
    REQUIRE(reg.find_id("KOTA") == std::optional<uint16_t>{0});
    REQUIRE_FALSE(reg.find_id("MISSING").has_value());
    REQUIRE(reg.size() == 2);

    // out-of-range lookup throws std::out_of_range
    REQUIRE_THROWS_AS(reg.lookup(99), std::out_of_range);

    // clear resets state
    reg.clear();
    REQUIRE(reg.size() == 0);
    uint16_t id_new = reg.intern("BBCA");
    REQUIRE(id_new == 0);
    REQUIRE(reg.lookup(0) == "BBCA");
}

TEST_CASE("SymbolRegistry: string_view stability across thousands of interns and concurrent threads", "[core]") {
    curb::SymbolRegistry reg;
    uint16_t first_id = reg.intern("SYM_FIRST_LONG_TICKER_NAME");
    std::string_view stable_view = reg.lookup(first_id);

    for (int i = 0; i < 2000; ++i) {
        reg.intern("TICKER_PADDING_" + std::to_string(i));
    }
    REQUIRE(stable_view == "SYM_FIRST_LONG_TICKER_NAME");

    std::vector<std::jthread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            for (int k = 0; k < 200; ++k) {
                std::string sym = "PAR_" + std::to_string((t * 50 + k) % 120);
                uint16_t id = reg.intern(sym);
                auto found = reg.find_id(sym);
                REQUIRE(found.has_value());
                REQUIRE(*found == id);
                REQUIRE(reg.symbol_of(id) == sym);
            }
        });
    }
}
