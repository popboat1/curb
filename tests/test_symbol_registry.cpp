#include <catch2/catch_test_macros.hpp>
#include "curb/core/symbol_registry.hpp"

// verify dense 0-based uint16_t symbol interning, bi-directional lookup, and exception safety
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
