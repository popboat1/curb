#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"

using namespace curb;

TEST_CASE("IDX Fraksi: Tick size boundaries", "[fraksi]") {
    // tier 1: < 200 -> tick 1
    REQUIRE(IdxFraksi::get_tick_size(50.0) == 1.0);
    REQUIRE(IdxFraksi::get_tick_size(199.0) == 1.0);

    // tier 2: 200 .. < 500 -> tick 2
    REQUIRE(IdxFraksi::get_tick_size(200.0) == 2.0);
    REQUIRE(IdxFraksi::get_tick_size(498.0) == 2.0);

    // tier 3: 500 .. < 2000 -> tick 5
    REQUIRE(IdxFraksi::get_tick_size(500.0) == 5.0);
    REQUIRE(IdxFraksi::get_tick_size(1995.0) == 5.0);

    // tier 4: 2000 .. < 5000 -> tick 10
    REQUIRE(IdxFraksi::get_tick_size(2000.0) == 10.0);
    REQUIRE(IdxFraksi::get_tick_size(4990.0) == 10.0);

    // tier 5: >= 5000 -> tick 25
    REQUIRE(IdxFraksi::get_tick_size(5000.0) == 25.0);
    REQUIRE(IdxFraksi::get_tick_size(8500.0) == 25.0);
}

TEST_CASE("IDX Fraksi: Price snapping", "[fraksi]") {
    // 201 should snap to 202 (nearest), 200 (floor), 202 (ceil)
    REQUIRE(IdxFraksi::snap_to_tick(201.0, RoundMode::Nearest) == 202.0);
    REQUIRE(IdxFraksi::snap_to_tick(201.0, RoundMode::Floor) == 200.0);
    REQUIRE(IdxFraksi::snap_to_tick(201.0, RoundMode::Ceil) == 202.0);

    // 503 should snap to 505 (nearest)
    REQUIRE(IdxFraksi::snap_to_tick(503.0) == 505.0);
}

TEST_CASE("IDX Fraksi: Tick distance", "[fraksi]") {
    // 50 -> 55 is 5 ticks
    REQUIRE(IdxFraksi::ticks_between(50.0, 55.0) == 5);
    // 200 -> 210 is 5 ticks (step of 2)
    REQUIRE(IdxFraksi::ticks_between(200.0, 210.0) == 5);
    // downward distance
    REQUIRE(IdxFraksi::ticks_between(210.0, 200.0) == -5);
}