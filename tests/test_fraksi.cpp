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

TEST_CASE("InstrumentSpec & ITickRule: Universal multi-asset support", "[fraksi][instrument]") {
    // 1. IDX equity preset (100-share lot, tiered fraksi)
    auto bbca = InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0, 1);
    IdxFraksi idx_tick;
    REQUIRE(bbca.is_valid_lot(100));
    REQUIRE(bbca.is_valid_lot(500));
    REQUIRE_FALSE(bbca.is_valid_lot(50)); // odd lot rejected
    REQUIRE(idx_tick.is_valid(9025.0));
    REQUIRE_FALSE(idx_tick.is_valid(9010.0));
    REQUIRE(bbca.notional(9000.0, 100) == Catch::Approx(900000.0));

    // 2. CME BTC futures (multiplier = 5 BTC, fixed $5.00 tick)
    InstrumentSpec cme_btc{2, "BTC.c.0", /* multiplier = */ 5.0, /* lot_size = */ 1, /* qty_precision = */ 0};
    FixedTickRule cme_tick(5.0);
    REQUIRE(cme_tick.is_valid(65005.0));
    REQUIRE_FALSE(cme_tick.is_valid(65002.5));
    REQUIRE(cme_tick.snap(65002.6) == Catch::Approx(65005.0));
    // 2 contracts at $60,000 * 5 BTC/contract = $600,000 notional
    REQUIRE(cme_btc.notional(60000.0, 2) == Catch::Approx(600000.0));

    // 3. Spot crypto with fractional quantity (qty_precision = 8, fixed $0.01 tick)
    InstrumentSpec spot_btc{3, "BTC-USD", 1.0, /* lot_size = */ 100000, /* qty_precision = */ 8};
    FixedTickRule cent_tick(0.01);
    Quantity scaled_qty = spot_btc.to_qty(0.025); // 2,500,000 satoshis
    REQUIRE(scaled_qty == 2500000);
    REQUIRE(spot_btc.is_valid_lot(scaled_qty));
    REQUIRE(spot_btc.from_qty(scaled_qty) == Catch::Approx(0.025));
    REQUIRE(spot_btc.notional(60000.0, scaled_qty) == Catch::Approx(1500.0));
    REQUIRE(cent_tick.is_valid(0.1 + 0.2)); // 0.30 valid even with float noise
}

TEST_CASE("SymbolRegistry: O(1) intern and lookup", "[symbol_registry]") {
    SymbolRegistry reg;
    REQUIRE(reg.size() == 0);

    uint16_t bbca_id = reg.intern("BBCA");
    uint16_t btc_id  = reg.intern("BTC.c.0");
    REQUIRE(bbca_id == 0);
    REQUIRE(btc_id == 1);
    REQUIRE(reg.intern("BBCA") == 0); // idempotent
    REQUIRE(reg.find_id("BBCA") == std::optional<uint16_t>{0});
    REQUIRE(reg.find_id("BTC.c.0") == std::optional<uint16_t>{1});
    REQUIRE_FALSE(reg.find_id("UNKNOWN").has_value());
    REQUIRE(reg.symbol_of(0) == "BBCA");
    REQUIRE(reg.symbol_of(99) == "");
    REQUIRE(reg.size() == 2);
}