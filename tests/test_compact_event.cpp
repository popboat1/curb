#include <catch2/catch_test_macros.hpp>
#include "curb/core/compact_event.hpp"

// verify 64-byte pod layout, cache-line alignment, and field roundtrip
TEST_CASE("CompactMarketEvent: 64-byte POD cache-line alignment and field integrity", "[core]") {
    STATIC_REQUIRE(sizeof(curb::CompactMarketEvent) == 64);
    STATIC_REQUIRE(alignof(curb::CompactMarketEvent) == 64);
    STATIC_REQUIRE(std::is_trivially_copyable_v<curb::CompactMarketEvent>);
    STATIC_REQUIRE(std::is_standard_layout_v<curb::CompactMarketEvent>);

    curb::CompactMarketEvent ev{};
    ev.timestamp_ns = 1729382400000000000LL;
    ev.order_id = 987654321ULL;
    ev.price_ticks = 105;
    ev.quantity = 500;
    ev.symbol_id = 42;
    ev.action = static_cast<uint8_t>(curb::CompactAction::Add);
    ev.side = static_cast<uint8_t>(curb::CompactSide::Buy);
    ev.board = static_cast<uint8_t>(curb::CompactBoard::Regular);
    ev.flags = 0x01;

    REQUIRE(ev.timestamp_ns == 1729382400000000000LL);
    REQUIRE(ev.order_id == 987654321ULL);
    REQUIRE(ev.price_ticks == 105);
    REQUIRE(ev.quantity == 500);
    REQUIRE(ev.symbol_id == 42);
    REQUIRE(ev.action == static_cast<uint8_t>(curb::CompactAction::Add));
    REQUIRE(ev.side == static_cast<uint8_t>(curb::CompactSide::Buy));
    REQUIRE(ev.board == static_cast<uint8_t>(curb::CompactBoard::Regular));
    REQUIRE(ev.flags == 0x01);
}
