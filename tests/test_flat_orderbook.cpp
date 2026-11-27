#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "curb/core/flat_orderbook.hpp"

// verify direct tick array indexing, 16-byte level packing, and o(1) best bid/ask tracking
TEST_CASE("FlatOrderBook: O(1) tick array operations and L1 cache packing", "[core]") {
    STATIC_REQUIRE(sizeof(curb::FlatLevel) == 16);
    STATIC_REQUIRE(alignof(curb::FlatLevel) == 16);
    
    curb::FlatOrderBook book;
    book.init_bounds(50, 150); // bounds 50 to 150 ticks

    // initial state has no valid quotes
    REQUIRE_FALSE(book.has_bid());
    REQUIRE_FALSE(book.has_ask());
    REQUIRE(book.best_bid_tick() == curb::FlatOrderBook::NO_TICK);
    REQUIRE(book.best_ask_tick() == curb::FlatOrderBook::NO_TICK);
    REQUIRE(book.best_bid_volume() == 0);
    REQUIRE(book.best_ask_volume() == 0);
    REQUIRE_FALSE(book.spread_ticks().has_value());
    REQUIRE_FALSE(book.mid_tick().has_value());

    // set bid at tick 100 with 1,000 lots across 5 orders
    book.set_level(curb::CompactSide::Buy, 100, 1000, 5);
    REQUIRE(book.best_bid_tick() == 100);
    REQUIRE(book.best_bid_volume() == 1000);
    REQUIRE(book.volume_at_tick(curb::CompactSide::Buy, 100) == 1000);

    // set lower bid at tick 99 with 500 lots
    book.set_level(curb::CompactSide::Buy, 99, 500, 2);
    REQUIRE(book.best_bid_tick() == 100); // 100 is still higher

    // set ask at tick 102 with 2,000 lots
    book.set_level(curb::CompactSide::Sell, 102, 2000, 8);
    REQUIRE(book.best_ask_tick() == 102);
    REQUIRE(book.best_ask_volume() == 2000);

    // set higher ask at tick 105 with 3,000 lots
    book.set_level(curb::CompactSide::Sell, 105, 3000, 10);
    REQUIRE(book.best_ask_tick() == 102); // 102 is still lower

    // apply delta: reduce 400 lots from bid 100
    book.apply_delta(curb::CompactSide::Buy, 100, -400, -2);
    REQUIRE(book.volume_at_tick(curb::CompactSide::Buy, 100) == 600);
    REQUIRE(book.best_bid_volume() == 600);

    // clear level: bid retracts to tick 99
    book.clear_level(curb::CompactSide::Buy, 100);
    REQUIRE(book.volume_at_tick(curb::CompactSide::Buy, 100) == 0);
    REQUIRE(book.best_bid_tick() == 99);
    REQUIRE(book.best_bid_volume() == 500);

    // clear level 99: bid retracts to empty
    book.clear_level(curb::CompactSide::Buy, 99);
    REQUIRE(book.volume_at_tick(curb::CompactSide::Buy, 99) == 0);
    REQUIRE_FALSE(book.has_bid());
    REQUIRE(book.best_bid_tick() == curb::FlatOrderBook::NO_TICK);

    // clear ask 102: ask advances upward to 105
    book.clear_level(curb::CompactSide::Sell, 102);
    REQUIRE(book.best_ask_tick() == 105);
    REQUIRE(book.best_ask_volume() == 3000);

    // clear ask 105: ask retracts to empty
    book.clear_level(curb::CompactSide::Sell, 105);
    REQUIRE_FALSE(book.has_ask());
    REQUIRE(book.best_ask_tick() == curb::FlatOrderBook::NO_TICK);
}

TEST_CASE("FlatOrderBook: uninitialized safety, signed -1 tick, bitset hops, and bounds", "[core]") {
    // uninitialized book never segfaults
    curb::FlatOrderBook uninit;
    REQUIRE_FALSE(uninit.is_initialized());
    uninit.set_level(curb::CompactSide::Buy, 100, 500, 1);
    uninit.apply_delta(curb::CompactSide::Sell, 100, 10, 1);
    uninit.clear_level(curb::CompactSide::Buy, 100);
    REQUIRE(uninit.volume_at_tick(curb::CompactSide::Buy, 100) == 0);
    REQUIRE_FALSE(uninit.has_bid());

    // signed ticks including -1 never collide with NO_TICK
    curb::FlatOrderBook signed_book;
    signed_book.init_bounds(-10, 10);
    signed_book.set_level(curb::CompactSide::Buy, -1, 400, 2);
    signed_book.set_level(curb::CompactSide::Sell, 1, 300, 1);
    REQUIRE(signed_book.has_bid());
    REQUIRE(signed_book.best_bid_tick() == -1);
    REQUIRE(signed_book.spread_ticks() == std::optional<int64_t>{2});
    REQUIRE_FALSE(signed_book.is_crossed());

    // crossed book reports is_crossed() and negative spread distinct from empty
    signed_book.set_level(curb::CompactSide::Buy, 2, 100, 1);
    REQUIRE(signed_book.is_crossed());
    REQUIRE(signed_book.spread_ticks() == std::optional<int64_t>{-1});

    // uint32_t clamping in apply_delta
    signed_book.set_level(curb::CompactSide::Buy, 0, UINT32_MAX - 5, 1);
    signed_book.apply_delta(curb::CompactSide::Buy, 0, 100, 1);
    REQUIRE(signed_book.volume_at_tick(curb::CompactSide::Buy, 0) == UINT32_MAX);

    // multi-word bitset traversal across >5000 ticks
    curb::FlatOrderBook wide;
    wide.init_bounds(0, 6000);
    wide.set_level(curb::CompactSide::Buy, 3, 100, 1);
    wide.set_level(curb::CompactSide::Buy, 5500, 200, 1);
    wide.clear_level(curb::CompactSide::Buy, 5500);
    REQUIRE(wide.best_bid_tick() == 3);

    wide.set_level(curb::CompactSide::Sell, 5, 100, 1);
    wide.set_level(curb::CompactSide::Sell, 5800, 200, 1);
    wide.clear_level(curb::CompactSide::Sell, 5);
    REQUIRE(wide.best_ask_tick() == 5800);

    // extreme INT32_MIN..INT32_MAX range throws std::invalid_argument instead of UB/OOM
    REQUIRE_THROWS_AS(
        wide.init_bounds(std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()),
        std::invalid_argument);
}
