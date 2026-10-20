#include <catch2/catch_test_macros.hpp>
#include "curb/core/flat_orderbook.hpp"

// verify direct tick array indexing, 16-byte level packing, and o(1) best bid/ask tracking
TEST_CASE("FlatOrderBook: O(1) tick array operations and L1 cache packing", "[core]") {
    STATIC_REQUIRE(sizeof(curb::FlatLevel) == 16);
    STATIC_REQUIRE(alignof(curb::FlatLevel) == 16);
    
    curb::FlatOrderBook book;
    book.init_bounds(50, 150); // bounds 50 to 150 ticks

    // initial state has no valid quotes
    REQUIRE(book.best_bid_tick() == -1);
    REQUIRE(book.best_ask_tick() == -1);
    REQUIRE(book.best_bid_volume() == 0);
    REQUIRE(book.best_ask_volume() == 0);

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
    REQUIRE(book.best_bid_tick() == -1);

    // clear ask 102: ask advances upward to 105
    book.clear_level(curb::CompactSide::Sell, 102);
    REQUIRE(book.best_ask_tick() == 105);
    REQUIRE(book.best_ask_volume() == 3000);

    // clear ask 105: ask retracts to empty
    book.clear_level(curb::CompactSide::Sell, 105);
    REQUIRE(book.best_ask_tick() == -1);
}
