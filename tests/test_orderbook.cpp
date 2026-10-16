#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/core/orderbook.hpp"

using namespace curb;

TEST_CASE("OrderBook: Level 2 depth and quotes", "[order_book]") {
    OrderBook book("BBCA");

    REQUIRE(book.is_empty());
    REQUIRE(book.best_bid() == 0.0);
    REQUIRE(book.best_ask() == 0.0);

    // populate bids
    book.update_level(Side::Buy, 9900.0, 1000);
    book.update_level(Side::Buy, 9925.0, 500); // higher bid (top of book)
    book.update_level(Side::Buy, 9875.0, 2000);

    // populate asks
    book.update_level(Side::Sell, 9950.0, 800); // lower ask (top of book)
    book.update_level(Side::Sell, 9975.0, 1200);

    // verify top of book
    REQUIRE(book.best_bid() == 9925.0);
    REQUIRE(book.best_bid_qty() == 500);
    REQUIRE(book.best_ask() == 9950.0);
    REQUIRE(book.best_ask_qty() == 800);

    // verify spread & mid
    REQUIRE(book.spread() == 25.0);
    REQUIRE(book.mid_price() == 9937.5);

    // verify cushion ratio (bids: 500+1000+2000=3500; asks: 800+1200=2000)
    REQUIRE(book.bid_depth(3) == 3500);
    REQUIRE(book.ask_depth(2) == 2000);
    REQUIRE(book.cushion_ratio(5) == Catch::Approx(1.75));

    // delete level
    book.update_level(Side::Buy, 9925.0, 0);
    REQUIRE(book.best_bid() == 9900.0);
}

TEST_CASE("OrderBook: Level 3 MBO individual orders", "[order_book]") {
    OrderBook book("TOBA");

    // add orders
    book.add_order(101, Side::Buy, 250.0, 500);
    book.add_order(102, Side::Buy, 250.0, 700);
    REQUIRE(book.volume_at_price(Side::Buy, 250.0) == 1200);

    // partial cancel
    book.cancel_order(101, 200); // 500 - 200 = 300 left
    REQUIRE(book.volume_at_price(Side::Buy, 250.0) == 1000);

    // full execute
    book.execute_order(102, 700);
    REQUIRE(book.volume_at_price(Side::Buy, 250.0) == 300);

    // modify order price
    book.modify_order(101, 252.0, 300);
    REQUIRE(book.best_bid() == 252.0);
    REQUIRE(book.volume_at_price(Side::Buy, 250.0) == 0);
}

TEST_CASE("OrderBook: double noise maps to the same level", "[order_book]") {
    OrderBook l2("BTC");
    l2.update_level(Side::Buy, 0.1 + 0.2, 1000);          // stored as 0.30000000000000004
    REQUIRE(l2.volume_at_price(Side::Buy, 0.3) == 1000);

    OrderBook l3("BBCA");
    l3.add_order(1, Side::Buy, 9000.0, 500);
    l3.add_order(2, Side::Buy, 9000.0 + 1e-12, 300);      // arithmetic noise, same level
    REQUIRE(l3.volume_at_price(Side::Buy, 9000.0) == 800);
    REQUIRE(l3.best_bid() == 9000.0);
}

TEST_CASE("OrderBook: L2/L3 mode separation and zero-qty modify defense", "[order_book]") {
    OrderBook book("BBCA");
    REQUIRE(book.mode() == BookMode::Unset);

    // start in l2 mode
    book.update_level(Side::Buy, 9000.0, 500);
    REQUIRE(book.mode() == BookMode::L2);

    // mixing l3 calls on an l2 book must throw
    REQUIRE_THROWS_AS(book.add_order(1, Side::Buy, 9000.0, 100), std::logic_error);
    REQUIRE_THROWS_AS(book.cancel_order(1), std::logic_error);

    // clear resets mode and allows l3
    book.clear();
    REQUIRE(book.mode() == BookMode::Unset);

    book.add_order(1, Side::Buy, 9000.0, 500);
    REQUIRE(book.mode() == BookMode::L3);
    REQUIRE_THROWS_AS(book.update_level(Side::Buy, 9000.0, 500), std::logic_error);

    // modifying an order to 0 quantity removes it without leaving a ghost level
    book.modify_order(1, 9025.0, 0);
    REQUIRE(book.is_empty());
    REQUIRE(book.best_bid() == 0.0);
    REQUIRE(book.best_bid_qty() == 0);

    // duplicate add_order id replaces previous state without leaking phantom volume
    book.add_order(42, Side::Buy, 9000.0, 500);
    book.add_order(42, Side::Buy, 9025.0, 300);
    REQUIRE(book.volume_at_price(Side::Buy, 9000.0) == 0);
    REQUIRE(book.best_bid() == 9025.0);
    REQUIRE(book.best_bid_qty() == 300);
}