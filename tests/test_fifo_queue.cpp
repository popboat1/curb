#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/core/types.hpp"
#include "curb/core/orderbook.hpp"
#include "curb/sim/fifo_queue.hpp"
#include "curb/sim/flight_recorder.hpp"
#include "curb/sim/simulated_gateway.hpp"

using namespace curb;

TEST_CASE("FifoQueue: Queue depletion and priority", "[fifo_queue]") {
    FifoQueueMatcher matcher;

    // placed limit buy at 200 with 1,000 shares ahead in queue
    REQUIRE(matcher.place_order(1, "VKTR", Side::Buy, 200.0, 500, /* queue_ahead = */ 1000));

    // 1. trade of 400 shares prints at 200: queue_ahead decreases to 600, NO fill yet
    auto fills1 = matcher.on_market_trade("VKTR", 200.0, 400);
    REQUIRE(fills1.empty());
    REQUIRE(matcher.active_orders()[0].queue_ahead == 600);

    // 2. trade of 600 shares prints at 200: queue_ahead reaches 0, NO fill yet
    auto fills2 = matcher.on_market_trade("VKTR", 200.0, 600);
    REQUIRE(fills2.empty());
    REQUIRE(matcher.active_orders()[0].queue_ahead == 0);

    // 3. trade of 300 shares prints at 200: partial fill of 300 shares!
    auto fills3 = matcher.on_market_trade("VKTR", 200.0, 300);
    REQUIRE(fills3.size() == 1);
    REQUIRE(fills3[0].quantity == 300);
    REQUIRE(fills3[0].price == 200.0);
    REQUIRE(matcher.active_orders()[0].filled_quantity == 300);
    REQUIRE(matcher.active_orders()[0].remaining_quantity() == 200);

    // 4. trade prints at 198 (below 200): level swept, remaining 200 shares fill!
    auto fills4 = matcher.on_market_trade("VKTR", 198.0, 500);
    REQUIRE(fills4.size() == 1);
    REQUIRE(fills4[0].quantity == 200);
    REQUIRE(matcher.active_orders().empty()); // order completely finished
}

TEST_CASE("FifoQueue: Statutory ARA/ARB limits validation", "[fifo_queue]") {
    FifoQueueMatcher matcher;
    InstrumentLimits limits{135.0, 65.0, 100.0}; // ARA 135 (+35%), ARB 65 (-35%)

    // 1. valid buy order at 100
    REQUIRE(matcher.place_order(1, "GIAA", Side::Buy, 100.0, 1000, 500, 1, limits));

    // 2. order outside ARA ceiling (140.0 > 135.0) rejected
    REQUIRE_FALSE(matcher.place_order(2, "GIAA", Side::Buy, 140.0, 1000, 0, 0, limits));

    // 3. order outside ARB floor (60.0 < 65.0) rejected
    REQUIRE_FALSE(matcher.place_order(3, "GIAA", Side::Sell, 60.0, 1000, 0, 0, limits));

    // 4. valid order at exact ARA ceiling
    REQUIRE(matcher.place_order(4, "GIAA", Side::Buy, 135.0, 500, 10000, 2, limits));
    REQUIRE(matcher.active_orders().size() == 2);
}

TEST_CASE("FifoQueue: OrderBook depth integration and explicit queue override", "[fifo_queue]") {
    FifoQueueMatcher matcher;
    OrderBook book("BREN");

    // set up L2 depth: 5,000 shares at 1,000 bid
    book.update_level(Side::Buy, 1000.0, 5000);

    // 1. place order using book depth: queue_ahead automatically set to 5,000
    REQUIRE(matcher.place_order_with_book(10, "BREN", Side::Buy, 1000.0, 200, book));
    const auto* ord1 = matcher.get_order(10);
    REQUIRE(ord1 != nullptr);
    REQUIRE(ord1->queue_ahead == 5000);

    // 2. place order with explicit Stockbit queue_lot override (e.g. 1,200) and queue_number (4)
    REQUIRE(matcher.place_order_with_book(11, "BREN", Side::Buy, 1000.0, 300, book, 
                                          /* explicit_queue_ahead = */ 1200, 
                                          /* queue_number = */ 4));
    const auto* ord2 = matcher.get_order(11);
    REQUIRE(ord2 != nullptr);
    REQUIRE(ord2->queue_ahead == 1200);
    REQUIRE(ord2->queue_number == 4);
}

TEST_CASE("FifoQueue: FIFO Amend Priority Trap", "[fifo_queue]") {
    FifoQueueMatcher matcher;
    OrderBook book("BBCA");
    book.update_level(Side::Buy, 9000.0, 10000);
    book.update_level(Side::Buy, 9050.0, 25000);

    // place order for 500 shares at 9,000 with 10,000 ahead
    REQUIRE(matcher.place_order_with_book(1, "BBCA", Side::Buy, 9000.0, 500, book));
    
    // partially deplete queue from 10,000 to 4,000
    matcher.on_market_trade("BBCA", 9000.0, 6000);
    REQUIRE(matcher.get_order(1)->queue_ahead == 4000);

    // 1. Volume reduction (500 -> 300) at same price: PRESERVES priority!
    REQUIRE(matcher.amend_order(1, 9000.0, 300, &book));
    REQUIRE(matcher.get_order(1)->quantity == 300);
    REQUIRE(matcher.get_order(1)->queue_ahead == 4000); // untouched

    // 2. Volume expansion (300 -> 800) at same price: LOSES priority (tail of queue)!
    REQUIRE(matcher.amend_order(1, 9000.0, 800, &book));
    REQUIRE(matcher.get_order(1)->quantity == 800);
    REQUIRE(matcher.get_order(1)->queue_ahead == 10000); // reset to book volume

    // 3. Price change (9000 -> 9050): LOSES priority (moves behind 9050 depth)!
    REQUIRE(matcher.amend_order(1, 9050.0, 400, &book));
    REQUIRE(matcher.get_order(1)->price == 9050.0);
    REQUIRE(matcher.get_order(1)->queue_ahead == 25000); // 9050 depth

    // 4. Price change with explicit queue override
    REQUIRE(matcher.amend_order(1, 9050.0, 400, &book, /* explicit_queue_ahead = */ 1500));
    REQUIRE(matcher.get_order(1)->queue_ahead == 1500);

    // 5. Cancel order
    REQUIRE(matcher.cancel_order(1));
    // market trade prints at 9050: no fills because order is canceled
    auto fills = matcher.on_market_trade("BBCA", 9050.0, 50000);
    REQUIRE(fills.empty());
}

TEST_CASE("FlightRecorder: Zero allocation ring buffer", "[flight_recorder]") {
    FlightRecorder recorder;
    REQUIRE(recorder.size() == 0);

    FlightRecord r1{1000, FlightEventType::OrderPlaced, 1, 200.0, 500, 1000, 10000000.0};
    FlightRecord r2{2000, FlightEventType::OrderFilled, 1, 200.0, 500, 0, 9900000.0};

    recorder.record(r1);
    recorder.record(r2);

    REQUIRE(recorder.size() == 2);
    auto dumped = recorder.dump_recent(2);
    REQUIRE(dumped.size() == 2);
    REQUIRE(dumped[0].timestamp_ns == 1000);
    REQUIRE(dumped[1].timestamp_ns == 2000);
}

TEST_CASE("FifoQueue: exact price comparison for sub-cent instruments", "[fifo_queue]") {
    FifoQueueMatcher m;

    // noisy double equal to our bid still counts as "at our price"
    REQUIRE(m.place_order(1, "BTC", Side::Buy, 0.3, 10, 0));
    REQUIRE(m.on_market_trade("BTC", 0.1 + 0.2, 4).size() == 1);

    // one tick (0.00001) above our bid is NOT our price; the old 1e-4 epsilon filled this
    REQUIRE(m.place_order(2, "XRP", Side::Buy, 0.50001, 10, 0));
    REQUIRE(m.on_market_trade("XRP", 0.50002, 5).empty());

    // statutory bounds are exact; no 0.1% slack above ARA
    InstrumentLimits limits{135.0, 65.0, 100.0};
    REQUIRE(limits.is_within_bounds(135.0));
    REQUIRE_FALSE(limits.is_within_bounds(135.1));
}

TEST_CASE("FifoQueue: multiple own orders at same level share trade volume in FIFO order", "[fifo_queue]") {
    FifoQueueMatcher m;

    // two buy orders at 200.0 behind the same 1,000 external queue
    REQUIRE(m.place_order(1, "BBCA", Side::Buy, 200.0, 300, /* queue_ahead = */ 1000));
    REQUIRE(m.place_order(2, "BBCA", Side::Buy, 200.0, 400, /* queue_ahead = */ 1000));
    // duplicate order_id rejected
    REQUIRE_FALSE(m.place_order(1, "BBCA", Side::Buy, 200.0, 100, 0));

    // single print of 1,450 shares: 1,000 clears external queue, 300 fills order 1, remaining 150 partially fills order 2
    auto fills = m.on_market_trade("BBCA", 200.0, 1450);
    REQUIRE(fills.size() == 2);
    REQUIRE(fills[0].quantity == 300);
    REQUIRE(fills[1].quantity == 150);

    // order 1 is complete and removed; order 2 has 250 remaining
    REQUIRE(m.get_order(1) == nullptr);
    REQUIRE(m.get_order(2) != nullptr);
    REQUIRE(m.get_order(2)->remaining_quantity() == 250);

    // cancel removes order immediately from active_orders
    REQUIRE(m.cancel_order(2));
    REQUIRE(m.active_orders().empty());
}

TEST_CASE("FifoQueue: cancel-driven level clamping and full fill attribution", "[fifo_queue]") {
    FifoQueueMatcher m;

    // place buy at 500.0 behind a 10,000-share spoofed wall
    REQUIRE(m.place_order(77, "TLKM", Side::Buy, 500.0, 200, /* queue_ahead = */ 10000));

    // spoofed wall cancels down to 300 shares; queue_ahead clamps to 300
    m.on_level_update("TLKM", Side::Buy, 500.0, 300);
    REQUIRE(m.get_order(77)->queue_ahead == 300);

    // 450-share trade prints at 500.0 at t=999: 300 clears queue, 150 fills order 77
    auto fills = m.on_market_trade("TLKM", 500.0, 450, /* timestamp_ns = */ 999);
    REQUIRE(fills.size() == 1);
    REQUIRE(fills[0].order_id == 77);
    REQUIRE(fills[0].symbol == "TLKM");
    REQUIRE(fills[0].timestamp_ns == 999);
    REQUIRE(fills[0].quantity == 150);

    // FlightRecorder stays small on the stack (heap-backed 64K ring buffer)
    REQUIRE(sizeof(FlightRecorder) < 256);
}

TEST_CASE("FifoQueue: OrderRequest and PreTrade validation with RejectReason", "[fifo_queue]") {
    FifoQueueMatcher m;
    OrderBook book("BBCA");
    book.update_level(Side::Buy, 9025.0, 4000);

    auto spec = InstrumentSpec::idx_equity("BBCA", /* prev_close = */ 9000.0, /* ara = */ 10800.0, /* arb = */ 7200.0);
    IdxFraksi tick_rule;

    // 1. odd lot (150 shares != multiple of 100) rejected with InvalidLot
    OrderRequest bad_lot{1, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 9025.0, 150};
    REQUIRE(m.submit_order(bad_lot, &book, &spec, &tick_rule) == RejectReason::InvalidLot);

    // 2. off-tick price (9010 is not a multiple of 25 above 5000) rejected with InvalidTick
    OrderRequest bad_tick{2, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 9010.0, 200};
    REQUIRE(m.submit_order(bad_tick, &book, &spec, &tick_rule) == RejectReason::InvalidTick);

    // 3. above ARA ceiling (10850 > 10800) rejected with PriceOutOfLimits
    OrderRequest bad_ara{3, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 10850.0, 200};
    REQUIRE(m.submit_order(bad_ara, &book, &spec, &tick_rule) == RejectReason::PriceOutOfLimits);

    // 4. valid order succeeds and inherits 4,000 queue_ahead from book
    OrderRequest good_ord{4, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 9025.0, 500};
    REQUIRE(m.submit_order(good_ord, &book, &spec, &tick_rule) == RejectReason::None);
    REQUIRE(m.get_order(4) != nullptr);
    REQUIRE(m.get_order(4)->queue_ahead == 4000);

    // 5. duplicate order_id rejected with DuplicateOrderId
    REQUIRE(m.submit_order(good_ord, &book, &spec, &tick_rule) == RejectReason::DuplicateOrderId);
}

TEST_CASE("SimulatedGateway: taker book-walk, crossing limit remainder, and cancel-fill latency race", "[gateway]") {
    OrderBook book("BBCA");
    book.update_level(Side::Sell, 9025.0, 300);
    book.update_level(Side::Sell, 9050.0, 400);

    FifoQueueMatcher matcher;
    SimulatedGateway gw(/* entry_latency_ns = */ 500);

    // 1. submit crossing limit buy for 500 shares at 9050 at t=1000 (arrives at t=1500)
    OrderRequest cross_buy{10, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 9050.0, 500, std::nullopt, 0, 1000};
    gw.send_order(cross_buy);

    // at t=1200, order is still in flight
    auto early = gw.advance_to(1200, book, matcher);
    REQUIRE(early.taker_fills.empty());

    // at t=1500, order arrives and walks two ask levels: 300 @ 9025 + 200 @ 9050 as taker (is_maker = false)
    auto step1 = gw.advance_to(1500, book, matcher);
    REQUIRE(step1.taker_fills.size() == 2);
    REQUIRE_FALSE(step1.taker_fills[0].is_maker);
    REQUIRE(step1.taker_fills[0].price == 9025.0);
    REQUIRE(step1.taker_fills[0].quantity == 300);
    REQUIRE(step1.taker_fills[1].price == 9050.0);
    REQUIRE(step1.taker_fills[1].quantity == 200);
    REQUIRE(book.best_ask() == 9050.0);
    REQUIRE(book.best_ask_qty() == 200); // 400 - 200 left

    // 2. cancel-fill latency race: place passive buy at 9000, arrived at t=2500
    OrderRequest passive_buy{11, "BBCA", Side::Buy, OrderType::Limit, TimeInForce::Day, 9000.0, 400, 0, 0, 2000};
    gw.send_order(passive_buy);
    gw.advance_to(2500, book, matcher);
    REQUIRE(matcher.get_order(11) != nullptr);

    // strategy sends cancel at t=3000 (arrives at t=3500), but trade prints at t=3200!
    gw.send_cancel(11, /* submit_time_ns = */ 3000);
    gw.advance_to(3200, book, matcher); // cancel still in flight at t=3200
    auto race_fills = matcher.on_market_trade("BBCA", 9000.0, 400, 3200);
    REQUIRE(race_fills.size() == 1); // filled before cancel arrived!
    REQUIRE(race_fills[0].order_id == 11);

    // cancel arrives at t=3500 (no-op because order already filled at t=3200)
    gw.advance_to(3500, book, matcher);
    REQUIRE(matcher.active_orders().empty());
}

TEST_CASE("FifoQueue: sell-side depletion, CappedByTradeVolume sweep policy, and conservative amend", "[fifo_queue]") {
    FifoQueueMatcher m(SweepPolicy::CappedByTradeVolume);

    // place sell order for 1,000 shares at 500.0 with 400 ahead
    REQUIRE(m.place_order(1, "ASII", Side::Sell, 500.0, 1000, /* queue_ahead = */ 400));

    // size increase without a book pointer preserves queue_ahead (400) instead of resetting to 0
    REQUIRE(m.amend_order(1, 500.0, 1200, /* book = */ nullptr));
    REQUIRE(m.get_order(1)->queue_ahead == 400);

    // 1. trade of 500 at 500.0: 400 clears queue, 100 partially fills sell order (1,100 left)
    auto f1 = m.on_market_trade("ASII", 500.0, 500, 100);
    REQUIRE(f1.size() == 1);
    REQUIRE(f1[0].side == Side::Sell);
    REQUIRE(f1[0].quantity == 100);
    REQUIRE(m.get_order(1)->remaining_quantity() == 1100);

    // 2. trade-through at 505.0 with only 300 volume: capped at 300 under CappedByTradeVolume (800 left)
    auto f2 = m.on_market_trade("ASII", 505.0, 300, 200);
    REQUIRE(f2.size() == 1);
    REQUIRE(f2[0].quantity == 300);
    REQUIRE(m.get_order(1)->remaining_quantity() == 800);
}