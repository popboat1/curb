#include <catch2/catch_test_macros.hpp>
#include <array>
#include <limits>
#include "curb/sim/fast_fifo_queue.hpp"

TEST_CASE("FastFifoQueueMatcher: fixed slot pool, trade depletion, and toxicity cancels", "[sim]") {
    curb::FastFifoQueueMatcher matcher;

    curb::OrderRequest req{};
    req.order_id = 1001;
    req.symbol_id = 1;
    req.side = curb::Side::Buy;
    req.price = 100.0;
    req.quantity = 1000;
    req.explicit_queue_ahead = 5000;

    auto reason = matcher.submit_order(req);
    REQUIRE(reason == curb::RejectReason::None);

    // trade print of 2,000 lots at price 100 -> queue ahead reduces to 3,000
    auto fills1 = matcher.on_market_trade(1, 100.0, 2000, 1000000);
    REQUIRE(fills1.empty());
    const auto* ord = matcher.get_order(1001);
    REQUIRE(ord != nullptr);
    REQUIRE(ord->queue_ahead == 3000);

    // cancel event with high toxicity (vpin = 0.85) depletes queue aggressively
    matcher.on_level_cancel(1, curb::Side::Buy, 100.0, 2000, 10000, 0.85);
    REQUIRE(ord->queue_ahead < 3000);

    // subsequent trade prints finish queue ahead and fill our order
    auto fills2 = matcher.on_market_trade(1, 100.0, 5000, 2000000);
    REQUIRE(!fills2.empty());
    REQUIRE(fills2[0].quantity == 1000);
    REQUIRE(ord->status == curb::OrderStatus::Filled);
}

TEST_CASE("FastFifoQueueMatcher: 2-order print cap, partial fills, rejects, and cancel bounds", "[sim]") {
    curb::FastFifoQueueMatcher m;

    // reject order_id == 0 and duplicate active order_id
    curb::OrderRequest zero_id{0, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 0.3, 100, 0, 0, 0, 1};
    REQUIRE(m.submit_order(zero_id) == curb::RejectReason::InvalidOrderId);

    curb::OrderRequest r1{10, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 0.3, 300, 1000, 0, 0, 1};
    curb::OrderRequest r2{11, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 0.3, 400, 1000, 0, 0, 1};
    REQUIRE(m.submit_order(r1) == curb::RejectReason::None);
    REQUIRE(m.submit_order(r2) == curb::RejectReason::None);
    REQUIRE(m.submit_order(r1) == curb::RejectReason::DuplicateOrderId);

    // single print of 1,450 at 0.1 + 0.2: 1,000 clears external queue, 300 fills r1, 150 partially fills r2
    std::array<curb::Fill, curb::FastFifoQueueMatcher::MAX_ACTIVE_ORDERS> buf{};
    size_t nf = m.on_market_trade(1, 0.1 + 0.2, 1450, 500, buf);
    REQUIRE(nf == 2);
    REQUIRE(buf[0].quantity == 300);
    REQUIRE(buf[1].quantity == 150);
    REQUIRE(m.get_order(11)->status == curb::OrderStatus::PartiallyFilled);
    REQUIRE(m.get_order(11)->remaining_quantity() == 250);

    // subsequent trade finishes partially filled r2; cancel after fill returns false
    nf = m.on_market_trade(1, 0.3, 250, 600, buf);
    REQUIRE(nf == 1);
    REQUIRE(buf[0].quantity == 250);
    REQUIRE(m.get_order(11)->status == curb::OrderStatus::Filled);
    REQUIRE_FALSE(m.cancel_order(11));

    // pro-rata cancel with vpin=0, NaN vpin, negative canceled_qty, and remaining_level_qty clamp
    curb::OrderRequest r3{12, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 100.0, 100, 200, 0, 0, 1};
    REQUIRE(m.submit_order(r3) == curb::RejectReason::None);
    m.on_level_cancel(1, curb::Side::Buy, 100.0, -50, 1000, 0.5);
    REQUIRE(m.get_order(12)->queue_ahead == 200);
    m.on_level_cancel(1, curb::Side::Buy, 100.0, 900, 1000, std::numeric_limits<double>::quiet_NaN());
    REQUIRE(m.get_order(12)->queue_ahead <= 100);
    REQUIRE(m.cancel_order(12));

    // pool-full returns RejectReason::PoolFull
    curb::FastFifoQueueMatcher full_m;
    for (uint64_t oid = 1; oid <= curb::FastFifoQueueMatcher::MAX_ACTIVE_ORDERS; ++oid) {
        curb::OrderRequest ro{oid, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 100.0, 100, 0, 0, 0, 1};
        REQUIRE(full_m.submit_order(ro) == curb::RejectReason::None);
    }
    curb::OrderRequest overflow{9999, "", curb::Side::Buy, curb::OrderType::Limit, curb::TimeInForce::Day, 100.0, 100, 0, 0, 0, 1};
    REQUIRE(full_m.submit_order(overflow) == curb::RejectReason::PoolFull);
}
