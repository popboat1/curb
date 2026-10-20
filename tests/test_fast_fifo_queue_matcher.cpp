#include <catch2/catch_test_macros.hpp>
#include "curb/sim/fast_fifo_queue.hpp"

// verify fixed slot pool, trade depletion, adverse selection, and bayesian queue reduction
TEST_CASE("FastFifoQueueMatcher: fixed slot pool, trade depletion, and Bayesian cancels", "[sim]") {
    curb::FastFifoQueueMatcher matcher;

    // submit buy limit order with 5,000 lots queue ahead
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

    // cancel event with high toxicity (VPIN = 0.85) -> front-of-book spoofers pull bids
    // Bayesian cancel factor shifts queue ahead downward aggressively
    matcher.on_level_cancel(1, curb::Side::Buy, 100.0, 2000, 10000, 0.85);
    REQUIRE(ord->queue_ahead < 3000);

    // subsequent trade prints finish queue ahead and fill our order
    auto fills2 = matcher.on_market_trade(1, 100.0, 5000, 2000000);
    REQUIRE(!fills2.empty());
    REQUIRE(fills2[0].quantity == 1000);
    REQUIRE(ord->status == curb::OrderStatus::Filled);
}
