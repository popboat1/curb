#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/strategy/strategy.hpp"
#include "curb/strategy/context.hpp"

using namespace curb;

namespace {

class TestAlphaStrategy : public IStrategy {
public:
    bool initialized{false};
    int bars_seen{0};
    int fills_seen{0};
    int inferences_seen{0};
    OrderId active_buy_id{0};

    void on_init(StrategyContext& ctx) override {
        initialized = true;
        ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));
    }

    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
        ++bars_seen;
        if (bars_seen == 1 && !bar.features.empty()) {
            // Request async ML inference on bar 1
            ctx.request_async_inference(bar.symbol, bar.close, bar.features);
        }
    }

    void on_inference_ready(const InferenceResult& result, StrategyContext& ctx) override {
        ++inferences_seen;
        if (result.primary_score() > 0.5) {
            // Place a passive buy limit order at 9000 for 5 lots (500 shares)
            auto [oid, reason] = ctx.buy_limit(result.symbol, 9000.0, 500);
            REQUIRE(reason == RejectReason::None);
            active_buy_id = oid;
        }
    }

    void on_fill(const Fill& fill, StrategyContext& ctx) override {
        ++fills_seen;
    }
};

} // namespace

TEST_CASE("Strategy: Full lifecycle with async ML inference, FIFO fill, and portfolio PnL", "[strategy]") {
    IdxEquityFeeModel fee_model;
    IdxFraksi tick_rule;
    LinearMlModel model({1.0}, 0.0, false); // score = 1.0 * f[0]

    StrategyContext ctx(50'000'000.0, 5'000'000LL); // Rp 50M cash, 5ms gateway latency
    ctx.set_fee_model(&fee_model);
    ctx.set_tick_rule(&tick_rule);
    ctx.configure_async_inference(&model, 15'000'000LL); // 15ms ML compute latency

    TestAlphaStrategy strat;
    strat.on_init(ctx);
    REQUIRE(strat.initialized);

    // T = 10ms: Initial L2 quote sets 200 shares at bid 9000, 500 shares at ask 9025
    MarketEvent q1(10'000'000LL, "BBCA", EventType::Quote, 9000.0, 200);
    q1.side = Side::Buy;
    ctx.step_event(q1, strat);

    MarketEvent q2(10'000'000LL, "BBCA", EventType::Quote, 9025.0, 500);
    q2.side = Side::Sell;
    ctx.step_event(q2, strat);

    // T = 100ms: Bar 1 arrives with feature [0.8] -> triggers 15ms async inference (ready at T = 115ms)
    MarketEvent b1(100'000'000LL, "BBCA", EventType::Bar);
    b1.close = 9025.0;
    b1.volume = 100;
    b1.features = {0.8};
    ctx.step_event(b1, strat);
    REQUIRE(strat.bars_seen == 1);
    REQUIRE(strat.inferences_seen == 0);

    // T = 115ms: Quote arrives -> triggers inference completion -> strategy submits buy limit @ 9000 (arrives at T = 120ms)
    MarketEvent q3(115'000'000LL, "BBCA", EventType::Quote, 9000.0, 200);
    q3.side = Side::Buy;
    ctx.step_event(q3, strat);
    REQUIRE(strat.inferences_seen == 1);
    REQUIRE(strat.active_buy_id == 1);
    // Cash for 500 shares @ 9000 + fee is locked while order is in flight
    REQUIRE(ctx.portfolio().locked_cash() > 4'500'000.0);

    // T = 125ms: Order has arrived at exchange (at T=120ms, behind 200 shares in FIFO queue).
    // Now a trade print of 700 shares @ 9000 sweeps the 200 queue ahead + fills all 500 of our shares!
    MarketEvent t1(125'000'000LL, "BBCA", EventType::Trade, 9000.0, 700);
    ctx.step_event(t1, strat);
    REQUIRE(strat.fills_seen == 1);
    REQUIRE(ctx.get_position("BBCA").quantity == 500);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(0.0));

    // T = 130ms: Price rallies to 9200 -> unrealized profit = (9200 - 9000) * 500 = Rp 100,000
    MarketEvent t2(130'000'000LL, "BBCA", EventType::Trade, 9200.0, 100);
    ctx.step_event(t2, strat);
    REQUIRE(ctx.portfolio().total_unrealized_pnl() == Catch::Approx(100'000.0));
}

TEST_CASE("StrategyContext: cancel_order holds cash lock until gateway arrival", "[strategy]") {
    IdxEquityFeeModel fee_model;
    StrategyContext ctx(10'000'000.0, 10'000'000LL); // 10ms gateway latency
    ctx.set_fee_model(&fee_model);
    ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));

    IStrategy noop;
    ctx.set_now_ns(100'000'000LL);
    auto [oid, reason] = ctx.buy_limit("BBCA", 9000.0, 500);
    REQUIRE(reason == RejectReason::None);
    double locked_after_submit = ctx.portfolio().locked_cash();
    REQUIRE(locked_after_submit > 4'500'000.0);

    // Order arrives at T = 110ms
    ctx.step_event(MarketEvent(110'000'000LL, "BBCA", EventType::Quote, 8975.0, 100), noop);
    // Cancel sent at T = 110ms arrives at T = 120ms -> cash MUST stay locked before 120ms
    REQUIRE(ctx.cancel_order("BBCA", oid));
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(locked_after_submit));

    ctx.step_event(MarketEvent(115'000'000LL, "BBCA", EventType::Quote, 8975.0, 100), noop);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(locked_after_submit));

    // At T = 120ms cancel reaches gateway and releases reservation
    ctx.step_event(MarketEvent(120'000'000LL, "BBCA", EventType::Quote, 8975.0, 100), noop);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(0.0));
}

TEST_CASE("StrategyContext: synchronous pre-trade validation returns typed RejectReasons", "[strategy]") {
    IdxEquityFeeModel fee_model;
    IdxFraksi tick_rule;
    StrategyContext ctx(10'000'000.0, 0);
    ctx.set_fee_model(&fee_model);
    ctx.set_tick_rule(&tick_rule);
    ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));
    ctx.set_now_ns(1'000'000'000LL);

    // buy_limit checks: zero qty, negative px, bad lot, out-of-bounds, bad tick, insufficient cash
    REQUIRE(ctx.buy_limit("BBCA", 9000.0, 0).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.buy_limit("BBCA", 9000.0, -100).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.buy_limit("BBCA", 0.0, 100).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.buy_limit("BBCA", -5.0, 100).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.buy_limit("BBCA", 9000.0, 50).second == RejectReason::InvalidLot);
    REQUIRE(ctx.buy_limit("BBCA", 11000.0, 100).second == RejectReason::PriceOutOfLimits);
    REQUIRE(ctx.buy_limit("BBCA", 7000.0, 100).second == RejectReason::PriceOutOfLimits);
    REQUIRE(ctx.buy_limit("BBCA", 9010.0, 100).second == RejectReason::InvalidTick);
    REQUIRE(ctx.buy_limit("BBCA", 9000.0, 10'000).second == RejectReason::InsufficientCash);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(0.0));

    // sell_limit checks without shorting: validation errors must not masquerade as InsufficientCash
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 0).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.sell_limit("BBCA", -5.0, 100).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 50).second == RejectReason::InvalidLot);
    REQUIRE(ctx.sell_limit("BBCA", 11000.0, 100).second == RejectReason::PriceOutOfLimits);
    REQUIRE(ctx.sell_limit("BBCA", 9010.0, 100).second == RejectReason::InvalidTick);
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 100).second == RejectReason::InsufficientCash);

    // sell_limit checks with shorting enabled
    ctx.set_allow_short(true);
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 0).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.sell_limit("BBCA", -5.0, 100).second == RejectReason::InvalidPriceOrQty);
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 50).second == RejectReason::InvalidLot);
    REQUIRE(ctx.sell_limit("BBCA", 7000.0, 100).second == RejectReason::PriceOutOfLimits);
    REQUIRE(ctx.sell_limit("BBCA", 9010.0, 100).second == RejectReason::InvalidTick);
    REQUIRE(ctx.sell_limit("BBCA", 9000.0, 100).second == RejectReason::None);
}

TEST_CASE("StrategyContext: delayed gateway rejection fires on_reject when limits tighten mid-flight", "[strategy]") {
    class RejectCatcher : public IStrategy {
    public:
        std::vector<std::pair<OrderId, RejectReason>> rejects;
        void on_reject(OrderId order_id, RejectReason reason, StrategyContext&) override {
            rejects.emplace_back(order_id, reason);
        }
    };

    IdxFraksi tick_rule;
    StrategyContext ctx(10'000'000.0, 10'000'000LL); // 10ms latency
    ctx.set_tick_rule(&tick_rule);
    ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));

    RejectCatcher strat;
    ctx.set_now_ns(100'000'000LL);
    auto [oid, reason] = ctx.buy_limit("BBCA", 10500.0, 100);
    REQUIRE(reason == RejectReason::None);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(1'050'000.0));

    // tighten limits mid-flight at T = 105ms before order arrives at T = 110ms
    MarketEvent tighten(105'000'000LL, "BBCA", EventType::Trade, 9000.0, 100);
    tighten.ara_price = 10000.0;
    tighten.arb_price = 8000.0;
    ctx.step_event(tighten, strat);
    REQUIRE(strat.rejects.empty());

    // at T = 115ms gateway delivers delayed rejection and unlocks cash
    ctx.step_event(MarketEvent(115'000'000LL, "BBCA", EventType::Trade, 9000.0, 100), strat);
    REQUIRE(strat.rejects.size() == 1);
    REQUIRE(strat.rejects[0].first == oid);
    REQUIRE(strat.rejects[0].second == RejectReason::PriceOutOfLimits);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(0.0));
}