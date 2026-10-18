#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/engine.hpp"

using namespace curb;

namespace {

class RoundTripStrategy : public IStrategy {
public:
    void on_init(StrategyContext& ctx) override {
        ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));
    }

    void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
        auto pos = ctx.get_position("BBCA");
        if (bar.timestamp_ns == 1'000'000'000LL && pos.is_flat()) {
            // Buy 10 lots (1,000 shares) at ask 9000
            ctx.buy_limit("BBCA", 9000.0, 1000);
        } else if (bar.timestamp_ns == 3'000'000'000LL && pos.quantity == 1000) {
            // Sell 10 lots (1,000 shares) at bid 9300
            ctx.sell_limit("BBCA", 9300.0, 1000);
        }
    }
};

} // namespace

TEST_CASE("BacktestEngine: End-to-end simulation, sanitizer, metrics, and Monte Carlo", "[engine]") {
    BacktestEngine engine(100'000'000.0, 0); // Rp 100M, 0 latency
    BpsFeeModel zero_fee(0.0, 0.0);
    DataSanitizer sanitizer;
    engine.set_fee_model(&zero_fee);
    engine.set_sanitizer(&sanitizer);

    // Seed orderbook liquidity at T=0, then run 4 bars + 1 corrupt off-board NG trade
    MarketEvent q_ask(500'000'000LL, "BBCA", EventType::Quote, 9000.0, 5000);
    q_ask.side = Side::Sell;

    MarketEvent b1(1'000'000'000LL, "BBCA", EventType::Bar);
    b1.close = 9000.0;
    b1.volume = 2000;

    // Dirty NG negotiated board trade that sanitizer must drop
    MarketEvent dirty_ng(1'500'000'000LL, "BBCA", EventType::Trade, 7500.0, 1000);
    dirty_ng.market_board = "NG";

    MarketEvent b2(2'000'000'000LL, "BBCA", EventType::Bar);
    b2.close = 9400.0; // MFE peak (+400,000)
    b2.volume = 2000;

    MarketEvent q_bid(2'500'000'000LL, "BBCA", EventType::Quote, 9300.0, 5000);
    q_bid.side = Side::Buy;

    MarketEvent b3(3'000'000'000LL, "BBCA", EventType::Bar);
    b3.close = 9300.0; // Exit @ 9300 (+300,000 realized)
    b3.volume = 2000;

    std::vector<MarketEvent> tape{q_ask, b1, dirty_ng, b2, q_bid, b3};
    RoundTripStrategy strat;
    auto result = engine.run(tape, strat);

    REQUIRE(result.events_processed == 5);
    REQUIRE(result.events_dropped == 1);
    REQUIRE(result.trades.size() == 1);
    REQUIRE(result.trades[0].pnl == Catch::Approx(300'000.0));
    REQUIRE(result.trades[0].mfe == Catch::Approx(400'000.0));
    REQUIRE(result.trades[0].holding_seconds == Catch::Approx(2.0));
    REQUIRE(result.metrics.total_net_profit == Catch::Approx(300'000.0));

    auto mc = result.run_monte_carlo(100, 0.15, 42);
    REQUIRE(mc.num_paths == 100);
    REQUIRE(mc.num_steps == 2);
}