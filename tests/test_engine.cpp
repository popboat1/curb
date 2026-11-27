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

TEST_CASE("BacktestEngine: position flip preserves newly opened opposite leg tracker", "[engine]") {
    class FlipStrategy : public IStrategy {
    public:
        void on_init(StrategyContext& ctx) override {
            ctx.set_allow_short(true);
            ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));
        }
        void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
            if (bar.timestamp_ns == 1'000'000'000LL) {
                ctx.buy_limit("BBCA", 9000.0, 500);
            } else if (bar.timestamp_ns == 2'000'000'000LL) {
                // Single 800-share sell flips +500 long -> -300 short
                ctx.sell_limit("BBCA", 9200.0, 800);
            } else if (bar.timestamp_ns == 3'000'000'000LL) {
                ctx.buy_limit("BBCA", 9000.0, 300);
            }
        }
    };

    BacktestEngine engine(100'000'000.0, 0);
    BpsFeeModel zero_fee(0.0, 0.0);
    engine.set_fee_model(&zero_fee);

    MarketEvent q_ask1(500'000'000LL, "BBCA", EventType::Quote, 9000.0, 1000);
    q_ask1.side = Side::Sell;
    MarketEvent b1(1'000'000'000LL, "BBCA", EventType::Bar);
    b1.close = 9000.0;
    MarketEvent q_bid2(1'500'000'000LL, "BBCA", EventType::Quote, 9200.0, 1000);
    q_bid2.side = Side::Buy;
    MarketEvent b2(2'000'000'000LL, "BBCA", EventType::Bar);
    b2.close = 9200.0;
    MarketEvent q_ask3(2'500'000'000LL, "BBCA", EventType::Quote, 9000.0, 1000);
    q_ask3.side = Side::Sell;
    MarketEvent b3(3'000'000'000LL, "BBCA", EventType::Bar);
    b3.close = 9000.0;

    FlipStrategy strat;
    auto res = engine.run(std::vector<MarketEvent>{q_ask1, b1, q_bid2, b2, q_ask3, b3}, strat);

    REQUIRE(res.trades.size() == 2);
    REQUIRE(res.trades[0].side == Side::Buy);
    REQUIRE(res.trades[0].size == Catch::Approx(500.0));
    REQUIRE(res.trades[0].pnl == Catch::Approx(100'000.0));
    REQUIRE(res.trades[1].side == Side::Sell);
    REQUIRE(res.trades[1].size == Catch::Approx(300.0));
    REQUIRE(res.trades[1].pnl == Catch::Approx(60'000.0));
}

TEST_CASE("BacktestEngine: partial fills share single IDX minimum ticket fee in TradeRecord pnl", "[engine]") {
    class PartialBuyExitStrategy : public IStrategy {
    public:
        void on_init(StrategyContext& ctx) override {
            ctx.register_instrument(InstrumentSpec::idx_equity("DEWA", 200.0, 270.0, 130.0));
        }
        void on_quote(const MarketEvent& q, StrategyContext& ctx) override {
            if (q.timestamp_ns == 100'000'000LL) {
                // Small buy: 500 shares @ 200 = Rp 100,000 notional (raw fee 151.50 -> Rp 5,000 floor)
                ctx.buy_limit("DEWA", 200.0, 500);
            }
        }
        void on_bar(const MarketEvent& bar, StrategyContext& ctx) override {
            if (bar.timestamp_ns == 400'000'000LL) {
                ctx.sell_limit("DEWA", 220.0, 500);
            }
        }
    };

    BacktestEngine engine(10'000'000.0, 0);
    IdxEquityFeeModel idx_fee;
    IdxFraksi idx_tick;
    engine.set_fee_model(&idx_fee);
    engine.set_tick_rule(&idx_tick);

    // Passive buy rests at 200, then fills via two partial trade prints (200 + 300 shares)
    MarketEvent q_bid(100'000'000LL, "DEWA", EventType::Quote, 200.0, 0);
    q_bid.side = Side::Buy;
    MarketEvent t1(200'000'000LL, "DEWA", EventType::Trade, 200.0, 200);
    MarketEvent t2(300'000'000LL, "DEWA", EventType::Trade, 200.0, 300);
    MarketEvent q_exit_bid(350'000'000LL, "DEWA", EventType::Quote, 220.0, 1000);
    q_exit_bid.side = Side::Buy;
    MarketEvent b_exit(400'000'000LL, "DEWA", EventType::Bar);
    b_exit.close = 220.0;

    PartialBuyExitStrategy strat;
    auto res = engine.run(std::vector<MarketEvent>{q_bid, t1, t2, q_exit_bid, b_exit}, strat);

    REQUIRE(res.fills.size() == 3);
    REQUIRE(res.fills[0].fee == Catch::Approx(5000.0));
    REQUIRE(res.fills[1].fee == Catch::Approx(0.0));
    REQUIRE(res.fills[2].fee == Catch::Approx(5000.0));
    REQUIRE(engine.context().portfolio().total_fees() == Catch::Approx(10'000.0));

    // Gross profit = (220 - 200) * 500 = +10,000; single buy floor (5,000) + single sell floor (5,000) = 0 net
    REQUIRE(res.trades.size() == 1);
    REQUIRE(res.trades[0].pnl == Catch::Approx(0.0));
    REQUIRE(res.metrics.total_net_profit == Catch::Approx(0.0));
}