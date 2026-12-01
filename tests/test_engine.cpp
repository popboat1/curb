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

TEST_CASE("BacktestEngine: options, futures, and fractional crypto fee, notional, and turnover scaling", "[engine]") {
    class TwoLegStrategy : public IStrategy {
    public:
        InstrumentSpec spec;
        Price buy_px;
        Price sell_px;
        Quantity qty;
        RejectReason buy_reason{RejectReason::None};
        RejectReason sell_reason{RejectReason::None};
        bool bought{false};
        bool sold{false};

        TwoLegStrategy(InstrumentSpec s, Price bp, Price sp, Quantity q)
            : spec(std::move(s)), buy_px(bp), sell_px(sp), qty(q) {}

        void on_init(StrategyContext& ctx) override {
            ctx.register_instrument(spec);
        }

        void on_trade(const MarketEvent& tr, StrategyContext& ctx) override {
            auto pos = ctx.get_position(spec.symbol);
            if (!bought && pos.is_flat()) {
                buy_reason = ctx.buy_limit(spec.symbol, buy_px, qty).second;
                bought = true;
            } else if (!sold && pos.quantity == qty && to_key(tr.price) == to_key(sell_px)) {
                sell_reason = ctx.sell_limit(spec.symbol, sell_px, qty).second;
                sold = true;
            }
        }
    };

    SECTION("Options 100x multiplier: 1 contract @ 25 -> 30 at 5 bps") {
        InstrumentSpec opt{};
        opt.symbol = "SPX_CALL";
        opt.multiplier = 100.0;
        opt.lot_size = 1;
        opt.qty_precision = 0;

        BacktestEngine eng(50'000.0, 0);
        BpsFeeModel fee(5.0, 5.0);
        eng.set_fee_model(&fee);

        std::vector<MarketEvent> tape{
            MarketEvent(1'000'000'000LL, "SPX_CALL", EventType::Trade, 25.0, 10),
            MarketEvent(2'000'000'000LL, "SPX_CALL", EventType::Trade, 25.0, 10),
            MarketEvent(3'000'000'000LL, "SPX_CALL", EventType::Trade, 30.0, 10),
            MarketEvent(4'000'000'000LL, "SPX_CALL", EventType::Trade, 30.0, 10),
        };
        TwoLegStrategy strat(opt, 25.0, 30.0, 1);
        auto res = eng.run(tape, strat);

        REQUIRE(strat.buy_reason == RejectReason::None);
        REQUIRE(strat.sell_reason == RejectReason::None);
        REQUIRE(res.fills.size() == 2);
        REQUIRE(res.fills[0].notional() == Catch::Approx(2500.0));
        REQUIRE(res.fills[1].notional() == Catch::Approx(3000.0));
        REQUIRE(res.fills[0].fee + res.fills[1].fee == Catch::Approx(2.75));
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].multiplier == Catch::Approx(100.0));
        REQUIRE(res.trades[0].pnl == Catch::Approx(497.25));
        REQUIRE(res.metrics.total_net_profit == Catch::Approx(497.25));
        REQUIRE(res.metrics.turnover == Catch::Approx(2500.0 / 50'000.0));
    }

    SECTION("Futures 5x multiplier: 5 bps charges 5x raw price*qty") {
        InstrumentSpec fut{};
        fut.symbol = "BTC_FUT";
        fut.multiplier = 5.0;
        fut.lot_size = 1;
        fut.qty_precision = 0;

        BacktestEngine eng(100'000.0, 0);
        BpsFeeModel fee(5.0, 5.0);
        eng.set_fee_model(&fee);

        std::vector<MarketEvent> tape{
            MarketEvent(1'000'000'000LL, "BTC_FUT", EventType::Trade, 1000.0, 10),
            MarketEvent(2'000'000'000LL, "BTC_FUT", EventType::Trade, 1000.0, 10),
            MarketEvent(3'000'000'000LL, "BTC_FUT", EventType::Trade, 1020.0, 10),
            MarketEvent(4'000'000'000LL, "BTC_FUT", EventType::Trade, 1020.0, 10),
        };
        TwoLegStrategy strat(fut, 1000.0, 1020.0, 2);
        auto res = eng.run(tape, strat);

        REQUIRE(res.fills.size() == 2);
        REQUIRE(res.fills[0].fee == Catch::Approx(5.0));
        REQUIRE(res.fills[1].fee == Catch::Approx(5.10));
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].pnl == Catch::Approx(200.0 - 10.10));
        REQUIRE(res.metrics.turnover == Catch::Approx(10'000.0 / 100'000.0));
    }

    SECTION("Fractional crypto qty_precision=8: 0.01 BTC @ 60k on 10k account") {
        InstrumentSpec btc{};
        btc.symbol = "BTCUSD";
        btc.multiplier = 1.0;
        btc.lot_size = 1;
        btc.qty_precision = 8;

        BacktestEngine eng(10'000.0, 0);
        BpsFeeModel fee(5.0, 5.0);
        eng.set_fee_model(&fee);

        constexpr Quantity q_001 = 1'000'000; // 0.01 * 1e8 satoshis
        std::vector<MarketEvent> tape{
            MarketEvent(1'000'000'000LL, "BTCUSD", EventType::Trade, 60'000.0, 10'000'000),
            MarketEvent(2'000'000'000LL, "BTCUSD", EventType::Trade, 60'000.0, 10'000'000),
            MarketEvent(3'000'000'000LL, "BTCUSD", EventType::Trade, 62'000.0, 10'000'000),
            MarketEvent(4'000'000'000LL, "BTCUSD", EventType::Trade, 62'000.0, 10'000'000),
        };
        TwoLegStrategy strat(btc, 60'000.0, 62'000.0, q_001);
        auto res = eng.run(tape, strat);

        REQUIRE(strat.buy_reason == RejectReason::None);
        REQUIRE(strat.sell_reason == RejectReason::None);
        REQUIRE(res.fills.size() == 2);
        REQUIRE(res.fills[0].notional() == Catch::Approx(600.0));
        REQUIRE(res.fills[0].fee == Catch::Approx(0.30));
        REQUIRE(res.fills[1].fee == Catch::Approx(0.31));
        REQUIRE(res.trades.size() == 1);
        REQUIRE(res.trades[0].pnl == Catch::Approx(20.0 - 0.61));
        REQUIRE(res.metrics.turnover == Catch::Approx(600.0 / 10'000.0));
    }
}

TEST_CASE("BacktestEngine: DataSanitizer falls back to registered InstrumentSpec limits without tick-jump masking", "[engine]") {
    SanitizeConfig scfg{};
    scfg.max_tick_jump_pct = 0.0; // disable tick jump so only statutory bounds filter
    scfg.enforce_statutory_bounds = true;
    scfg.arb_regime = IdxArbRegime::AutoByDate;

    DataSanitizer sanitizer(scfg);
    BacktestEngine eng(100'000'000.0, 0);
    eng.register_instrument(InstrumentSpec::idx_equity("BBRI", 4000.0, 4800.0, 3720.0));
    eng.set_sanitizer(&sanitizer);

    constexpr int64_t t0 = DataSanitizer::kOct2026Arb7StartNs + 1'000'000'000LL;
    std::vector<MarketEvent> tape{
        MarketEvent(t0 + 1, "BBRI", EventType::Trade, 4000.0, 100), // valid
        MarketEvent(t0 + 2, "BBRI", EventType::Trade, 4900.0, 100), // dropped: > ARA 4800
        MarketEvent(t0 + 3, "BBRI", EventType::Trade, 3600.0, 100), // dropped: < ARB 3720
        MarketEvent(t0 + 4, "BBRI", EventType::Trade, 4500.0, 100), // valid (+12.5% jump, inside bounds)
    };
    IStrategy noop;
    auto res = eng.run(tape, noop);

    REQUIRE(res.events_processed == 2);
    REQUIRE(res.events_dropped == 2);
}