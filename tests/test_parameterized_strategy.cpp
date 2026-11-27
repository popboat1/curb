#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/strategy/parameterized_strategy.hpp"
#include "curb/strategy/context.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/core/fraksi.hpp"

using namespace curb;

TEST_CASE("ParameterizedStrategy: configuration defaults and signal evaluation", "[strategy]") {
    ParameterizedStrategyConfig cfg;
    REQUIRE(cfg.shark_score_entry_long == Catch::Approx(0.65));
    REQUIRE(cfg.shark_score_entry_short == Catch::Approx(-0.65));
    REQUIRE(cfg.take_profit_1 == Catch::Approx(0.05));
    REQUIRE(cfg.take_profit_2 == Catch::Approx(0.10));
    REQUIRE(cfg.stop_loss == Catch::Approx(0.03));
    REQUIRE(cfg.breakeven_trigger == Catch::Approx(0.025));
    REQUIRE(cfg.breakeven_offset == Catch::Approx(0.005));

    ParameterizedStrategy strat(cfg);

    // test sharkscore calculation with cushion, ofi, broker flow
    // cushion = bid_vol / ask_vol = 3000 / 1000 = 3.0
    // ofi = +500 lots
    double score = strat.calculate_shark_score(3000, 1000, 500, 0.70);
    REQUIRE(score > 0.50);

    // test negative sharkscore
    double neg_score = strat.calculate_shark_score(500, 3000, -800, -0.60);
    REQUIRE(neg_score < -0.50);

    // test ev routing decision
    // wide spread (1000 vs 1010) with moderate alpha favors passive limit capture
    auto action_passive = strat.evaluate_ev_routing(Side::Buy, 1000.0, 1010.0, 0.85, 0.008);
    REQUIRE(action_passive == ExecutionAction::PassiveLimit);

    // tight spread with urgent alpha and low passive fill prob favors aggressive sweep
    auto action_agg = strat.evaluate_ev_routing(Side::Buy, 1000.0, 1002.0, 0.15, 0.03);
    REQUIRE(action_agg == ExecutionAction::AggressiveSweep);
}

TEST_CASE("ParameterizedStrategy: full long entry, breakeven ratchet, and TP ladder lifecycle", "[strategy]") {
    IdxEquityFeeModel fee_model;
    IdxFraksi tick_rule;

    StrategyContext ctx(50'000'000.0, 0); // zero latency for deterministic test
    ctx.set_fee_model(&fee_model);
    ctx.set_tick_rule(&tick_rule);
    ctx.register_instrument(InstrumentSpec::idx_equity("DEWA", 1000.0, 1350.0, 650.0));

    ParameterizedStrategyConfig cfg;
    cfg.shark_score_entry_long = 0.50;
    cfg.take_profit_1 = 0.05; // +5%
    cfg.take_profit_2 = 0.10; // +10%
    cfg.stop_loss = 0.03;     // -3%
    cfg.breakeven_trigger = 0.025; // +2.5%
    cfg.breakeven_offset = 0.005;  // +0.5%
    cfg.fixed_order_quantity = 1000;

    ParameterizedStrategy strat(cfg);
    strat.on_init(ctx);

    // step 1: prime order book at 1000 (bid) / 1005 (ask)
    MarketEvent q1(100'000'000, "DEWA", EventType::Quote, 1000.0, 5000);
    q1.side = Side::Buy;
    ctx.step_event(q1, strat);

    MarketEvent q2(100'000'000, "DEWA", EventType::Quote, 1005.0, 1000);
    q2.side = Side::Sell;
    ctx.step_event(q2, strat);

    // step 2: bar with high shark score triggering buy entry at bid 1000
    MarketEvent bar1(200'000'000, "DEWA", EventType::Bar, 1000.0, 10000);
    bar1.features = {0.80}; // high signal
    ctx.step_event(bar1, strat);

    // market trade at 1000 executes our resting bid order
    MarketEvent trade1(300'000'000, "DEWA", EventType::Trade, 1000.0, 10000);
    ctx.step_event(trade1, strat);

    auto pos = ctx.get_position("DEWA");
    REQUIRE(pos.quantity == 1000);
    REQUIRE(pos.avg_entry_price == Catch::Approx(1000.0));

    // step 3: price moves to 1025 (+2.5%) -> triggers breakeven ratchet
    MarketEvent bar2(400'000'000, "DEWA", EventType::Bar, 1025.0, 5000);
    bar2.close = 1025.0;
    ctx.step_event(bar2, strat);
    REQUIRE(strat.is_breakeven_active("DEWA"));
    REQUIRE(strat.effective_stop_price("DEWA") == Catch::Approx(1005.0));

    // step 4: price hits 1055 (+5.5% > TP1 5%) -> TP1 scale-out 50% (500 shares)
    MarketEvent bar3(500'000'000, "DEWA", EventType::Bar, 1055.0, 8000);
    bar3.close = 1055.0;
    ctx.step_event(bar3, strat);

    MarketEvent trade2(550'000'000, "DEWA", EventType::Trade, 1055.0, 10000);
    ctx.step_event(trade2, strat);

    pos = ctx.get_position("DEWA");
    REQUIRE(pos.quantity == 500); // 500 shares exited at TP1

    // step 5: price hits 1105 (+10.5% > TP2 10%) -> TP2 scale-out remainder
    MarketEvent bar4(600'000'000, "DEWA", EventType::Bar, 1105.0, 8000);
    bar4.close = 1105.0;
    ctx.step_event(bar4, strat);

    MarketEvent trade3(650'000'000, "DEWA", EventType::Trade, 1105.0, 10000);
    ctx.step_event(trade3, strat);

    pos = ctx.get_position("DEWA");
    REQUIRE(pos.quantity == 0); // fully closed
    REQUIRE(ctx.realized_balance() > 50'000'000.0); // profit locked in
}

TEST_CASE("ParameterizedStrategy: short selling lifecycle when allow_short is enabled", "[strategy]") {
    IdxEquityFeeModel fee_model;
    IdxFraksi tick_rule;

    StrategyContext ctx(50'000'000.0, 0);
    ctx.set_fee_model(&fee_model);
    ctx.set_tick_rule(&tick_rule);
    ctx.set_allow_short(true);
    ctx.register_instrument(InstrumentSpec::idx_equity("BUMI", 200.0, 270.0, 130.0));

    ParameterizedStrategyConfig cfg;
    cfg.allow_short = true;
    cfg.shark_score_entry_short = -0.50;
    cfg.take_profit_1 = 0.05;
    cfg.take_profit_2 = 0.10;
    cfg.stop_loss = 0.03;
    cfg.fixed_order_quantity = 1000;

    ParameterizedStrategy strat(cfg);
    strat.on_init(ctx);

    // quote setup
    MarketEvent q1(100'000'000, "BUMI", EventType::Quote, 200.0, 1000);
    q1.side = Side::Buy;
    ctx.step_event(q1, strat);

    MarketEvent q2(100'000'000, "BUMI", EventType::Quote, 202.0, 5000);
    q2.side = Side::Sell;
    ctx.step_event(q2, strat);

    // negative bar triggering short entry at ask 202
    MarketEvent bar1(200'000'000, "BUMI", EventType::Bar, 202.0, 10000);
    bar1.features = {-0.80}; // negative signal
    ctx.step_event(bar1, strat);

    // trade print at 202 fills short sell order
    MarketEvent trade1(300'000'000, "BUMI", EventType::Trade, 202.0, 10000);
    ctx.step_event(trade1, strat);

    auto pos = ctx.get_position("BUMI");
    REQUIRE(pos.quantity == -1000);
    REQUIRE(pos.quantity < 0);

    // price drops to 190 (-5.9% > TP1 5%) -> buy to cover 50%
    MarketEvent bar2(400'000'000, "BUMI", EventType::Bar, 190.0, 8000);
    bar2.close = 190.0;
    ctx.step_event(bar2, strat);

    MarketEvent trade2(450'000'000, "BUMI", EventType::Trade, 190.0, 10000);
    ctx.step_event(trade2, strat);

    pos = ctx.get_position("BUMI");
    REQUIRE(pos.quantity == -500);
}

TEST_CASE("ParameterizedStrategy: lot-aligned TP1, no exit spam, tick snapping, and EV Hold", "[strategy]") {
    IdxEquityFeeModel fee_model;
    IdxFraksi tick_rule;

    StrategyContext ctx(50'000'000.0, 0);
    ctx.set_fee_model(&fee_model);
    ctx.set_tick_rule(&tick_rule);
    ctx.register_instrument(InstrumentSpec::idx_equity("BBCA", 9000.0, 10800.0, 7200.0));

    ParameterizedStrategyConfig cfg;
    cfg.shark_score_entry_long = 0.50;
    cfg.take_profit_1 = 0.05;
    cfg.take_profit_2 = 0.20;
    cfg.stop_loss = 0.03;
    cfg.fixed_order_quantity = 300; // 3 lots -> half is 150, lot-aligned must be 100!
    ParameterizedStrategy strat(cfg);
    strat.on_init(ctx);

    // 1. EV Hold when negative alpha
    MarketEvent q1(100'000'000LL, "BBCA", EventType::Quote, 9000.0, 5000);
    q1.side = Side::Buy;
    ctx.step_event(q1, strat);
    MarketEvent q2(100'000'000LL, "BBCA", EventType::Quote, 9025.0, 1000);
    q2.side = Side::Sell;
    ctx.step_event(q2, strat);

    MarketEvent hold_bar(150'000'000LL, "BBCA", EventType::Bar, 9000.0, 1000);
    hold_bar.features = {0.80, -0.01}; // negative expected alpha -> EV router returns Hold
    ctx.step_event(hold_bar, strat);
    REQUIRE(ctx.portfolio().locked_cash() == Catch::Approx(0.0));

    // 2. Valid entry at off-tick bar price snaps cleanly and fills 300 shares
    MarketEvent entry_bar(200'000'000LL, "BBCA", EventType::Bar, 9012.0, 10000);
    entry_bar.features = {0.80, 0.02};
    ctx.step_event(entry_bar, strat);

    MarketEvent fill_entry(250'000'000LL, "BBCA", EventType::Trade, 9000.0, 10000);
    ctx.step_event(fill_entry, strat);
    REQUIRE(ctx.get_position("BBCA").quantity == 300);

    // 3. Repeated TP1 bars with off-tick price 9510 must snap and NOT spam duplicate exit orders
    MarketEvent tp1_a(300'000'000LL, "BBCA", EventType::Bar, 9510.0, 5000);
    tp1_a.close = 9510.0;
    ctx.step_event(tp1_a, strat);
    REQUIRE(ctx.get_position("BBCA").locked_sell_qty == 100); // lot-aligned 100 (not 150)

    MarketEvent tp1_b(350'000'000LL, "BBCA", EventType::Bar, 9510.0, 5000);
    tp1_b.close = 9510.0;
    ctx.step_event(tp1_b, strat);
    REQUIRE(ctx.get_position("BBCA").locked_sell_qty == 100); // still 100, not 200
}
