#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "curb/analytics/metrics.hpp"

using namespace curb;

TEST_CASE("Metrics: MT5 financial ratios, drawdowns, streaks, and linear regression", "[analytics][metrics]") {
    std::vector<TradeRecord> trades{
        {"BBCA", Side::Buy,  9000.0, 9200.0, 100.0,  20000.0, 25000.0, -5000.0, 60.0,  ExitReason::TakeProfit},
        {"BBCA", Side::Buy,  9200.0, 9350.0, 100.0,  15000.0, 18000.0, -2000.0, 120.0, ExitReason::TrailingStop},
        {"BBCA", Side::Buy,  9350.0, 9250.0, 100.0, -10000.0,  2000.0, -12000.0, 45.0, ExitReason::StopLoss},
        {"BBCA", Side::Sell, 9250.0, 9000.0, 100.0,  25000.0, 28000.0, -3000.0, 90.0,  ExitReason::TakeProfit},
        {"BBCA", Side::Buy,  9000.0, 8950.0, 100.0,  -5000.0,  1000.0, -6000.0, 30.0,  ExitReason::TimeExpired}
    };

    // Running equity curve starting from 100,000:
    // 100,000 -> 120,000 -> 135,000 -> 125,000 -> 150,000 -> 145,000
    std::vector<double> equity{100000.0, 120000.0, 135000.0, 125000.0, 150000.0, 145000.0};
    std::vector<double> benchmark{100000.0, 105000.0, 110000.0, 108000.0, 115000.0, 120000.0};

    auto m = calculate_performance_metrics(equity, trades, 100000.0, 252.0, 0.0, {}, benchmark);

    // 1. Net profit, gross profit/loss, profit factor, win rate, payoff ratio
    REQUIRE(m.total_trades == 5);
    REQUIRE(m.total_deals == 10);
    REQUIRE(m.total_net_profit == Catch::Approx(45000.0));
    REQUIRE(m.gross_profit == Catch::Approx(60000.0));
    REQUIRE(m.gross_loss == Catch::Approx(15000.0));
    REQUIRE(m.profit_factor == Catch::Approx(4.0));
    REQUIRE(m.win_rate == Catch::Approx(0.60));
    REQUIRE(m.avg_profit_trade == Catch::Approx(20000.0));
    REQUIRE(m.avg_loss_trade == Catch::Approx(-7500.0));
    REQUIRE(m.payoff_ratio == Catch::Approx(20000.0 / 7500.0));

    // 2. Drawdowns: peak 135,000 -> trough 125,000 is max DD of 10,000 (7.407407%)
    REQUIRE(m.equity_dd_max_val == Catch::Approx(10000.0));
    REQUIRE(m.equity_dd_max_pct == Catch::Approx(10000.0 / 135000.0));
    REQUIRE(m.recovery_factor == Catch::Approx(45000.0 / 10000.0));

    // 3. Streaks: first 2 trades are consecutive wins (+20k, +15k = +35k)
    REQUIRE(m.max_consecutive_wins_count == 2);
    REQUIRE(m.max_consecutive_wins_val == Catch::Approx(35000.0));
    REQUIRE(m.max_consecutive_losses_count == 1);
    REQUIRE(m.max_consecutive_losses_val == Catch::Approx(10000.0));

    // 4. Exit attribution
    REQUIRE(m.tp_trades_count == 2);
    REQUIRE(m.sl_trades_count == 1);
    REQUIRE(m.trail_trades_count == 1);
    REQUIRE(m.time_expired_trades_count == 1);

    // 5. Ratios, regression, MFE/MAE correlation, and benchmark comparison
    REQUIRE(m.sharpe_ratio > 0.0);
    REQUIRE(m.sortino_ratio > 0.0);
    REQUIRE(m.lr_correlation == Catch::Approx(0.8918344695));
    REQUIRE(m.correlation_profit_mfe > 0.90);
    REQUIRE(m.avg_holding_time == Catch::Approx(69.0));
    REQUIRE(m.buy_and_hold_return == Catch::Approx(0.20));
}

TEST_CASE("Metrics: Sortino N denominator, zero-downside ceiling, and daily resampling", "[analytics][metrics]") {
    // 1. Sortino divides downside variance by total N (4), not downside_cnt (1)
    std::vector<double> eq{100.0, 110.0, 121.0, 108.9, 119.79}; // returns: +0.10, +0.10, -0.10, +0.10
    auto m = calculate_performance_metrics(eq, {}, 100.0, 252.0);
    // mean = 0.05, downside_sq = 0.01 -> downside_std = sqrt(0.01 / 4) = 0.05 -> ratio = 1 * sqrt(252)
    REQUIRE(m.sortino_ratio == Catch::Approx(std::sqrt(252.0)).margin(1e-6));

    // 2. Zero downside returns -> Sortino hits 50.0 ceiling rather than equaling Sharpe
    std::vector<double> up_only{100.0, 105.0, 115.0, 120.0};
    auto m_up = calculate_performance_metrics(up_only, {}, 100.0, 252.0);
    REQUIRE(m_up.sortino_ratio == Catch::Approx(50.0));
    REQUIRE(m_up.sortino_ratio > m_up.sharpe_ratio);

    // 3. Multi-day tick equity curve resamples to daily closes for Sharpe/CAGR
    constexpr int64_t kDay = 86'400'000'000'000LL;
    std::vector<Timestamp> ts{
        100 * kDay + 1, 100 * kDay + 2, 100 * kDay + 3,
        101 * kDay + 1, 101 * kDay + 2, 101 * kDay + 3,
        102 * kDay + 1, 102 * kDay + 2, 102 * kDay + 3
    };
    std::vector<double> multi_eq{100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0};
    auto m_daily = calculate_performance_metrics(multi_eq, {}, 100.0, 252.0, 0.0, {}, {}, ts);
    // Exact daily closes: 100 -> 102 -> 105 -> 108 (3 daily periods, not 8 intraday steps)
    auto m_ref = calculate_performance_metrics(
        std::vector<double>{100.0, 102.0, 105.0, 108.0}, {}, 100.0, 252.0);
    REQUIRE(m_daily.cagr == Catch::Approx(m_ref.cagr));
    REQUIRE(m_daily.sharpe_ratio == Catch::Approx(m_ref.sharpe_ratio));
    REQUIRE(m_daily.sortino_ratio == Catch::Approx(m_ref.sortino_ratio));
}