#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <stdexcept>
#include "curb/analytics/monte_carlo.hpp"
#include "curb/analytics/wfo.hpp"

using namespace curb;

TEST_CASE("MonteCarlo: 10,000 bootstrap paths, fan bands, and ruin probability", "[analytics][montecarlo]") {
    std::vector<TradeRecord> trades{
        {"BBCA", Side::Buy, 9000.0, 9200.0, 100.0,  5000.0, 6000.0, -1000.0, 60.0, ExitReason::TakeProfit},
        {"BBCA", Side::Buy, 9100.0, 9300.0, 100.0,  6000.0, 7000.0, -1000.0, 60.0, ExitReason::TakeProfit},
        {"BBCA", Side::Buy, 9200.0, 9000.0, 100.0, -8000.0, 1000.0, -9000.0, 60.0, ExitReason::StopLoss},
        {"BBCA", Side::Buy, 9000.0, 9250.0, 100.0,  7000.0, 8000.0, -1000.0, 60.0, ExitReason::TakeProfit},
        {"BBCA", Side::Buy, 9150.0, 8950.0, 100.0, -6000.0, 1000.0, -7000.0, 60.0, ExitReason::StopLoss}
    };

    auto mc = run_monte_carlo(trades, 100000.0, 10000, 0.15, 12345ULL);

    // 1. Verify 2D path matrix dimensions (10,000 x 6 steps)
    REQUIRE(mc.num_paths == 10000);
    REQUIRE(mc.num_steps == 6);
    REQUIRE(mc.paths.size() == 10000);
    REQUIRE(mc.paths[0].size() == 6);

    // 2. Verify percentile fan cone ordering at final step (p05 <= p25 <= p50 <= p75 <= p95 <= p99)
    size_t last = mc.num_steps - 1;
    REQUIRE(mc.percentile_bands.p05[0] == Catch::Approx(100000.0));
    REQUIRE(mc.percentile_bands.p05[last] <= mc.percentile_bands.p25[last]);
    REQUIRE(mc.percentile_bands.p25[last] <= mc.percentile_bands.p50[last]);
    REQUIRE(mc.percentile_bands.p50[last] <= mc.percentile_bands.p75[last]);
    REQUIRE(mc.percentile_bands.p75[last] <= mc.percentile_bands.p95[last]);
    REQUIRE(mc.percentile_bands.p95[last] <= mc.percentile_bands.p99[last]);

    // 3. Verify drawdown percentiles and ruin probability bounds
    REQUIRE(mc.drawdown_p50 <= mc.drawdown_p95);
    REQUIRE(mc.drawdown_p95 <= mc.drawdown_p99);
    REQUIRE(mc.ruin_probability >= 0.0);
    REQUIRE(mc.ruin_probability <= 1.0);
}

TEST_CASE("WFO: Rolling/anchored fold generation and multi-threaded parallel_map", "[analytics][wfo]") {
    auto rolling = generate_wfo_folds(1000, 400, 200, 200, false);
    REQUIRE(rolling.size() == 3);
    REQUIRE(rolling[0].train_start == 0);
    REQUIRE(rolling[0].train_end == 400);
    REQUIRE(rolling[0].test_start == 400);
    REQUIRE(rolling[0].test_end == 600);
    REQUIRE(rolling[1].train_start == 200);
    REQUIRE(rolling[2].train_start == 400);
    REQUIRE(rolling[2].test_end == 1000);

    auto anchored = generate_wfo_folds(1000, 400, 200, 200, true);
    REQUIRE(anchored.size() == 3);
    REQUIRE(anchored[2].train_start == 0);
    REQUIRE(anchored[2].train_end == 800);

    // Parallel execution across std::jthread pool
    std::vector<int> grid(64);
    for (int i = 0; i < 64; ++i) grid[i] = i + 1;

    auto squares = parallel_map<int>(grid, [](int x, size_t) { return x * x; }, 4);
    REQUIRE(squares.size() == 64);
    for (int i = 0; i < 64; ++i) {
        REQUIRE(squares[i] == (i + 1) * (i + 1));
    }

    // Purge + embargo gaps
    auto purged = generate_wfo_folds(100, 40, 20, 0, false, 5, 5);
    REQUIRE(purged.size() == 2);
    REQUIRE(purged[0].train_end == 40);
    REQUIRE(purged[0].test_start == 45);
    REQUIRE(purged[0].test_end == 65);
    REQUIRE(purged[1].train_start == 25);
    REQUIRE(purged[1].test_end == 90);

    // Worker exceptions propagate cleanly to caller thread
    std::vector<int> small{1, 2, 3, 4};
    REQUIRE_THROWS_AS(
        parallel_map<int>(small, [](int x, size_t) -> int {
            if (x == 3) throw std::runtime_error("boom");
            return x;
        }, 2),
        std::runtime_error);
}