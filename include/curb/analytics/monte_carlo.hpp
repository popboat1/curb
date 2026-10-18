#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>
#include "curb/analytics/metrics.hpp"

namespace curb {

// step-by-step equity trajectory percentile fan bands across all bootstrap paths
struct PercentileBands {
    std::vector<double> p05;
    std::vector<double> p25;
    std::vector<double> p50;
    std::vector<double> p75;
    std::vector<double> p95;
    std::vector<double> p99;
};

struct MonteCarloResult {
    size_t num_paths{0};
    size_t num_steps{0};
    std::vector<std::vector<double>> paths; // dimensions: num_paths x num_steps
    PercentileBands percentile_bands;
    std::vector<double> drawdown_distribution;
    double ruin_probability{0.0};
    double drawdown_p50{0.0};
    double drawdown_p95{0.0};
    double drawdown_p99{0.0};
};

namespace detail {

// fast deterministic splitmix64 prng for bootstrap resampling
class FastRng {
private:
    uint64_t state_;

public:
    explicit constexpr FastRng(uint64_t seed = 42) noexcept : state_(seed) {}

    constexpr uint64_t next_u64() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // unbiased bounded index in [0, bound)
    constexpr size_t next_index(size_t bound) noexcept {
        return static_cast<size_t>(next_u64() % static_cast<uint64_t>(bound));
    }
};

inline double quantile_from_sorted(std::span<const double> sorted, double q) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted.front();
    double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

} // namespace detail

inline MonteCarloResult run_monte_carlo_pnls(std::span<const double> trade_pnls,
                                             double initial_capital = 100000.0,
                                             size_t num_paths = 10000,
                                             double ruin_threshold = 0.15,
                                             uint64_t seed = 42) {
    MonteCarloResult res{};
    if (trade_pnls.empty() || num_paths == 0) return res;

    size_t n_trades = trade_pnls.size();
    size_t n_steps = n_trades + 1;
    res.num_paths = num_paths;
    res.num_steps = n_steps;
    res.paths.assign(num_paths, std::vector<double>(n_steps, initial_capital));
    res.drawdown_distribution.resize(num_paths, 0.0);

    detail::FastRng rng(seed);
    size_t ruin_count = 0;

    for (size_t p = 0; p < num_paths; ++p) {
        auto& path = res.paths[p];
        double cur_eq = initial_capital;
        double peak_eq = initial_capital;
        double max_dd_pct = 0.0;
        path[0] = cur_eq;

        for (size_t s = 1; s < n_steps; ++s) {
            size_t idx = rng.next_index(n_trades);
            cur_eq += trade_pnls[idx];
            path[s] = cur_eq;

            if (cur_eq > peak_eq) {
                peak_eq = cur_eq;
            } else if (peak_eq > 0.0) {
                double dd_pct = (peak_eq - cur_eq) / peak_eq;
                if (dd_pct > max_dd_pct) max_dd_pct = dd_pct;
            }
        }

        res.drawdown_distribution[p] = max_dd_pct;
        if (max_dd_pct >= ruin_threshold || cur_eq <= 0.0) {
            ++ruin_count;
        }
    }

    res.ruin_probability = static_cast<double>(ruin_count) / static_cast<double>(num_paths);

    // compute drawdown distribution percentiles
    std::vector<double> sorted_dd = res.drawdown_distribution;
    std::sort(sorted_dd.begin(), sorted_dd.end());
    res.drawdown_p50 = detail::quantile_from_sorted(sorted_dd, 0.50);
    res.drawdown_p95 = detail::quantile_from_sorted(sorted_dd, 0.95);
    res.drawdown_p99 = detail::quantile_from_sorted(sorted_dd, 0.99);

    // compute step-by-step trajectory fan cone bands
    res.percentile_bands.p05.resize(n_steps);
    res.percentile_bands.p25.resize(n_steps);
    res.percentile_bands.p50.resize(n_steps);
    res.percentile_bands.p75.resize(n_steps);
    res.percentile_bands.p95.resize(n_steps);
    res.percentile_bands.p99.resize(n_steps);

    std::vector<double> col_slice(num_paths);
    for (size_t s = 0; s < n_steps; ++s) {
        for (size_t p = 0; p < num_paths; ++p) {
            col_slice[p] = res.paths[p][s];
        }
        std::sort(col_slice.begin(), col_slice.end());
        res.percentile_bands.p05[s] = detail::quantile_from_sorted(col_slice, 0.05);
        res.percentile_bands.p25[s] = detail::quantile_from_sorted(col_slice, 0.25);
        res.percentile_bands.p50[s] = detail::quantile_from_sorted(col_slice, 0.50);
        res.percentile_bands.p75[s] = detail::quantile_from_sorted(col_slice, 0.75);
        res.percentile_bands.p95[s] = detail::quantile_from_sorted(col_slice, 0.95);
        res.percentile_bands.p99[s] = detail::quantile_from_sorted(col_slice, 0.99);
    }

    return res;
}

inline MonteCarloResult run_monte_carlo(std::span<const TradeRecord> trades,
                                        double initial_capital = 100000.0,
                                        size_t num_paths = 10000,
                                        double ruin_threshold = 0.15,
                                        uint64_t seed = 42) {
    std::vector<double> pnls;
    pnls.reserve(trades.size());
    for (const auto& t : trades) {
        pnls.push_back(t.pnl);
    }
    return run_monte_carlo_pnls(pnls, initial_capital, num_paths, ruin_threshold, seed);
}

} // namespace curb