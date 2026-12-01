#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <vector>
#include "curb/core/types.hpp"

namespace curb {

enum class ExitReason : uint8_t {
    Signal = 0,
    TakeProfit = 1,
    StopLoss = 2,
    TrailingStop = 3,
    TimeExpired = 4
};

// closed round-trip trade record for statistical aggregation
struct TradeRecord {
    std::string symbol{};
    Side side{Side::Buy}; // Buy = long trade, Sell = short trade
    Price entry_price{0.0};
    Price exit_price{0.0};
    double size{0.0};
    double pnl{0.0};
    double mfe{0.0};
    double mae{0.0};
    double holding_seconds{0.0};
    ExitReason exit_reason{ExitReason::Signal};
    double multiplier{1.0};
};

// standardized mt5 performance and risk metrics matching backtest/metrics.py
struct PerformanceMetrics {
    // 1. general testing info
    int bars{0};
    int ticks{0};
    int symbols_count{1};
    double initial_deposit{100000.0};
    double withdrawal{0.0};
    double total_net_profit{0.0};
    double gross_profit{0.0};
    double gross_loss{0.0};

    // 2. drawdown metrics (balance & equity)
    double balance_dd_abs{0.0};
    double balance_dd_max_val{0.0};
    double balance_dd_max_pct{0.0};
    double balance_dd_rel_pct{0.0};
    double balance_dd_rel_val{0.0};
    double equity_dd_abs{0.0};
    double equity_dd_max_val{0.0};
    double equity_dd_max_pct{0.0};
    double equity_dd_rel_pct{0.0};
    double equity_dd_rel_val{0.0};

    // 3. ratios & risk/reward
    double profit_factor{0.0};
    double recovery_factor{0.0};
    double ahpr{0.0};
    double ghpr{0.0};
    double expected_payoff{0.0};
    double sharpe_ratio{0.0};
    double sortino_ratio{0.0};
    double calmar_ratio{0.0};
    double lr_correlation{0.0};
    double lr_std_error{0.0};
    double margin_level{100.0};
    double z_score{0.0};
    double ontester_result{0.0};

    // 4. trade breakdown
    int total_trades{0};
    int total_deals{0};
    int short_trades_count{0};
    double short_trades_won_pct{0.0};
    int long_trades_count{0};
    double long_trades_won_pct{0.0};
    int profit_trades_count{0};
    double profit_trades_pct{0.0};
    int loss_trades_count{0};
    double loss_trades_pct{0.0};
    double largest_profit_trade{0.0};
    double largest_loss_trade{0.0};
    double avg_profit_trade{0.0};
    double avg_loss_trade{0.0};

    // bracket exit attribution
    int tp_trades_count{0};
    int sl_trades_count{0};
    int trail_trades_count{0};
    int time_expired_trades_count{0};
    int signal_trades_count{0};
    double payoff_ratio{0.0};

    // 5. streak analysis
    int max_consecutive_wins_count{0};
    double max_consecutive_wins_val{0.0};
    int max_consecutive_losses_count{0};
    double max_consecutive_losses_val{0.0};
    double max_consecutive_profit_val{0.0};
    int max_consecutive_profit_count{0};
    double max_consecutive_loss_val{0.0};
    int max_consecutive_loss_count{0};
    double avg_consecutive_wins{0.0};
    double avg_consecutive_losses{0.0};

    // 6. excursion & holding
    double correlation_profit_mfe{0.0};
    double correlation_profit_mae{0.0};
    double correlation_mfe_mae{0.0};
    double min_holding_time{0.0};
    double max_holding_time{0.0};
    double avg_holding_time{0.0};

    // 7. benchmark comparison
    double buy_and_hold_return{0.0};
    double buy_and_hold_cagr{0.0};
    double buy_and_hold_max_dd_pct{0.0};
    double buy_and_hold_sharpe{0.0};
    double alpha_vs_benchmark{0.0};
    double beta_vs_benchmark{1.0};
    double correlation_vs_benchmark{0.0};

    // 8. legacy compatibility fields
    double total_return{0.0};
    double cagr{0.0};
    double max_drawdown{0.0};
    double max_drawdown_duration{0.0};
    double win_rate{0.0};
    int winning_trades{0};
    int losing_trades{0};
    double avg_trade_pnl{0.0};
    double avg_trade_return_bps{0.0};
    double turnover{0.0};
};

namespace detail {

// computes (dd_abs, dd_max_val, dd_max_pct, dd_rel_pct, dd_rel_val)
inline std::tuple<double, double, double, double, double>
calculate_drawdowns(std::span<const double> curve, double initial_deposit) noexcept {
    if (curve.empty()) return {0.0, 0.0, 0.0, 0.0, 0.0};

    double min_val = *std::min_element(curve.begin(), curve.end());
    double dd_abs = std::max(0.0, initial_deposit - min_val);

    double cummax = curve[0];
    double dd_max_val = 0.0;
    double peak_at_max = curve[0];
    double dd_rel_pct = 0.0;
    double dd_rel_val = 0.0;

    for (double v : curve) {
        if (v > cummax) cummax = v;
        double dd_val = cummax - v;
        double dd_pct = (cummax > 0.0) ? (dd_val / std::max(cummax, 1e-12)) : 0.0;

        if (dd_val > dd_max_val) {
            dd_max_val = dd_val;
            peak_at_max = cummax;
        }
        if (dd_pct > dd_rel_pct) {
            dd_rel_pct = dd_pct;
            dd_rel_val = dd_val;
        }
    }

    double dd_max_pct = (peak_at_max > 0.0) ? (dd_max_val / peak_at_max) : 0.0;
    return {dd_abs, dd_max_val, dd_max_pct, dd_rel_pct, dd_rel_val};
}

// computes pearson correlation between two 1d spans
inline double calculate_pearson(std::span<const double> x, std::span<const double> y) noexcept {
    size_t n = x.size();
    if (n < 2 || y.size() != n) return 0.0;

    double mean_x = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(n);
    double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(n);

    double cov = 0.0;
    double var_x = 0.0;
    double var_y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mean_x;
        double dy = y[i] - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    if (var_x <= 1e-24 || var_y <= 1e-24) return 0.0;
    double r = cov / std::sqrt(var_x * var_y);
    if (!std::isfinite(r)) return 0.0;
    return std::clamp(r, -1.0, 1.0);
}

// computes linear regression correlation and residual standard error against time index [0..n-1]
inline std::pair<double, double> calculate_linear_regression(std::span<const double> curve) noexcept {
    size_t n = curve.size();
    if (n < 2) return {0.0, 0.0};

    double mean_x = static_cast<double>(n - 1) * 0.5;
    double mean_y = std::accumulate(curve.begin(), curve.end(), 0.0) / static_cast<double>(n);

    double sxy = 0.0;
    double sxx = 0.0;
    double syy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = static_cast<double>(i) - mean_x;
        double dy = curve[i] - mean_y;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }

    if (sxx <= 1e-24 || syy <= 1e-24) return {0.0, 0.0};

    double r = std::clamp(sxy / std::sqrt(sxx * syy), -1.0, 1.0);
    double slope = sxy / sxx;
    double intercept = mean_y - slope * mean_x;

    double lr_std_err = 0.0;
    if (n > 2) {
        double sse = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double pred = slope * static_cast<double>(i) + intercept;
            double res = curve[i] - pred;
            sse += res * res;
        }
        lr_std_err = std::sqrt(sse / static_cast<double>(n - 2));
    }

    return {r, lr_std_err};
}

// computes wald-wolfowitz series runs test z-score
inline double calculate_z_score(std::span<const double> pnls) noexcept {
    std::vector<int> signs;
    signs.reserve(pnls.size());
    int w = 0;
    int l = 0;
    for (double p : pnls) {
        if (p > 0.0) {
            signs.push_back(1);
            ++w;
        } else if (p < 0.0) {
            signs.push_back(-1);
            ++l;
        }
    }

    int n = static_cast<int>(signs.size());
    if (n <= 1 || w == 0 || l == 0) return 0.0;

    int r = 1;
    for (int i = 1; i < n; ++i) {
        if (signs[i] != signs[i - 1]) ++r;
    }

    double two_wl = 2.0 * static_cast<double>(w) * static_cast<double>(l);
    double var_num = two_wl * (two_wl - static_cast<double>(n));
    if (var_num <= 0.0 || (n - 1) <= 0) return 0.0;

    double denom = std::sqrt(var_num / static_cast<double>(n - 1));
    if (denom < 1e-12) return 0.0;

    double num = (static_cast<double>(n) * (static_cast<double>(r) - 0.5)) - two_wl;
    return num / denom;
}

} // namespace detail

inline PerformanceMetrics calculate_performance_metrics(
    std::span<const double> equity_curve,
    std::span<const TradeRecord> trades,
    double initial_capital = 100000.0,
    double periods_per_year = 252.0,
    double risk_free_rate = 0.0,
    std::span<const double> balance_curve = {},
    std::span<const double> benchmark_equity = {},
    std::span<const Timestamp> timestamps = {}) {

    PerformanceMetrics m{};
    double deposit = (initial_capital > 0.0)
                         ? initial_capital
                         : (!equity_curve.empty() ? equity_curve.front() : 100000.0);
    m.initial_deposit = deposit;

    // build balance curve from trades if not explicitly provided
    std::vector<double> constructed_bal;
    std::span<const double> bal = balance_curve;
    if (bal.empty()) {
        if (!trades.empty()) {
            constructed_bal.reserve(trades.size() + 1);
            double cur = deposit;
            constructed_bal.push_back(cur);
            for (const auto& t : trades) {
                cur += t.pnl;
                constructed_bal.push_back(cur);
            }
            bal = constructed_bal;
        } else if (!equity_curve.empty()) {
            bal = equity_curve;
        } else {
            constructed_bal.push_back(deposit);
            bal = constructed_bal;
        }
    }

    std::span<const double> eq = (equity_curve.size() > 1) ? equity_curve : bal;
    m.bars = static_cast<int>(eq.size());
    m.ticks = m.bars;

    // 1. equity curve returns, drawdowns, sharpe, sortino, calmar
    std::vector<double> eq_returns;
    if (eq.size() > 1) {
        double start_val = eq.front();
        double end_val = eq.back();
        double total_ret = (start_val > 0.0) ? ((end_val - start_val) / start_val) : 0.0;

        // resample multi-day high-frequency equity to daily closes so sharpe/cagr are not inflated
        std::vector<double> daily_series;
        std::span<const double> return_series = eq;
        bool use_daily_series = false;
        double years = 0.0;

        if (timestamps.size() == eq.size() && timestamps.back() > timestamps.front()) {
            constexpr int64_t kNsPerDay = 86'400'000'000'000LL;
            std::vector<double> day_closes;
            int64_t cur_day = timestamps.front() / kNsPerDay;
            double cur_close = eq.front();
            for (size_t i = 1; i < eq.size(); ++i) {
                int64_t d = timestamps[i] / kNsPerDay;
                if (d != cur_day) {
                    day_closes.push_back(cur_close);
                    cur_day = d;
                }
                cur_close = eq[i];
            }
            day_closes.push_back(cur_close);

            if (day_closes.size() >= 2) {
                daily_series.reserve(day_closes.size() + 1);
                if (deposit > 0.0) {
                    daily_series.push_back(deposit);
                }
                for (double dc : day_closes) {
                    daily_series.push_back(dc);
                }
                if (daily_series.size() > 1) {
                    return_series = daily_series;
                    use_daily_series = true;
                }
            } else {
                double elapsed_sec = static_cast<double>(timestamps.back() - timestamps.front()) / 1e9;
                years = elapsed_sec / (86400.0 * 365.25);
            }
        }

        eq_returns.reserve(return_series.size() - 1);
        for (size_t i = 1; i < return_series.size(); ++i) {
            double denom = (std::abs(return_series[i - 1]) < 1e-12) ? 1e-12 : return_series[i - 1];
            eq_returns.push_back((return_series[i] - return_series[i - 1]) / denom);
        }

        if (use_daily_series || timestamps.size() != eq.size() || timestamps.back() <= timestamps.front()) {
            years = static_cast<double>(eq_returns.size()) / std::max(periods_per_year, 1.0);
        }

        double cagr = total_ret;
        if (years >= (1.0 / 365.25) && start_val > 0.0 && end_val > 0.0) {
            double raw_cagr = std::pow(end_val / start_val, 1.0 / years) - 1.0;
            if (std::isfinite(raw_cagr)) {
                cagr = std::clamp(raw_cagr, -1.0, 1000.0);
            }
        }

        auto [eq_dd_abs, eq_dd_max_val, eq_dd_max_pct, eq_dd_rel_pct, eq_dd_rel_val] =
            detail::calculate_drawdowns(eq, deposit);

        // max drawdown duration in steps
        double cummax = eq[0];
        int max_dd_dur = 0;
        int cur_dd_dur = 0;
        for (double v : eq) {
            if (v > cummax) cummax = v;
            double dd = (cummax > 0.0) ? ((cummax - v) / cummax) : 0.0;
            if (dd > 1e-8) {
                ++cur_dd_dur;
                if (cur_dd_dur > max_dd_dur) max_dd_dur = cur_dd_dur;
            } else {
                cur_dd_dur = 0;
            }
        }

        // sharpe & sortino
        double sharpe = 0.0;
        double sortino = 0.0;
        if (eq_returns.size() > 1) {
            double rf_per_period = risk_free_rate / std::max(periods_per_year, 1.0);
            double sum_excess = 0.0;
            for (double r : eq_returns) sum_excess += (r - rf_per_period);
            double mean_excess = sum_excess / static_cast<double>(eq_returns.size());

            double mean_r = std::accumulate(eq_returns.begin(), eq_returns.end(), 0.0) /
                            static_cast<double>(eq_returns.size());
            double sq_diff = 0.0;
            double downside_sq = 0.0;
            size_t downside_cnt = 0;
            for (double r : eq_returns) {
                double d = r - mean_r;
                sq_diff += d * d;
                double ex = r - rf_per_period;
                if (ex < 0.0) {
                    downside_sq += ex * ex;
                    ++downside_cnt;
                }
            }
            double std_r = std::sqrt(sq_diff / static_cast<double>(eq_returns.size() - 1));
            double scale = std::sqrt(std::max(periods_per_year, 1.0));

            if (std_r > 1e-12) {
                sharpe = std::clamp((mean_excess / std_r) * scale, -50.0, 50.0);
            }
            if (downside_cnt > 0) {
                // standard semi-deviation divides across all N observations, not just downside_cnt
                double downside_std = std::sqrt(downside_sq / static_cast<double>(eq_returns.size()));
                if (downside_std > 1e-12) {
                    sortino = std::clamp((mean_excess / downside_std) * scale, -50.0, 50.0);
                }
            } else if (mean_excess > 0.0) {
                sortino = 50.0;
            }
        }

        double calmar = (eq_dd_max_pct > 1e-6)
                            ? std::clamp(cagr / eq_dd_max_pct, -100.0, 100.0)
                            : 0.0;

        m.total_return = total_ret;
        m.cagr = cagr;
        m.sharpe_ratio = sharpe;
        m.sortino_ratio = sortino;
        m.calmar_ratio = calmar;
        m.max_drawdown = eq_dd_max_pct;
        m.max_drawdown_duration = static_cast<double>(max_dd_dur);
        m.equity_dd_abs = eq_dd_abs;
        m.equity_dd_max_val = eq_dd_max_val;
        m.equity_dd_max_pct = eq_dd_max_pct;
        m.equity_dd_rel_pct = eq_dd_rel_pct;
        m.equity_dd_rel_val = eq_dd_rel_val;

        // benchmark comparison if provided
        if (benchmark_equity.size() > 1) {
            double bnh_start = benchmark_equity.front();
            double bnh_end = benchmark_equity.back();
            m.buy_and_hold_return = (bnh_start > 0.0) ? ((bnh_end - bnh_start) / bnh_start) : 0.0;

            auto [b_abs, b_max_v, b_max_pct, b_rel_pct, b_rel_v] =
                detail::calculate_drawdowns(benchmark_equity, bnh_start);
            m.buy_and_hold_max_dd_pct = b_max_pct;

            std::vector<double> bnh_ret;
            bnh_ret.reserve(benchmark_equity.size() - 1);
            for (size_t i = 1; i < benchmark_equity.size(); ++i) {
                double denom = (std::abs(benchmark_equity[i - 1]) < 1e-12) ? 1e-12 : benchmark_equity[i - 1];
                bnh_ret.push_back((benchmark_equity[i] - benchmark_equity[i - 1]) / denom);
            }

            size_t n_align = std::min(eq_returns.size(), bnh_ret.size());
            if (n_align > 1) {
                std::span<const double> r_s(eq_returns.data(), n_align);
                std::span<const double> r_b(bnh_ret.data(), n_align);
                m.correlation_vs_benchmark = detail::calculate_pearson(r_s, r_b);

                double mean_s = std::accumulate(r_s.begin(), r_s.end(), 0.0) / static_cast<double>(n_align);
                double mean_b = std::accumulate(r_b.begin(), r_b.end(), 0.0) / static_cast<double>(n_align);
                double cov_sb = 0.0;
                double var_b = 0.0;
                for (size_t i = 0; i < n_align; ++i) {
                    cov_sb += (r_s[i] - mean_s) * (r_b[i] - mean_b);
                    var_b += (r_b[i] - mean_b) * (r_b[i] - mean_b);
                }
                m.beta_vs_benchmark = (var_b > 1e-12) ? (cov_sb / var_b) : 1.0;
                m.alpha_vs_benchmark = m.total_return - m.beta_vs_benchmark * m.buy_and_hold_return;
            }
        }
    }

    // 2. balance curve drawdowns & linear regression
    if (!bal.empty()) {
        auto [b_abs, b_max_v, b_max_pct, b_rel_pct, b_rel_v] =
            detail::calculate_drawdowns(bal, deposit);
        m.balance_dd_abs = b_abs;
        m.balance_dd_max_val = b_max_v;
        m.balance_dd_max_pct = b_max_pct;
        m.balance_dd_rel_pct = b_rel_pct;
        m.balance_dd_rel_val = b_rel_v;

        std::span<const double> curve_for_lr = (bal.size() > 1) ? bal : eq;
        auto [lr_corr, lr_err] = detail::calculate_linear_regression(curve_for_lr);
        m.lr_correlation = lr_corr;
        m.lr_std_error = lr_err;
    }

    // 3. trade breakdown & streaks
    if (trades.empty()) return m;

    int n_trades = static_cast<int>(trades.size());
    m.total_trades = n_trades;
    m.total_deals = n_trades * 2;

    std::vector<double> pnls;
    std::vector<double> trade_returns;
    std::vector<double> mfes;
    std::vector<double> maes;
    std::vector<double> holdings;
    pnls.reserve(trades.size());
    trade_returns.reserve(trades.size());
    mfes.reserve(trades.size());
    maes.reserve(trades.size());
    holdings.reserve(trades.size());

    double cur_running_bal = deposit;
    double total_notional = 0.0;
    int short_wins = 0;
    int long_wins = 0;

    for (const auto& t : trades) {
        pnls.push_back(t.pnl);
        mfes.push_back(t.mfe);
        maes.push_back(t.mae);
        holdings.push_back(t.holding_seconds);

        total_notional += std::abs(t.size * t.entry_price * t.multiplier);
        double base = (cur_running_bal > 0.0) ? cur_running_bal : deposit;
        if (base > 0.0) {
            trade_returns.push_back(t.pnl / base);
        }
        cur_running_bal += t.pnl;

        if (t.side == Side::Sell) {
            ++m.short_trades_count;
            if (t.pnl > 0.0) ++short_wins;
        } else {
            ++m.long_trades_count;
            if (t.pnl > 0.0) ++long_wins;
        }

        if (t.pnl > 0.0) {
            m.gross_profit += t.pnl;
            ++m.winning_trades;
            if (t.pnl > m.largest_profit_trade) m.largest_profit_trade = t.pnl;
        } else if (t.pnl < 0.0) {
            m.gross_loss += std::abs(t.pnl);
            ++m.losing_trades;
            if (m.losing_trades == 1 || t.pnl < m.largest_loss_trade) {
                m.largest_loss_trade = t.pnl;
            }
        }

        switch (t.exit_reason) {
            case ExitReason::TakeProfit: ++m.tp_trades_count; break;
            case ExitReason::StopLoss: ++m.sl_trades_count; break;
            case ExitReason::TrailingStop: ++m.trail_trades_count; break;
            case ExitReason::TimeExpired: ++m.time_expired_trades_count; break;
            case ExitReason::Signal: ++m.signal_trades_count; break;
        }
    }

    m.total_net_profit = m.gross_profit - m.gross_loss;
    m.profit_factor = (m.gross_loss > 1e-12)
                          ? (m.gross_profit / m.gross_loss)
                          : (m.gross_profit > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);

    m.profit_trades_count = m.winning_trades;
    m.loss_trades_count = m.losing_trades;
    m.win_rate = static_cast<double>(m.winning_trades) / static_cast<double>(n_trades);
    m.profit_trades_pct = m.win_rate;
    m.loss_trades_pct = static_cast<double>(m.losing_trades) / static_cast<double>(n_trades);

    m.short_trades_won_pct = (m.short_trades_count > 0)
                                 ? (static_cast<double>(short_wins) / static_cast<double>(m.short_trades_count))
                                 : 0.0;
    m.long_trades_won_pct = (m.long_trades_count > 0)
                                ? (static_cast<double>(long_wins) / static_cast<double>(m.long_trades_count))
                                : 0.0;

    m.avg_profit_trade = (m.winning_trades > 0)
                             ? (m.gross_profit / static_cast<double>(m.winning_trades))
                             : 0.0;
    m.avg_loss_trade = (m.losing_trades > 0)
                           ? (-m.gross_loss / static_cast<double>(m.losing_trades))
                           : 0.0;
    m.avg_trade_pnl = m.total_net_profit / static_cast<double>(n_trades);
    m.expected_payoff = m.avg_trade_pnl;
    m.payoff_ratio = (std::abs(m.avg_loss_trade) > 1e-12)
                         ? (m.avg_profit_trade / std::abs(m.avg_loss_trade))
                         : (m.avg_profit_trade > 0.0 ? m.avg_profit_trade : 0.0);

    double max_eq_dd = std::max(m.equity_dd_max_val, 1e-6);
    m.recovery_factor = m.total_net_profit / max_eq_dd;
    m.turnover = (deposit > 0.0) ? (total_notional / deposit) : 0.0;

    if (!trade_returns.empty()) {
        double sum_r = std::accumulate(trade_returns.begin(), trade_returns.end(), 0.0);
        m.ahpr = sum_r / static_cast<double>(trade_returns.size());
        m.avg_trade_return_bps = m.ahpr * 10000.0;

        double sum_log = 0.0;
        for (double r : trade_returns) {
            sum_log += std::log(std::max(1e-12, 1.0 + r));
        }
        m.ghpr = std::exp(sum_log / static_cast<double>(trade_returns.size())) - 1.0;
    }

    m.z_score = detail::calculate_z_score(pnls);
    double dd_penalty = std::max(0.0, 1.0 - std::min(1.0, m.equity_dd_max_pct));
    m.ontester_result = m.sharpe_ratio * std::sqrt(static_cast<double>(n_trades)) * dd_penalty;

    // 4. streak analysis
    std::vector<std::pair<int, double>> win_streaks;
    std::vector<std::pair<int, double>> loss_streaks;
    int cur_type = 0;
    int cur_cnt = 0;
    double cur_sum = 0.0;

    for (double p : pnls) {
        if (p > 0.0) {
            if (cur_type == 1) {
                ++cur_cnt;
                cur_sum += p;
            } else {
                if (cur_type == -1 && cur_cnt > 0) loss_streaks.emplace_back(cur_cnt, std::abs(cur_sum));
                cur_type = 1;
                cur_cnt = 1;
                cur_sum = p;
            }
        } else if (p < 0.0) {
            if (cur_type == -1) {
                ++cur_cnt;
                cur_sum += p;
            } else {
                if (cur_type == 1 && cur_cnt > 0) win_streaks.emplace_back(cur_cnt, cur_sum);
                cur_type = -1;
                cur_cnt = 1;
                cur_sum = p;
            }
        } else {
            if (cur_type == 1 && cur_cnt > 0) win_streaks.emplace_back(cur_cnt, cur_sum);
            else if (cur_type == -1 && cur_cnt > 0) loss_streaks.emplace_back(cur_cnt, std::abs(cur_sum));
            cur_type = 0;
            cur_cnt = 0;
            cur_sum = 0.0;
        }
    }
    if (cur_type == 1 && cur_cnt > 0) win_streaks.emplace_back(cur_cnt, cur_sum);
    else if (cur_type == -1 && cur_cnt > 0) loss_streaks.emplace_back(cur_cnt, std::abs(cur_sum));

    if (!win_streaks.empty()) {
        auto longest = *std::max_element(win_streaks.begin(), win_streaks.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
            });
        m.max_consecutive_wins_count = longest.first;
        m.max_consecutive_wins_val = longest.second;

        auto highest = *std::max_element(win_streaks.begin(), win_streaks.end(),
            [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
            });
        m.max_consecutive_profit_val = highest.second;
        m.max_consecutive_profit_count = highest.first;

        double total_w_cnt = 0.0;
        for (const auto& s : win_streaks) total_w_cnt += static_cast<double>(s.first);
        m.avg_consecutive_wins = total_w_cnt / static_cast<double>(win_streaks.size());
    }

    if (!loss_streaks.empty()) {
        auto longest = *std::max_element(loss_streaks.begin(), loss_streaks.end(),
            [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
            });
        m.max_consecutive_losses_count = longest.first;
        m.max_consecutive_losses_val = longest.second;

        auto highest = *std::max_element(loss_streaks.begin(), loss_streaks.end(),
            [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
            });
        m.max_consecutive_loss_val = highest.second;
        m.max_consecutive_loss_count = highest.first;

        double total_l_cnt = 0.0;
        for (const auto& s : loss_streaks) total_l_cnt += static_cast<double>(s.first);
        m.avg_consecutive_losses = total_l_cnt / static_cast<double>(loss_streaks.size());
    }

    // 5. excursions & holding times
    m.correlation_profit_mfe = detail::calculate_pearson(pnls, mfes);
    m.correlation_profit_mae = detail::calculate_pearson(pnls, maes);
    m.correlation_mfe_mae = detail::calculate_pearson(mfes, maes);

    if (!holdings.empty()) {
        m.min_holding_time = *std::min_element(holdings.begin(), holdings.end());
        m.max_holding_time = *std::max_element(holdings.begin(), holdings.end());
        m.avg_holding_time = std::accumulate(holdings.begin(), holdings.end(), 0.0) /
                             static_cast<double>(holdings.size());
    }

    return m;
}

} // namespace curb