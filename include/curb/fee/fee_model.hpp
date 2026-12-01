#pragma once

#include <algorithm>
#include <functional>
#include <string>
#include "curb/core/types.hpp"

namespace curb {

struct Fill {
    Side side{Side::Buy};
    Price price{0.0};
    Quantity quantity{0};
    bool is_maker{false}; // true if passive limit order, false if taker
    OrderId order_id{0};
    std::string symbol{};
    int64_t timestamp_ns{0};
    double fee{0.0};
    double multiplier{1.0};
    Quantity qty_scale{1};

    double notional() const noexcept {
        const double scale = (qty_scale > 0) ? static_cast<double>(qty_scale) : 1.0;
        return price * (static_cast<double>(quantity) / scale) * multiplier;
    }
};

class IFeeModel {
public:
    virtual ~IFeeModel() = default;
    virtual double calculate_fee(const Fill& fill) const = 0;

    // per-order incremental fee given cumulative already-filled notional on the same order
    virtual double calculate_incremental_fee(const Fill& fill, double /*prior_order_notional*/) const {
        return calculate_fee(fill);
    }
};

// flat basis points fee model (asymmetric buy/sell)
class BpsFeeModel : public IFeeModel {
private:
    double buy_rate_;
    double sell_rate_;

public:
    explicit BpsFeeModel(double buy_bps, double sell_bps)
        : buy_rate_(buy_bps / 10000.0), sell_rate_(sell_bps / 10000.0) {}

    double calculate_fee(const Fill& fill) const override {
        double rate = (fill.side == Side::Buy) ? buy_rate_ : sell_rate_;
        return fill.notional() * rate;
    }
};

// statutory indonesian equity fee model
class IdxEquityFeeModel : public IFeeModel {
private:
    double buy_rate_;
    double sell_rate_;
    double min_ticket_fee_;

public:
    // defaults: 15.15 bps buy, 25.15 bps sell (includes 0.10% pph final tax), rp 5000 floor
    explicit IdxEquityFeeModel(double buy_rate = 0.001515,
                               double sell_rate = 0.002515,
                               double min_ticket_fee = 5000.0)
        : buy_rate_(buy_rate), sell_rate_(sell_rate), min_ticket_fee_(min_ticket_fee) {}

    double calculate_fee(const Fill& fill) const override {
        double notional = fill.notional();
        double raw_fee = notional * ((fill.side == Side::Buy) ? buy_rate_ : sell_rate_);
        return std::max(raw_fee, min_ticket_fee_);
    }

    // applies minimum ticket floor once per order rather than once per partial fill
    double calculate_incremental_fee(const Fill& fill, double prior_order_notional) const override {
        if (fill.quantity <= 0 || fill.price <= 0.0) return 0.0;
        double rate = (fill.side == Side::Buy) ? buy_rate_ : sell_rate_;
        double prior = std::max(0.0, prior_order_notional);
        double prev_fee = (prior > 0.0) ? std::max(prior * rate, min_ticket_fee_) : 0.0;
        double new_fee = std::max((prior + fill.notional()) * rate, min_ticket_fee_);
        return std::max(0.0, new_fee - prev_fee);
    }
};

// custom lambda/callable wrapper
class CustomFeeModel : public IFeeModel {
private:
    std::function<double(const Fill& fill)> fee_fn_;

public:
    explicit CustomFeeModel(std::function<double(const Fill&)> fn)
        : fee_fn_(std::move(fn)) {}

    double calculate_fee(const Fill& fill) const override {
        return fee_fn_(fill);
    }
};

} // namespace curb
