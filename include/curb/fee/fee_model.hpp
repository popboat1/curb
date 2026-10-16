#pragma once

#include <functional>
#include <algorithm>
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

    double notional() const noexcept {
        return price * static_cast<double>(quantity);
    }
};

class IFeeModel {
public:
    virtual ~IFeeModel() = default;
    virtual double calculate_fee(const Fill& fill) const = 0;
};

// flat basis points fee model (asymetric buy/sell)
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