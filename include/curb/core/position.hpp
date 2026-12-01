#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"

namespace curb {

// real-time per-symbol position and pnl state
struct Position {
    std::string symbol{};
    Quantity quantity{0};         // > 0 long, < 0 short, 0 flat (in scaled Quantity units)
    Quantity locked_sell_qty{0};  // shares reserved by open sell orders
    Price avg_entry_price{0.0};
    Price last_mark_price{0.0};
    double realized_pnl{0.0};     // cumulative gross realized pnl
    double total_fees{0.0};       // cumulative exchange/broker fees paid

    bool is_flat() const noexcept {
        return quantity == 0;
    }

    // shares available to sell without shorting
    Quantity available_qty() const noexcept {
        return std::max<Quantity>(0, quantity - locked_sell_qty);
    }

    // signed market value of the position (negative when short)
    double market_value(const InstrumentSpec& spec = InstrumentSpec{}) const noexcept {
        if (quantity == 0 || last_mark_price <= 0.0) return 0.0;
        return spec.notional(last_mark_price, quantity);
    }

    // mark-to-market unrealized pnl on open quantity
    double unrealized_pnl(const InstrumentSpec& spec = InstrumentSpec{}) const noexcept {
        if (quantity == 0 || last_mark_price <= 0.0) return 0.0;
        if (quantity > 0) {
            return (last_mark_price - avg_entry_price) * spec.from_qty(quantity) * spec.multiplier;
        }
        return (avg_entry_price - last_mark_price) * spec.from_qty(-quantity) * spec.multiplier;
    }

    double net_realized_pnl() const noexcept {
        return realized_pnl - total_fees;
    }
};

// portfolio manager tracking cash, locked reservations, positions, and kelly sizing
class Portfolio {
private:
    struct CashReservation {
        std::string symbol{};
        double locked_cash{0.0};
        Quantity remaining_qty{0};
    };

    struct ShareReservation {
        std::string symbol{};
        Quantity locked_qty{0};
    };

    double initial_cash_{0.0};
    double cash_{0.0};
    double locked_cash_{0.0};
    std::unordered_map<std::string, Position> positions_;
    std::unordered_map<std::string, InstrumentSpec> specs_;
    std::unordered_map<OrderId, CashReservation> order_cash_locks_;
    std::unordered_map<OrderId, ShareReservation> order_share_locks_;
    std::unordered_map<OrderId, double> order_filled_notional_;

public:
    InstrumentSpec get_spec(const std::string& symbol) const {
        auto it = specs_.find(symbol);
        if (it != specs_.end()) return it->second;
        InstrumentSpec default_spec{};
        default_spec.symbol = symbol;
        return default_spec;
    }

public:
    explicit Portfolio(double initial_cash = 0.0) noexcept
        : initial_cash_(initial_cash), cash_(initial_cash) {}

    void register_instrument(const InstrumentSpec& spec) {
        specs_[spec.symbol] = spec;
    }

    double initial_cash() const noexcept { return initial_cash_; }
    double cash() const noexcept { return cash_; }
    double locked_cash() const noexcept { return locked_cash_; }
    double available_cash() const noexcept { return std::max(0.0, cash_ - locked_cash_); }

    const Position* find_position(const std::string& symbol) const noexcept {
        auto it = positions_.find(symbol);
        return (it != positions_.end()) ? &it->second : nullptr;
    }

    Position get_position(const std::string& symbol) const {
        auto it = positions_.find(symbol);
        if (it != positions_.end()) return it->second;
        Position p{};
        p.symbol = symbol;
        return p;
    }

    const std::unordered_map<std::string, Position>& positions() const noexcept {
        return positions_;
    }

    // reserves buying power (buy) or available shares (sell) before routing an order
    bool reserve_for_order(const OrderRequest& req,
                           double estimated_fee = 0.0,
                           bool allow_short = false) {
        if (req.quantity <= 0) return false;
        InstrumentSpec spec = get_spec(req.symbol);

        if (req.side == Side::Buy) {
            if (req.price <= 0.0) return false;
            double required = spec.notional(req.price, req.quantity) + std::max(0.0, estimated_fee);
            if (required > available_cash()) return false;

            locked_cash_ += required;
            order_cash_locks_[req.order_id] = CashReservation{req.symbol, required, req.quantity};
            return true;
        } else {
            Position& pos = positions_[req.symbol];
            pos.symbol = req.symbol;
            if (!allow_short && pos.available_qty() < req.quantity) {
                return false;
            }
            if (pos.available_qty() >= req.quantity) {
                pos.locked_sell_qty += req.quantity;
                order_share_locks_[req.order_id] = ShareReservation{req.symbol, req.quantity};
            }
            return true;
        }
    }

    // releases unused cash or share reservations when an order is canceled or rejected
    void release_order_reservation(OrderId order_id) {
        auto cash_it = order_cash_locks_.find(order_id);
        if (cash_it != order_cash_locks_.end()) {
            locked_cash_ = std::max(0.0, locked_cash_ - cash_it->second.locked_cash);
            order_cash_locks_.erase(cash_it);
        }

        auto share_it = order_share_locks_.find(order_id);
        if (share_it != order_share_locks_.end()) {
            auto pos_it = positions_.find(share_it->second.symbol);
            if (pos_it != positions_.end()) {
                pos_it->second.locked_sell_qty =
                    std::max<Quantity>(0, pos_it->second.locked_sell_qty - share_it->second.locked_qty);
            }
            order_share_locks_.erase(share_it);
        }
    }

    // updates cash, average entry price, realized pnl, and reservations on fill
    double on_fill(const Fill& fill, const IFeeModel* fee_model = nullptr) {
        if (fill.quantity <= 0) return 0.0;

        InstrumentSpec spec = get_spec(fill.symbol);
        // stamp spec scale and multiplier so fee models see true economic notional
        Fill stamped = fill;
        stamped.multiplier = spec.multiplier;
        stamped.qty_scale = spec.qty_scale();

        double prior_notional = 0.0;
        if (stamped.order_id != 0) {
            auto it = order_filled_notional_.find(stamped.order_id);
            if (it != order_filled_notional_.end()) {
                prior_notional = it->second;
            }
        }
        double fee = fee_model ? fee_model->calculate_incremental_fee(stamped, prior_notional) : 0.0;
        if (stamped.order_id != 0) {
            order_filled_notional_[stamped.order_id] = prior_notional + stamped.notional();
        }
        double fill_notional = spec.notional(stamped.price, stamped.quantity);

        Position& pos = positions_[fill.symbol];
        pos.symbol = fill.symbol;
        pos.last_mark_price = fill.price;
        pos.total_fees += fee;

        if (fill.side == Side::Buy) {
            cash_ -= (fill_notional + fee);

            // release proportional locked cash if this order had a reservation
            auto lock_it = order_cash_locks_.find(fill.order_id);
            if (lock_it != order_cash_locks_.end()) {
                double release_amt = lock_it->second.locked_cash;
                if (fill.quantity < lock_it->second.remaining_qty && lock_it->second.remaining_qty > 0) {
                    release_amt = lock_it->second.locked_cash *
                        (static_cast<double>(fill.quantity) / static_cast<double>(lock_it->second.remaining_qty));
                }
                locked_cash_ = std::max(0.0, locked_cash_ - release_amt);
                lock_it->second.locked_cash = std::max(0.0, lock_it->second.locked_cash - release_amt);
                lock_it->second.remaining_qty -= fill.quantity;
                if (lock_it->second.remaining_qty <= 0) {
                    locked_cash_ = std::max(0.0, locked_cash_ - lock_it->second.locked_cash);
                    order_cash_locks_.erase(lock_it);
                }
            }

            if (pos.quantity >= 0) {
                double old_units = spec.from_qty(pos.quantity);
                double add_units = spec.from_qty(fill.quantity);
                pos.avg_entry_price = (pos.avg_entry_price * old_units + fill.price * add_units) /
                                      (old_units + add_units);
                pos.quantity += fill.quantity;
            } else {
                Quantity closed_qty = std::min<Quantity>(-pos.quantity, fill.quantity);
                pos.realized_pnl += (pos.avg_entry_price - fill.price) *
                                    spec.from_qty(closed_qty) * spec.multiplier;
                pos.quantity += fill.quantity;
                if (pos.quantity == 0) {
                    pos.avg_entry_price = 0.0;
                } else if (pos.quantity > 0) {
                    pos.avg_entry_price = fill.price;
                }
            }
        } else {
            cash_ += (fill_notional - fee);

            // release locked shares if this sell order had a reservation
            auto lock_it = order_share_locks_.find(fill.order_id);
            if (lock_it != order_share_locks_.end()) {
                Quantity released = std::min<Quantity>(lock_it->second.locked_qty, fill.quantity);
                pos.locked_sell_qty = std::max<Quantity>(0, pos.locked_sell_qty - released);
                lock_it->second.locked_qty -= released;
                if (lock_it->second.locked_qty <= 0) {
                    order_share_locks_.erase(lock_it);
                }
            }

            if (pos.quantity > 0) {
                Quantity closed_qty = std::min<Quantity>(pos.quantity, fill.quantity);
                pos.realized_pnl += (fill.price - pos.avg_entry_price) *
                                    spec.from_qty(closed_qty) * spec.multiplier;
                pos.quantity -= fill.quantity;
                if (pos.quantity == 0) {
                    pos.avg_entry_price = 0.0;
                } else if (pos.quantity < 0) {
                    pos.avg_entry_price = fill.price;
                }
            } else {
                double old_units = spec.from_qty(-pos.quantity);
                double add_units = spec.from_qty(fill.quantity);
                pos.avg_entry_price = (pos.avg_entry_price * old_units + fill.price * add_units) /
                                      (old_units + add_units);
                pos.quantity -= fill.quantity;
            }
        }
        return fee;
    }

    // updates mark price for unrealized pnl and total equity calculation
    void mark_to_market(const std::string& symbol, Price mark_price) {
        if (mark_price <= 0.0) return;
        auto it = positions_.find(symbol);
        if (it != positions_.end()) {
            it->second.last_mark_price = mark_price;
        }
    }

    double total_unrealized_pnl() const noexcept {
        double total = 0.0;
        for (const auto& [sym, pos] : positions_) {
            total += pos.unrealized_pnl(get_spec(sym));
        }
        return total;
    }

    double total_realized_pnl() const noexcept {
        double total = 0.0;
        for (const auto& [sym, pos] : positions_) {
            total += pos.realized_pnl;
        }
        return total;
    }

    double total_fees() const noexcept {
        double total = 0.0;
        for (const auto& [sym, pos] : positions_) {
            total += pos.total_fees;
        }
        return total;
    }

    double realized_balance() const noexcept { return initial_cash_ + total_realized_pnl() - total_fees(); }

    double total_equity() const noexcept {
        double eq = cash_;
        for (const auto& [sym, pos] : positions_) {
            eq += pos.market_value(get_spec(sym));
        }
        return eq;
    }

    // computes lot-aligned quantity using fractional kelly criterion: f* = p - (1-p)/b
    Quantity fractional_kelly_qty(const std::string& symbol,
                                  Price price,
                                  double win_prob,
                                  double payoff_ratio,
                                  double kelly_fraction = 0.25,
                                  double max_allocation_pct = 0.20) const noexcept {
        if (price <= 0.0 || win_prob <= 0.0 || win_prob >= 1.0 ||
            payoff_ratio <= 0.0 || kelly_fraction <= 0.0) {
            return 0;
        }

        double full_kelly = win_prob - ((1.0 - win_prob) / payoff_ratio);
        if (full_kelly <= 0.0) return 0;

        double target_pct = std::min(max_allocation_pct, full_kelly * kelly_fraction);
        double budget = std::min(available_cash(), total_equity() * target_pct);
        if (budget <= 0.0) return 0;

        InstrumentSpec spec = get_spec(symbol);
        if (spec.multiplier <= 0.0 || spec.lot_size <= 0) return 0;

        double raw_units = budget / (price * spec.multiplier);
        Quantity scaled_qty = static_cast<Quantity>(
            std::floor(raw_units * static_cast<double>(spec.qty_scale())));
        return (scaled_qty / spec.lot_size) * spec.lot_size;
    }
};

} // namespace curb