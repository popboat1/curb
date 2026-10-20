#pragma once

#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/sim/fifo_queue.hpp"

namespace curb {

// fixed simulated order slot allocated in contiguous cache lines
struct SimulatedOrderSlot {
    OrderId order_id{0};
    uint16_t symbol_id{0};
    Side side{Side::Buy};
    Price price{0.0};
    Quantity quantity{0};
    Quantity filled_quantity{0};
    Quantity queue_ahead{0};
    OrderStatus status{OrderStatus::Open};
    int64_t submit_time_ns{0};
    bool is_active{false};

    [[nodiscard]] Quantity remaining_quantity() const noexcept {
        return quantity - filled_quantity;
    }

    [[nodiscard]] bool is_complete() const noexcept {
        return status == OrderStatus::Filled ||
               status == OrderStatus::Canceled ||
               status == OrderStatus::Rejected;
    }
};

// data-oriented fifo queue matcher with fixed slot pool and bayesian queue depletion
class FastFifoQueueMatcher {
public:
    static constexpr size_t MAX_ACTIVE_ORDERS = 256;

private:
    std::array<SimulatedOrderSlot, MAX_ACTIVE_ORDERS> slots_{};
    SweepPolicy sweep_policy_{SweepPolicy::Optimistic};

    // find slot for new order submission
    SimulatedOrderSlot* allocate_slot() noexcept {
        // first pass: find pristine unallocated slot
        for (auto& slot : slots_) {
            if (slot.order_id == 0 && !slot.is_active) {
                return &slot;
            }
        }
        // second pass: reuse completed inactive slot
        for (auto& slot : slots_) {
            if (!slot.is_active && slot.is_complete()) {
                return &slot;
            }
        }
        return nullptr;
    }

public:
    explicit FastFifoQueueMatcher(SweepPolicy policy = SweepPolicy::Optimistic) noexcept
        : sweep_policy_(policy) {}

    void set_sweep_policy(SweepPolicy policy) noexcept { sweep_policy_ = policy; }
    [[nodiscard]] SweepPolicy sweep_policy() const noexcept { return sweep_policy_; }

    // submit limit order into pre-allocated slot
    RejectReason submit_order(const OrderRequest& req) noexcept {
        if (req.quantity <= 0 || req.price <= 0.0) {
            return RejectReason::InvalidPriceOrQty;
        }

        auto* slot = allocate_slot();
        if (!slot) {
            return RejectReason::SessionClosed;
        }

        slot->order_id = req.order_id;
        slot->symbol_id = req.symbol_id;
        slot->side = req.side;
        slot->price = req.price;
        slot->quantity = req.quantity;
        slot->filled_quantity = 0;
        slot->queue_ahead = req.explicit_queue_ahead.value_or(0);
        slot->status = OrderStatus::Open;
        slot->submit_time_ns = req.timestamp_ns;
        slot->is_active = true;

        return RejectReason::None;
    }

    // look up order slot by id
    [[nodiscard]] const SimulatedOrderSlot* get_order(OrderId order_id) const noexcept {
        for (const auto& slot : slots_) {
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        return nullptr;
    }

    // mutable lookup for internal operations
    [[nodiscard]] SimulatedOrderSlot* get_order_mut(OrderId order_id) noexcept {
        for (auto& slot : slots_) {
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        return nullptr;
    }

    // cancel resting order
    bool cancel_order(OrderId order_id) noexcept {
        auto* slot = get_order_mut(order_id);
        if (!slot || !slot->is_active || slot->status != OrderStatus::Open) {
            return false;
        }
        slot->status = OrderStatus::Canceled;
        slot->is_active = false;
        return true;
    }

    // process market trade prints against resting orders
    std::vector<Fill> on_market_trade(uint16_t symbol_id, Price trade_price, Quantity trade_volume, int64_t timestamp_ns) {
        std::vector<Fill> fills;

        for (auto& slot : slots_) {
            if (!slot.is_active || slot.symbol_id != symbol_id || slot.status != OrderStatus::Open) {
                continue;
            }

            if (slot.side == Side::Buy) {
                if (trade_price == slot.price) {
                    if (slot.queue_ahead > 0) {
                        Quantity consumed = std::min(trade_volume, slot.queue_ahead);
                        slot.queue_ahead -= consumed;
                        Quantity remaining_trade = trade_volume - consumed;
                        if (remaining_trade > 0) {
                            Quantity fill_qty = std::min(remaining_trade, slot.remaining_quantity());
                            slot.filled_quantity += fill_qty;
                            if (slot.remaining_quantity() == 0) {
                                slot.status = OrderStatus::Filled;
                                slot.is_active = false;
                            }
                            fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                        }
                    } else {
                        Quantity fill_qty = std::min(trade_volume, slot.remaining_quantity());
                        slot.filled_quantity += fill_qty;
                        if (slot.remaining_quantity() == 0) {
                            slot.status = OrderStatus::Filled;
                            slot.is_active = false;
                        }
                        fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                    }
                } else if (trade_price < slot.price) {
                    // trade-through on buy side fills resting bid
                    Quantity fill_qty = (sweep_policy_ == SweepPolicy::Optimistic)
                                            ? slot.remaining_quantity()
                                            : std::min(trade_volume, slot.remaining_quantity());
                    slot.filled_quantity += fill_qty;
                    slot.queue_ahead = 0;
                    if (slot.remaining_quantity() == 0) {
                        slot.status = OrderStatus::Filled;
                        slot.is_active = false;
                    }
                    fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                }
            } else { // Sell
                if (trade_price == slot.price) {
                    if (slot.queue_ahead > 0) {
                        Quantity consumed = std::min(trade_volume, slot.queue_ahead);
                        slot.queue_ahead -= consumed;
                        Quantity remaining_trade = trade_volume - consumed;
                        if (remaining_trade > 0) {
                            Quantity fill_qty = std::min(remaining_trade, slot.remaining_quantity());
                            slot.filled_quantity += fill_qty;
                            if (slot.remaining_quantity() == 0) {
                                slot.status = OrderStatus::Filled;
                                slot.is_active = false;
                            }
                            fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                        }
                    } else {
                        Quantity fill_qty = std::min(trade_volume, slot.remaining_quantity());
                        slot.filled_quantity += fill_qty;
                        if (slot.remaining_quantity() == 0) {
                            slot.status = OrderStatus::Filled;
                            slot.is_active = false;
                        }
                        fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                    }
                } else if (trade_price > slot.price) {
                    // trade-through on sell side fills resting ask
                    Quantity fill_qty = (sweep_policy_ == SweepPolicy::Optimistic)
                                            ? slot.remaining_quantity()
                                            : std::min(trade_volume, slot.remaining_quantity());
                    slot.filled_quantity += fill_qty;
                    slot.queue_ahead = 0;
                    if (slot.remaining_quantity() == 0) {
                        slot.status = OrderStatus::Filled;
                        slot.is_active = false;
                    }
                    fills.push_back(Fill{slot.side, slot.price, fill_qty, true, slot.order_id, "", timestamp_ns});
                }
            }
        }

        return fills;
    }

    // bayesian level cancellation model modeling front-of-book spoofer cancellations
    void on_level_cancel(uint16_t symbol_id, Side side, Price price, Quantity canceled_qty, Quantity level_qty, double vpin = 0.0) noexcept {
        for (auto& slot : slots_) {
            if (!slot.is_active || slot.symbol_id != symbol_id || slot.side != side || slot.price != price || slot.status != OrderStatus::Open) {
                continue;
            }
            if (slot.queue_ahead == 0) {
                continue;
            }

            // bayesian cancel factor beta = clamp(0.10 + 0.90 * vpin * (Q_ahead / Q_level), 0.0, 1.0)
            double q_ratio = (level_qty > 0) ? (static_cast<double>(slot.queue_ahead) / static_cast<double>(level_qty)) : 0.0;
            double beta = std::clamp(0.10 + 0.90 * vpin * q_ratio, 0.0, 1.0);
            auto delta_q = static_cast<Quantity>(std::round(static_cast<double>(canceled_qty) * beta));
            if (delta_q > slot.queue_ahead) {
                delta_q = slot.queue_ahead;
            }
            slot.queue_ahead -= delta_q;
        }
    }

    // simplified 5-argument cancellation overload using inferred level volume
    void on_level_cancel(uint16_t symbol_id, Side side, Price price, Quantity canceled_qty, double vpin = 0.0) noexcept {
        for (const auto& slot : slots_) {
            if (slot.is_active && slot.symbol_id == symbol_id && slot.side == side && slot.price == price) {
                Quantity inferred_level = slot.queue_ahead + canceled_qty;
                on_level_cancel(symbol_id, side, price, canceled_qty, inferred_level, vpin);
                return;
            }
        }
    }
};

} // namespace curb
