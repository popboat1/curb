#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>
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
    PriceKey price_key{0};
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

// data-oriented fifo queue matcher with fixed slot pool and zero-alloc span fills
class FastFifoQueueMatcher {
public:
    static constexpr size_t MAX_ACTIVE_ORDERS = 256;

private:
    std::array<SimulatedOrderSlot, MAX_ACTIVE_ORDERS> slots_{};
    // tracks active slot indices in strict fifo submission order
    std::array<uint16_t, MAX_ACTIVE_ORDERS> active_indices_{};
    size_t active_count_{0};
    SweepPolicy sweep_policy_{SweepPolicy::Optimistic};

    int allocate_slot_index() noexcept {
        for (size_t i = 0; i < MAX_ACTIVE_ORDERS; ++i) {
            if (slots_[i].order_id == 0 && !slots_[i].is_active) {
                return static_cast<int>(i);
            }
        }
        for (size_t i = 0; i < MAX_ACTIVE_ORDERS; ++i) {
            if (!slots_[i].is_active && slots_[i].is_complete()) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    void remove_active_pos(size_t active_pos) noexcept {
        for (size_t k = active_pos + 1; k < active_count_; ++k) {
            active_indices_[k - 1] = active_indices_[k];
        }
        if (active_count_ > 0) {
            --active_count_;
        }
    }

    static void write_fill(Fill& dst,
                           Side side,
                           Price price,
                           Quantity qty,
                           OrderId order_id,
                           int64_t timestamp_ns) noexcept {
        dst.side = side;
        dst.price = price;
        dst.quantity = qty;
        dst.is_maker = true;
        dst.order_id = order_id;
        dst.symbol.clear();
        dst.timestamp_ns = timestamp_ns;
        dst.fee = 0.0;
        dst.multiplier = 1.0;
        dst.qty_scale = 1;
    }

public:
    explicit FastFifoQueueMatcher(SweepPolicy policy = SweepPolicy::Optimistic) noexcept
        : sweep_policy_(policy) {}

    void set_sweep_policy(SweepPolicy policy) noexcept { sweep_policy_ = policy; }
    [[nodiscard]] SweepPolicy sweep_policy() const noexcept { return sweep_policy_; }
    [[nodiscard]] size_t active_order_count() const noexcept { return active_count_; }

    // submit limit order into pre-allocated slot
    RejectReason submit_order(const OrderRequest& req) noexcept {
        if (req.order_id == 0) {
            return RejectReason::InvalidOrderId;
        }
        if (!std::isfinite(req.price) || req.price <= 0.0 || req.quantity <= 0) {
            return RejectReason::InvalidPriceOrQty;
        }
        for (size_t a = 0; a < active_count_; ++a) {
            if (slots_[active_indices_[a]].order_id == req.order_id) {
                return RejectReason::DuplicateOrderId;
            }
        }

        int slot_idx = allocate_slot_index();
        if (slot_idx < 0 || active_count_ >= MAX_ACTIVE_ORDERS) {
            return RejectReason::PoolFull;
        }

        auto& slot = slots_[static_cast<size_t>(slot_idx)];
        slot.order_id = req.order_id;
        slot.symbol_id = req.symbol_id;
        slot.side = req.side;
        slot.price = req.price;
        slot.price_key = to_key(req.price);
        slot.quantity = req.quantity;
        slot.filled_quantity = 0;
        slot.queue_ahead = std::max<Quantity>(0, req.explicit_queue_ahead.value_or(0));
        slot.status = OrderStatus::Open;
        slot.submit_time_ns = req.timestamp_ns;
        slot.is_active = true;

        active_indices_[active_count_++] = static_cast<uint16_t>(slot_idx);
        return RejectReason::None;
    }

    // look up active slot first, then recently completed slot before reuse
    [[nodiscard]] const SimulatedOrderSlot* get_order(OrderId order_id) const noexcept {
        if (order_id == 0) return nullptr;
        for (size_t a = 0; a < active_count_; ++a) {
            const auto& slot = slots_[active_indices_[a]];
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        for (const auto& slot : slots_) {
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        return nullptr;
    }

    [[nodiscard]] SimulatedOrderSlot* get_order_mut(OrderId order_id) noexcept {
        if (order_id == 0) return nullptr;
        for (size_t a = 0; a < active_count_; ++a) {
            auto& slot = slots_[active_indices_[a]];
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        for (auto& slot : slots_) {
            if (slot.order_id == order_id) {
                return &slot;
            }
        }
        return nullptr;
    }

    // cancel resting open or partially filled order
    bool cancel_order(OrderId order_id) noexcept {
        if (order_id == 0) return false;
        for (size_t a = 0; a < active_count_; ++a) {
            auto& slot = slots_[active_indices_[a]];
            if (slot.order_id == order_id && slot.is_active && !slot.is_complete()) {
                slot.status = OrderStatus::Canceled;
                slot.is_active = false;
                remove_active_pos(a);
                return true;
            }
        }
        return false;
    }

    // zero-allocation trade matching writing fills into caller-provided span
    size_t on_market_trade(uint16_t symbol_id,
                           Price trade_price,
                           Quantity trade_volume,
                           int64_t timestamp_ns,
                           std::span<Fill> out_fills) noexcept {
        if (trade_volume <= 0 || !std::isfinite(trade_price) || trade_price <= 0.0 || out_fills.empty()) {
            return 0;
        }

        const PriceKey trade_key = to_key(trade_price);
        Quantity buy_filled_at_px = 0;
        Quantity sell_filled_at_px = 0;
        size_t fill_count = 0;

        size_t a = 0;
        while (a < active_count_ && fill_count < out_fills.size()) {
            auto& slot = slots_[active_indices_[a]];
            if (!slot.is_active || slot.is_complete() || slot.symbol_id != symbol_id) {
                ++a;
                continue;
            }

            Quantity fill_qty = 0;
            if (slot.side == Side::Buy) {
                if (trade_key == slot.price_key) {
                    Quantity avail = std::max<Quantity>(0, trade_volume - buy_filled_at_px);
                    if (slot.queue_ahead > 0 && avail > 0) {
                        Quantity consumed = std::min(avail, slot.queue_ahead);
                        slot.queue_ahead -= consumed;
                        avail -= consumed;
                    }
                    if (slot.queue_ahead == 0 && avail > 0) {
                        fill_qty = std::min(avail, slot.remaining_quantity());
                        buy_filled_at_px += fill_qty;
                    }
                } else if (trade_key < slot.price_key) {
                    Quantity avail = (sweep_policy_ == SweepPolicy::Optimistic)
                                         ? slot.remaining_quantity()
                                         : std::max<Quantity>(0, trade_volume - buy_filled_at_px);
                    fill_qty = std::min(avail, slot.remaining_quantity());
                    if (fill_qty > 0) {
                        slot.queue_ahead = 0;
                        buy_filled_at_px += fill_qty;
                    }
                }
            } else {
                if (trade_key == slot.price_key) {
                    Quantity avail = std::max<Quantity>(0, trade_volume - sell_filled_at_px);
                    if (slot.queue_ahead > 0 && avail > 0) {
                        Quantity consumed = std::min(avail, slot.queue_ahead);
                        slot.queue_ahead -= consumed;
                        avail -= consumed;
                    }
                    if (slot.queue_ahead == 0 && avail > 0) {
                        fill_qty = std::min(avail, slot.remaining_quantity());
                        sell_filled_at_px += fill_qty;
                    }
                } else if (trade_key > slot.price_key) {
                    Quantity avail = (sweep_policy_ == SweepPolicy::Optimistic)
                                         ? slot.remaining_quantity()
                                         : std::max<Quantity>(0, trade_volume - sell_filled_at_px);
                    fill_qty = std::min(avail, slot.remaining_quantity());
                    if (fill_qty > 0) {
                        slot.queue_ahead = 0;
                        sell_filled_at_px += fill_qty;
                    }
                }
            }

            if (fill_qty > 0) {
                slot.filled_quantity += fill_qty;
                write_fill(out_fills[fill_count++], slot.side, slot.price, fill_qty, slot.order_id, timestamp_ns);
                if (slot.remaining_quantity() == 0) {
                    slot.status = OrderStatus::Filled;
                    slot.is_active = false;
                    remove_active_pos(a);
                    continue;
                }
                slot.status = OrderStatus::PartiallyFilled;
            }
            ++a;
        }

        return fill_count;
    }

    // convenience wrapper returning vector of fills for tests and python callers
    std::vector<Fill> on_market_trade(uint16_t symbol_id,
                                      Price trade_price,
                                      Quantity trade_volume,
                                      int64_t timestamp_ns) {
        std::array<Fill, MAX_ACTIVE_ORDERS> buf{};
        size_t n = on_market_trade(symbol_id, trade_price, trade_volume, timestamp_ns, buf);
        std::vector<Fill> fills;
        fills.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            fills.push_back(std::move(buf[i]));
        }
        return fills;
    }

    // pro-rata + toxicity-tilted queue depletion clamped to remaining level depth
    void on_level_cancel(uint16_t symbol_id,
                         Side side,
                         Price price,
                         Quantity canceled_qty,
                         Quantity level_qty,
                         double vpin = 0.0) noexcept {
        if (canceled_qty <= 0 || level_qty <= 0 || !std::isfinite(price) || price <= 0.0) {
            return;
        }

        const PriceKey target_key = to_key(price);
        const double clean_vpin = std::isfinite(vpin) ? std::clamp(vpin, 0.0, 1.0) : 0.0;
        const Quantity remaining_level_qty = std::max<Quantity>(0, level_qty - canceled_qty);

        for (size_t a = 0; a < active_count_; ++a) {
            auto& slot = slots_[active_indices_[a]];
            if (!slot.is_active || slot.is_complete() ||
                slot.symbol_id != symbol_id || slot.side != side || slot.price_key != target_key) {
                continue;
            }
            if (slot.queue_ahead == 0) {
                continue;
            }

            // pro-rata baseline scales by p_ahead; toxicity tilts cancels toward front of queue
            Quantity q_eff = std::min(slot.queue_ahead, level_qty);
            double p_ahead = static_cast<double>(q_eff) / static_cast<double>(level_qty);
            double beta = std::clamp(p_ahead + clean_vpin * (1.0 - p_ahead), 0.0, 1.0);
            Quantity delta_q = static_cast<Quantity>(std::llround(static_cast<double>(canceled_qty) * beta));
            Quantity new_q = (delta_q >= slot.queue_ahead) ? 0 : (slot.queue_ahead - delta_q);
            slot.queue_ahead = std::clamp<Quantity>(new_q, 0, remaining_level_qty);
        }
    }

    // simplified 5-argument cancellation overload using inferred pre-cancel level depth
    void on_level_cancel(uint16_t symbol_id,
                         Side side,
                         Price price,
                         Quantity canceled_qty,
                         double vpin = 0.0) noexcept {
        if (canceled_qty <= 0 || !std::isfinite(price) || price <= 0.0) {
            return;
        }
        const PriceKey target_key = to_key(price);
        Quantity max_q_ahead = 0;
        bool found = false;
        for (size_t a = 0; a < active_count_; ++a) {
            const auto& slot = slots_[active_indices_[a]];
            if (slot.is_active && !slot.is_complete() &&
                slot.symbol_id == symbol_id && slot.side == side && slot.price_key == target_key) {
                max_q_ahead = std::max(max_q_ahead, slot.queue_ahead);
                found = true;
            }
        }
        if (found) {
            on_level_cancel(symbol_id, side, price, canceled_qty, max_q_ahead + canceled_qty, vpin);
        }
    }

    void clear() noexcept {
        for (auto& slot : slots_) {
            slot = SimulatedOrderSlot{};
        }
        active_count_ = 0;
    }
};

} // namespace curb
