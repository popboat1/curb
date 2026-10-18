#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include <optional>
#include <cmath>
#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"
#include "curb/core/orderbook.hpp"
#include "curb/fee/fee_model.hpp"

namespace curb {

struct SimulatedOrder {
    OrderId order_id{0};
    std::string symbol;
    Side side{Side::Buy};
    Price price{0.0};
    Quantity quantity{0};
    Quantity filled_quantity{0};
    Quantity queue_ahead{0}; // volume ahead in fifo queue
    uint32_t queue_number{0}; // ground-truth queue rank (point 2)
    OrderStatus status{OrderStatus::Open};
    int64_t submit_time_ns{0};

    Quantity remaining_quantity() const noexcept {
        return quantity - filled_quantity;
    }

    bool is_complete() const noexcept {
        return status == OrderStatus::Filled ||
               status == OrderStatus::Canceled ||
               status == OrderStatus::Rejected;
    }
};

enum class SweepPolicy : uint8_t {
    Optimistic = 0,         // trade-through fills entire order remainder
    CappedByTradeVolume = 1 // trade-through fills are capped by remaining print volume
};

class FifoQueueMatcher {
private:
    std::vector<SimulatedOrder> active_orders_;
    SweepPolicy sweep_policy_{SweepPolicy::Optimistic};

public:
    explicit FifoQueueMatcher(SweepPolicy policy = SweepPolicy::Optimistic) noexcept
        : sweep_policy_(policy) {}
    
    void set_sweep_policy(SweepPolicy policy) noexcept { sweep_policy_ = policy; }
    SweepPolicy sweep_policy() const noexcept { return sweep_policy_; }

    // validates lot, tick, and statutory limits and places order with typed RejectReason
    RejectReason submit_order(const OrderRequest& req,
                              const OrderBook* book = nullptr,
                              const InstrumentSpec* spec = nullptr,
                              const ITickRule* tick_rule = nullptr) {
        if (req.quantity <= 0 || req.price <= 0.0) {
            return RejectReason::InvalidPriceOrQty;
        }
        if (get_order(req.order_id) != nullptr) {
            return RejectReason::DuplicateOrderId;
        }
        if (spec != nullptr) {
            if (!spec->is_valid_lot(req.quantity)) {
                return RejectReason::InvalidLot;
            }
            if (!spec->limits.is_within_bounds(req.price)) {
                return RejectReason::PriceOutOfLimits;
            }
        }
        if (tick_rule != nullptr && !tick_rule->is_valid(req.price)) {
            return RejectReason::InvalidTick;
        }

        Quantity q_ahead = 0;
        if (req.explicit_queue_ahead.has_value()) {
            q_ahead = req.explicit_queue_ahead.value();
        } else if (book != nullptr) {
            q_ahead = book->volume_at_price(req.side, req.price);
        }

        SimulatedOrder ord;
        ord.order_id = req.order_id;
        ord.symbol = req.symbol;
        ord.side = req.side;
        ord.price = req.price;
        ord.quantity = req.quantity;
        ord.queue_ahead = q_ahead;
        ord.queue_number = req.queue_number;
        ord.status = OrderStatus::Open;
        ord.submit_time_ns = req.timestamp_ns;

        active_orders_.push_back(std::move(ord));
        return RejectReason::None;
    }
    
    // places an order with explicit queue ahead and optional limits
    bool place_order(OrderId order_id,
                     const std::string& symbol,
                     Side side,
                     Price price,
                     Quantity quantity,
                     Quantity existing_queue_volume = 0,
                     uint32_t queue_number = 0,
                     const InstrumentLimits& limits = {},
                     int64_t timestamp_ns = 0) {
        if (quantity <= 0 || price <= 0.0) return false;
        if (!limits.is_within_bounds(price)) return false;
        if(get_order(order_id) != nullptr) return false;

        SimulatedOrder ord;
        ord.order_id = order_id;
        ord.symbol = symbol;
        ord.side = side;
        ord.price = price;
        ord.quantity = quantity;
        ord.queue_ahead = existing_queue_volume; // we stand behind existing vol
        ord.queue_number = queue_number;
        ord.status = OrderStatus::Open;
        ord.submit_time_ns = timestamp_ns;

        active_orders_.push_back(ord);
        return true;
    }

    // places an order deriving queue depth from orderbook with optional explicit override
    bool place_order_with_book(OrderId order_id,
                               const std::string& symbol,
                               Side side,
                               Price price,
                               Quantity quantity,
                               const OrderBook& book,
                               std::optional<Quantity> explicit_queue_ahead = std::nullopt,
                               uint32_t queue_number = 0,
                               const InstrumentLimits& limits = {},
                               int64_t timestamp_ns = 0) {
        if (quantity <= 0 || price <= 0.0) return false;
        if (!limits.is_within_bounds(price)) return false;

        // determine queue volume ahead: explicit override or book depth at level
        Quantity q_ahead = explicit_queue_ahead.has_value() 
                         ? explicit_queue_ahead.value() 
                         : book.volume_at_price(side, price);

        return place_order(order_id, symbol, side, price, quantity, q_ahead, queue_number, limits, timestamp_ns);
    }

    // amends an existing order; volume reduction preserves priority, price change or size increase loses priority
    bool amend_order(OrderId order_id,
                     Price new_price,
                     Quantity new_quantity,
                     const OrderBook* book = nullptr,
                     std::optional<Quantity> explicit_queue_ahead = std::nullopt,
                     const InstrumentLimits& limits = {}) {
        if (new_quantity <= 0 || new_price <= 0.0) return false;
        if (!limits.is_within_bounds(new_price)) return false;

        for (auto it = active_orders_.begin(); it != active_orders_.end(); ++it) {
            auto& ord = *it;
            if (ord.order_id == order_id && !ord.is_complete()) {
                if (new_quantity <= ord.filled_quantity) return false;

                bool same_price = to_key(new_price) == to_key(ord.price);
                bool reduced_or_same_qty = (new_quantity <= ord.quantity);

                if (same_price && reduced_or_same_qty && !explicit_queue_ahead.has_value()) {
                    // size reduction preserves priority
                    ord.quantity = new_quantity;
                    return true;
                }

                // price change, size expansion, or explicit queue update
                ord.price = new_price;
                ord.quantity = new_quantity;

                if (explicit_queue_ahead.has_value()) {
                    ord.queue_ahead = explicit_queue_ahead.value();
                } else if (book != nullptr) {
                    ord.queue_ahead = book->volume_at_price(ord.side, new_price);
                }

                // losing priority moves this order behind earlier own orders
                std::rotate(it, it + 1, active_orders_.end());
                return true;
            }
        }
        
        return false;
    }

        // processes a market trade print and returns any resulting fills
    std::vector<Fill> on_market_trade(const std::string& symbol,
                                      Price trade_price,
                                      Quantity trade_volume,
                                      int64_t timestamp_ns = 0) {
        std::vector<Fill> fills;
        if (trade_volume <= 0 || trade_price <= 0.0) return fills;

        const PriceKey trade_key = to_key(trade_price);
        Quantity buy_filled_at_px = 0;
        Quantity sell_filled_at_px = 0;

        for (auto& ord : active_orders_) {
            const PriceKey ord_key = to_key(ord.price);

            if (ord.is_complete() || ord.symbol != symbol) continue;

            if (ord.side == Side::Buy) {
                // trade printed strictly below our bid: level was swept
                if (trade_key < ord_key) {
                    Quantity fill_qty = ord.remaining_quantity();
                    if (sweep_policy_ == SweepPolicy::CappedByTradeVolume) {
                        Quantity avail = std::max<Quantity>(0, trade_volume - buy_filled_at_px);
                        fill_qty = std::min(fill_qty, avail);
                    }
                    if (fill_qty > 0) {
                        ord.queue_ahead = 0;
                        ord.filled_quantity += fill_qty;
                        buy_filled_at_px += fill_qty;
                        ord.status = (ord.remaining_quantity() == 0) ? OrderStatus::Filled : OrderStatus::PartiallyFilled;
                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true, ord.order_id, ord.symbol, timestamp_ns});
                    }
                }
                // trade printed exactly at our bid
                else if (trade_key == ord_key) {
                    Quantity available_trade_vol = std::max<Quantity>(0, trade_volume - buy_filled_at_px);
                    if (ord.queue_ahead > 0) {
                        Quantity consumed = std::min(ord.queue_ahead, available_trade_vol);
                        ord.queue_ahead -= consumed;
                        available_trade_vol -= consumed;
                    }

                    // queue ahead has cleared, fill from remaining trade volume
                    if (ord.queue_ahead == 0 && available_trade_vol > 0) {
                        Quantity fill_qty = std::min(ord.remaining_quantity(), available_trade_vol);
                        ord.filled_quantity += fill_qty;
                        buy_filled_at_px += fill_qty;
                        if (ord.remaining_quantity() == 0) {
                            ord.status = OrderStatus::Filled;
                        } else {
                            ord.status = OrderStatus::PartiallyFilled;
                        }

                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true, ord.order_id, ord.symbol, timestamp_ns});
                    }
                }
            } else { // sell order
                // trade printed strictly above our ask: ask level was swept
                if (trade_key > ord_key) {
                    Quantity fill_qty = ord.remaining_quantity();
                    if (sweep_policy_ == SweepPolicy::CappedByTradeVolume) {
                        Quantity avail = std::max<Quantity>(0, trade_volume - sell_filled_at_px);
                        fill_qty = std::min(fill_qty, avail);
                    }
                    if (fill_qty > 0) {
                        ord.queue_ahead = 0;
                        ord.filled_quantity += fill_qty;
                        sell_filled_at_px += fill_qty;
                        ord.status = (ord.remaining_quantity() == 0) ? OrderStatus::Filled : OrderStatus::PartiallyFilled;
                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true, ord.order_id, ord.symbol, timestamp_ns});
                    }
                }
                // trade printed on our ask
                else if (trade_key == ord_key) {
                    Quantity available_trade_vol = std::max<Quantity>(0, trade_volume - sell_filled_at_px);
                    if (ord.queue_ahead > 0) {
                        Quantity consumed = std::min(ord.queue_ahead, available_trade_vol);
                        ord.queue_ahead -= consumed;
                        available_trade_vol -= consumed;
                    }

                    if (ord.queue_ahead == 0 && available_trade_vol > 0) {
                        Quantity fill_qty = std::min(ord.remaining_quantity(), available_trade_vol);
                        ord.filled_quantity += fill_qty;
                        sell_filled_at_px += fill_qty;
                        if (ord.remaining_quantity() == 0) {
                            ord.status = OrderStatus::Filled;
                        } else {
                            ord.status = OrderStatus::PartiallyFilled;
                        }

                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true, ord.order_id, ord.symbol, timestamp_ns});
                    }
                }
            }
        }

        // clean up filled orders
        active_orders_.erase(
            std::remove_if(active_orders_.begin(), active_orders_.end(),
                           [](const SimulatedOrder& o) { return o.is_complete(); }),
            active_orders_.end()
        );

        return fills;
    }

    // clamps queue_ahead when external cancels reduce standing volume at a price level
    void on_level_update(const std::string& symbol, Side side, Price price, Quantity new_level_qty) {
        const PriceKey level_key = to_key(price);
        const Quantity clamped_qty = std::max<Quantity>(0, new_level_qty);

        for (auto& ord : active_orders_) {
            if (ord.is_complete() || ord.symbol != symbol || ord.side != side) continue;
            if (to_key(ord.price) == level_key) {
                ord.queue_ahead = std::min(ord.queue_ahead, clamped_qty);
            }
        }
    }

    bool cancel_order(OrderId order_id) {
        for (auto it = active_orders_.begin(); it != active_orders_.end(); ++it) {
            if (it->order_id == order_id && !it->is_complete()) {
                active_orders_.erase(it);
                return true;
            }
        }
        return false;
    }

    const SimulatedOrder* get_order(OrderId order_id) const noexcept {
        for (const auto& ord : active_orders_) {
            if (ord.order_id == order_id) return &ord;
        }
        return nullptr;
    }

    const std::vector<SimulatedOrder>& active_orders() const noexcept {
        return active_orders_;
    }

    void clear() {
        active_orders_.clear();
    }
};

} // namespace curb
