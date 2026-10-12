#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"

namespace curb {

struct SimulatedOrder{
    OrderId order_id{0};
    std::string symbol;
    Side side{Side::Buy};
    Price price{0.0};
    Quantity quantity{0};
    Quantity filled_quantity{0};
    Quantity queue_ahead{0}; // volume ahead in fifo queue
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

class FifoQueueMatcher {
private:
    std::vector<SimulatedOrder> active_orders_;

public:
    void place_order(OrderId order_id,
                    const std::string& symbol,
                    Side side,
                    Price price,
                    Quantity quantity,
                    Quantity existing_queue_volume,
                    int64_t timestamp_ns = 0) {
        SimulatedOrder ord;
        ord.order_id = order_id;
        ord.symbol = symbol;
        ord.side = side;
        ord.price = price;
        ord.quantity = quantity;
        ord.queue_ahead = existing_queue_volume; // we stand behind existing vol
        ord.status = OrderStatus::Open;
        ord.submit_time_ns = timestamp_ns;

        active_orders_.push_back(ord);
    }

    // processes a market trade print and returns any resulting fills
    std::vector<Fill> on_market_trade(const std::string& symbol, Price trade_price, Quantity trade_volume) {
        std::vector<Fill> fills;

        for(auto& ord : active_orders_){
            if (ord.is_complete() || ord.symbol != symbol) continue;

            Quantity available_trade_vol = trade_volume;

            if(ord.side == Side::Buy) {
                // trade printed strictly below our bid: level was completely swept
                if (trade_price < ord.price) {
                    ord.queue_ahead = 0;
                    Quantity fill_qty = ord.remaining_quantity();
                    ord.filled_quantity += fill_qty;
                    ord.status = OrderStatus::Filled;

                    fills.push_back(Fill{ord.side, ord.price, fill_qty, true});
                }

                // trade printed exactly at our bid
                else if (std::abs(trade_price - ord.price) < 1e-4) {
                    if(ord.queue_ahead > 0) {
                        Quantity consumed = std::min(ord.queue_ahead, available_trade_vol);
                        ord.queue_ahead -= consumed;
                        available_trade_vol -= consumed;
                    }

                    // queue ahead has cleared, fill from remaining trade volume
                    if (ord.queue_ahead == 0 && available_trade_vol > 0) {
                        Quantity fill_qty = std::min(ord.remaining_quantity(), available_trade_vol);
                        ord.filled_quantity += fill_qty;
                        if (ord.remaining_quantity() == 0) {
                            ord.status = OrderStatus::Filled;
                        } else {
                            ord.status = OrderStatus::PartiallyFilled;
                        }

                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true});
                    }
                }
            }
            else { // Sell order
                // trade printed strictly above our ask: ask level was swept
                if (trade_price > ord.price) {
                    ord.queue_ahead = 0;
                    Quantity fill_qty = ord.remaining_quantity();
                    ord.filled_quantity += fill_qty;
                    ord.status = OrderStatus::Filled;

                    fills.push_back(Fill{ord.side, ord.price, fill_qty, true});
                }

                // trade printed on our ask
                else if (std::abs(trade_price - ord.price) < 1e-4) {
                    if(ord.queue_ahead > 0) {
                        Quantity consumed = std::min(ord.queue_ahead, available_trade_vol);
                        ord.queue_ahead -= consumed;
                        available_trade_vol -= consumed;
                    }

                    if(ord.queue_ahead == 0 && available_trade_vol > 0) {
                        Quantity fill_qty = std::min(ord.remaining_quantity(), available_trade_vol);
                        ord.filled_quantity += fill_qty;
                        if(ord.remaining_quantity() == 0) {
                            ord.status = OrderStatus::Filled;
                        } else {
                            ord.status = OrderStatus::PartiallyFilled;
                        }

                        fills.push_back(Fill{ord.side, ord.price, fill_qty, true});
                    }
                }
            }
        }

        // clean up filled orders
        active_orders_.erase(
            std::remove_if(active_orders_.begin(), active_orders_.end(),
                            [](const SimulatedOrder& o) {return o.is_complete();}),
            active_orders_.end()
        );

        return fills;
    }

    bool cancel_order(OrderId order_id){
        for (auto& ord : active_orders_) {
            if (ord.order_id == order_id && !ord.is_complete()) {
                ord.status = OrderStatus::Canceled;
                return true;
            }
        }
        return false;
    }

    const std::vector<SimulatedOrder>& active_orders() const noexcept {
        return active_orders_;
    }
};

} // namespace curb