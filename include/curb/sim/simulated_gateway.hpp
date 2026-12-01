#pragma once

#include <queue>
#include <vector>
#include "curb/core/types.hpp"
#include "curb/core/fraksi.hpp"
#include "curb/core/orderbook.hpp"
#include "curb/sim/fifo_queue.hpp"

namespace curb {

enum class GatewayCmdType : uint8_t {
    NewOrder = 1,
    CancelOrder = 2
};

struct InFlightCommand {
    int64_t arrival_time_ns{0};
    uint64_t seq_no{0};
    GatewayCmdType type{GatewayCmdType::NewOrder};
    OrderRequest request{};
    OrderId cancel_order_id{0};

    bool operator>(const InFlightCommand& other) const noexcept {
        if (arrival_time_ns != other.arrival_time_ns) {
            return arrival_time_ns > other.arrival_time_ns;
        }
        return seq_no > other.seq_no;
    }
};

struct GatewayStepResult {
    std::vector<Fill> taker_fills;
    std::vector<std::pair<OrderId, RejectReason>> rejections;
    std::vector<OrderId> canceled_orders;
};

class SimulatedGateway {
private:
    int64_t entry_latency_ns_{0};
    uint64_t seq_counter_{0};
    std::priority_queue<InFlightCommand, std::vector<InFlightCommand>, std::greater<InFlightCommand>> in_flight_;

public:
    explicit SimulatedGateway(int64_t entry_latency_ns = 0) noexcept
        : entry_latency_ns_(std::max<int64_t>(0, entry_latency_ns)) {}

    void set_latency_ns(int64_t latency_ns) noexcept {
        entry_latency_ns_ = std::max<int64_t>(0, latency_ns);
    }

    int64_t latency_ns() const noexcept { return entry_latency_ns_; }
    size_t pending_count() const noexcept { return in_flight_.size(); }

    void send_order(const OrderRequest& req) {
        InFlightCommand cmd;
        cmd.arrival_time_ns = req.timestamp_ns + entry_latency_ns_;
        cmd.seq_no = seq_counter_++;
        cmd.type = GatewayCmdType::NewOrder;
        cmd.request = req;
        in_flight_.push(std::move(cmd));
    }

    void send_cancel(OrderId order_id, int64_t submit_time_ns) {
        InFlightCommand cmd;
        cmd.arrival_time_ns = submit_time_ns + entry_latency_ns_;
        cmd.seq_no = seq_counter_++;
        cmd.type = GatewayCmdType::CancelOrder;
        cmd.cancel_order_id = order_id;
        in_flight_.push(std::move(cmd));
    }

    // processes all in-flight orders and cancels that have arrived by virtual_time_ns
    GatewayStepResult advance_to(int64_t virtual_time_ns,
                                 OrderBook& book,
                                 FifoQueueMatcher& matcher,
                                 const InstrumentSpec* spec = nullptr,
                                 const ITickRule* tick_rule = nullptr) {
        GatewayStepResult out;

        while (!in_flight_.empty() && in_flight_.top().arrival_time_ns <= virtual_time_ns) {
            InFlightCommand cmd = in_flight_.top();
            in_flight_.pop();

            if (cmd.type == GatewayCmdType::CancelOrder) {
                if (matcher.cancel_order(cmd.cancel_order_id)) {
                    out.canceled_orders.push_back(cmd.cancel_order_id);
                }
                continue;
            }

            OrderRequest req = cmd.request;
            req.timestamp_ns = cmd.arrival_time_ns;

            // 1. pre-trade validation
            if (req.quantity <= 0 ||
                (req.order_type == OrderType::Limit && (!std::isfinite(req.price) || req.price <= 0.0))) {
                out.rejections.emplace_back(req.order_id, RejectReason::InvalidPriceOrQty);
                continue;
            }
            if (matcher.get_order(req.order_id) != nullptr) {
                out.rejections.emplace_back(req.order_id, RejectReason::DuplicateOrderId);
                continue;
            }
            if (spec != nullptr) {
                if (!spec->is_valid_lot(req.quantity)) {
                    out.rejections.emplace_back(req.order_id, RejectReason::InvalidLot);
                    continue;
                }
                if (req.order_type == OrderType::Limit && !spec->limits.is_within_bounds(req.price)) {
                    out.rejections.emplace_back(req.order_id, RejectReason::PriceOutOfLimits);
                    continue;
                }
            }
            if (tick_rule != nullptr && req.order_type == OrderType::Limit && !tick_rule->is_valid(req.price)) {
                out.rejections.emplace_back(req.order_id, RejectReason::InvalidTick);
                continue;
            }

            // 2. check if order crosses opposite side of the book (marketable taker path)
            bool is_crossing = (req.order_type == OrderType::Market);
            if (!is_crossing) {
                if (req.side == Side::Buy && book.best_ask() > 0.0 && to_key(req.price) >= to_key(book.best_ask())) {
                    is_crossing = true;
                } else if (req.side == Side::Sell && book.best_bid() > 0.0 && to_key(req.price) <= to_key(book.best_bid())) {
                    is_crossing = true;
                }
            }

            Quantity remaining = req.quantity;
            if (is_crossing) {
                Price limit_px = (req.order_type == OrderType::Market) ? 0.0 : req.price;
                auto fills = book.walk_book(req.order_id, req.side, remaining, limit_px, cmd.arrival_time_ns);
                for (const auto& f : fills) {
                    remaining -= f.quantity;
                    out.taker_fills.push_back(f);
                }
            }

            // 3. rest any unfilled remainder in the fifo queue if passive limit (non-IOC)
            if (remaining > 0 && req.order_type == OrderType::Limit && req.tif != TimeInForce::IOC) {
                req.quantity = remaining;
                RejectReason r = matcher.submit_order(req, &book, nullptr, nullptr);
                if (r != RejectReason::None) {
                    out.rejections.emplace_back(req.order_id, r);
                }
            }
        }

        return out;
    }
};

} // namespace curb