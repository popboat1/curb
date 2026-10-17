#pragma once

#include <map>
#include <unordered_map>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"

namespace curb {

struct PriceLevel {
    PriceKey price_key{0};
    Quantity quantity{0};
    uint32_t order_count{0};
};

struct BookOrder {
    OrderId order_id{0};
    PriceKey price_key{0};
    Quantity quantity{0};
    Side side{Side::Buy};
};

enum class BookMode : uint8_t {
    Unset = 0,
    L2 = 1,
    L3 = 2,
};

class OrderBook {
private:
    std::string symbol_;
    BookMode mode_{BookMode::Unset};

    // bids sorted descending (greater), asks sorted ascending (less)
    std::map<PriceKey, Quantity, std::greater<PriceKey>> bids_;
    std::map<PriceKey, Quantity, std::less<PriceKey>> asks_;

    // l3 order tracking: order_id -> BookOrder
    std::unordered_map<OrderId, BookOrder> orders_;

    // prevent mixing l2 agg updates and l3 mbo updates on the same book state
    void ensure_mode(BookMode requested) {
        if (mode_ == BookMode::Unset) {
            mode_ = requested;
        } else if (mode_ != requested) {
            throw std::logic_error("OrderBook: cannot mix L2 and L3 updates without clear()");
        }
    }

public:
    explicit OrderBook(std::string symbol = "") : symbol_(std::move(symbol)){}

    const std::string& symbol() const noexcept { return symbol_; }
    BookMode mode() const noexcept { return mode_; }

    void clear() {
        bids_.clear();
        asks_.clear();
        orders_.clear();
        mode_ = BookMode::Unset;
    }

    // --- l2 aggregated updates
    
    void update_level(Side side, Price price, Quantity quantity) {
        ensure_mode(BookMode::L2);
        if (price <= 0.0) return;

        PriceKey k = to_key(price);

        if(side == Side::Buy) {
            if (quantity <= 0) bids_.erase(k);
            else bids_[k] = quantity;
        } else {
            if (quantity <= 0) asks_.erase(k);
            else asks_[k] = quantity;
        }
    }

    // --- l3 individual order lifecycle

    void add_order(OrderId order_id, Side side, Price price, Quantity quantity){
        ensure_mode(BookMode::L3);
        if (quantity <= 0 || price <= 0.0) return;

        // remove existing order first so duplicate order_id never leaks phantom liquidity
        if (orders_.find(order_id) != orders_.end()) {
            cancel_order(order_id);
        }

        PriceKey k = to_key(price);

        orders_[order_id] = BookOrder{order_id, k, quantity, side};
        if (side == Side::Buy) bids_[k] += quantity;
        else asks_[k] += quantity;
    }

    void modify_order(OrderId order_id, Price new_price, Quantity new_quantity) {
        ensure_mode(BookMode::L3);
        if(new_quantity <= 0) {
            // modifying quantity to zero is a full cancel; avoid inserting a 0-qty ghost level
            cancel_order(order_id);
            return;
        }
        if(new_price <= 0.0) return;

        auto it = orders_.find(order_id);
        if (it == orders_.end()) return;

        // remove old quantity from book
         BookOrder& ord = it->second;
        PriceKey nk = to_key(new_price);

        if (ord.side == Side::Buy) {
            if (ord.price_key == nk) {
                bids_[nk] += (new_quantity - ord.quantity);
            } else {
                bids_[ord.price_key] -= ord.quantity;
                if (bids_[ord.price_key] <= 0) bids_.erase(ord.price_key);
                bids_[nk] += new_quantity;
            }
        } else {
            if (ord.price_key == nk) {
                asks_[nk] += (new_quantity - ord.quantity);
            } else {
                asks_[ord.price_key] -= ord.quantity;
                if (asks_[ord.price_key] <= 0) asks_.erase(ord.price_key);
                asks_[nk] += new_quantity;
            }
        }

        ord.price_key = nk;
        ord.quantity = new_quantity;
    }

    void cancel_order(OrderId order_id, Quantity cancel_quantity = 0){
        ensure_mode(BookMode::L3);
        auto it = orders_.find(order_id);
        if (it == orders_.end()) return;

        BookOrder& ord = it->second;
        Quantity to_remove = (cancel_quantity <= 0 || cancel_quantity >= ord.quantity)
                             ? ord.quantity : cancel_quantity;

        if(ord.side == Side::Buy){
            bids_[ord.price_key] -= to_remove;
            if (bids_[ord.price_key] <= 0) bids_.erase(ord.price_key);
        } else {
            asks_[ord.price_key] -= to_remove;
            if (asks_[ord.price_key] <= 0) asks_.erase(ord.price_key);
        }

        ord.quantity -= to_remove;
        if (ord.quantity <= 0) orders_.erase(it);
    }

    void execute_order(OrderId order_id, Quantity exec_qty) {
        cancel_order(order_id, exec_qty);
    }

    // --- top of book & microstructural metrics

    Price best_bid() const noexcept {
        return bids_.empty() ? 0.0 : from_key(bids_.begin()->first);
    }

    Quantity best_bid_qty() const noexcept {
        return bids_.empty() ? 0 : bids_.begin()->second;
    }

    Price best_ask() const noexcept {
        return asks_.empty() ? 0.0 : from_key(asks_.begin()->first);
    }
    
    Quantity best_ask_qty() const noexcept {
        return asks_.empty() ? 0 : asks_.begin()->second;
    }

    bool is_empty() const noexcept {
        return bids_.empty() && asks_.empty();
    }

    Price mid_price() const noexcept {
        if (bids_.empty() || asks_.empty()) return 0.0;
        return (best_bid() + best_ask()) * 0.5;
    }

    double spread() const noexcept {
        if (bids_.empty() || asks_.empty()) return 0.0;
        return best_ask() - best_bid();
    }

    double spread_bps() const noexcept {
        double mid = mid_price();
        if (mid <= 0.0) return 0.0;
        return (spread() / mid) * 10000.0;
    }

    Quantity bid_depth(size_t levels = 5) const noexcept {
        Quantity total = 0;
        size_t count = 0;
        for (const auto& [_, qty] : bids_) {
            total += qty;
            if (++count >= levels) break;
        }
        return total;
    }

    Quantity ask_depth(size_t levels = 5) const noexcept {
        Quantity total = 0;
        size_t count = 0;
        for (const auto& [_, qty] : asks_) {
            total += qty;
            if (++count >= levels) break;
        }
        return total;
    }

    double cushion_ratio(size_t levels = 5) const noexcept {
        Quantity ask_vol = ask_depth(levels);
        if (ask_vol == 0) return 0.0;
        return static_cast<double>(bid_depth(levels)) / static_cast<double>(ask_vol);
    }

    Quantity volume_at_price(Side side, Price price) const noexcept {
        if (side == Side::Buy) {
            auto it = bids_.find(to_key(price));
            return (it != bids_.end()) ? it->second : 0;
        } else {
            auto it = asks_.find(to_key(price));
            return (it != asks_.end()) ? it->second : 0;
        }
    }

    // walks opposite side of book for a marketable taker order, returning immediate taker fills
    std::vector<Fill> walk_book(OrderId order_id,
                                Side side,
                                Quantity quantity,
                                Price limit_price = 0.0,
                                int64_t timestamp_ns = 0){
        std::vector<Fill> fills;
        if (quantity <= 0) return fills;

        Quantity remaining = quantity;
        const bool has_limit = limit_price > 0.0;
        const PriceKey limit_key = has_limit ? to_key(limit_price) : 0;

        if (side == Side::Buy) {
            auto it = asks_.begin();
            while (it != asks_.end() && remaining > 0) {
                if (has_limit && it->first > limit_key) break;
                Quantity fill_qty = std::min(remaining, it->second);
                Price fill_px = from_key(it->first);
                fills.push_back(Fill{Side::Buy, fill_px, fill_qty, false, order_id, symbol_, timestamp_ns});
                remaining -= fill_qty;
                it->second -= fill_qty;
                if (it->second <= 0) {
                    it = asks_.erase(it);
                } else {
                    ++it;
                }
            }
        } else {
            auto it = bids_.begin();
            while (it != bids_.end() && remaining > 0) {
                if (has_limit && it->first < limit_key) break;
                Quantity fill_qty = std::min(remaining, it->second);
                Price fill_px = from_key(it->first);
                fills.push_back(Fill{Side::Sell, fill_px, fill_qty, false, order_id, symbol_, timestamp_ns});
                remaining -= fill_qty;
                it->second -= fill_qty;
                if (it->second <= 0) {
                    it = bids_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        return fills;
    }
};

} // namespace curb