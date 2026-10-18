#pragma once

#include "curb/core/types.hpp"
#include "curb/fee/fee_model.hpp"
#include "curb/feed/market_feed.hpp"
#include "curb/strategy/ml_runner.hpp"

namespace curb {

class StrategyContext;

// base interface for rule-based and ml strats
class IStrategy {
public:
    virtual ~IStrategy() = default;

    virtual void on_init(StrategyContext& ctx) {}
    virtual void on_bar(const MarketEvent& bar, StrategyContext& ctx) {}
    virtual void on_quote(const MarketEvent& quote, StrategyContext& ctx) {}
    virtual void on_trade(const MarketEvent& trade, StrategyContext& ctx) {}
    virtual void on_mbo(const MarketEvent& mbo, StrategyContext& ctx) {}
    virtual void on_fill(const Fill& fill, StrategyContext& ctx) {}
    virtual void on_reject(OrderId order_id, RejectReason reason, StrategyContext& ctx) {}
    virtual void on_inference_ready(const InferenceResult& result, StrategyContext& ctx) {}
    virtual void on_finish(StrategyContext& ctx) {}
};

} // namespace curb