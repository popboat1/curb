#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <optional>

namespace curb {

struct AltRecord {
    int64_t published_time_ns{0}; // time data became visible
    int64_t effective_time_ns{0}; // period data refers to
    std::vector<double> features;
};

class PointInTimeStore {
private:
    // symbol -> (category -> AltRecord)
    std::unordered_map<std::string, std::unordered_map<std::string, AltRecord>> store_;

public:
    void update(const std::string& symbol, 
                const std::string& category, 
                int64_t published_time_ns, 
                int64_t effective_time_ns, 
                std::vector<double> features) {
        store_[symbol][category] = AltRecord{published_time_ns, effective_time_ns, std::move(features)};
    }

    // returns latest features if available as-of virtual_time_ns, enforcing zero lookahead
    std::optional<std::vector<double>> get_as_of(const std::string& symbol, 
                                                 const std::string& category, 
                                                 int64_t virtual_time_ns) const {
        auto sym_it = store_.find(symbol);
        if (sym_it == store_.end()) return std::nullopt;

        auto cat_it = sym_it->second.find(category);
        if (cat_it == sym_it->second.end()) return std::nullopt;

        // strict lookahead check
        if (cat_it->second.published_time_ns <= virtual_time_ns) {
            return cat_it->second.features;
        }
        return std::nullopt;
    }

    void clear() {
        store_.clear();
    }
};

} // namespace curb