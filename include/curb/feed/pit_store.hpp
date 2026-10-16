#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <optional>
#include <algorithm>
#include <iterator>

namespace curb {

struct AltRecord {
    int64_t published_time_ns{0}; // time data became visible
    int64_t effective_time_ns{0}; // period data refers to
    std::vector<double> features;
};

class PointInTimeStore {
private:
    // symbol -> (category -> chronological series of AltRecord sorted by published_time_ns)
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<AltRecord>>> store_;

public:
    void update(const std::string& symbol,
                const std::string& category,
                int64_t published_time_ns,
                int64_t effective_time_ns,
                std::vector<double> features) {
        auto& series = store_[symbol][category];
        AltRecord rec{published_time_ns, effective_time_ns, std::move(features)};

        if (series.empty() || series.back().published_time_ns <= published_time_ns) {
            series.push_back(std::move(rec));
        } else {
            // out-of-order insertion: keep series sorted by published_time_ns
            auto it = std::upper_bound(
                series.begin(), series.end(), published_time_ns,
                [](int64_t t, const AltRecord& r) { return t < r.published_time_ns; }
            );
            series.insert(it, std::move(rec));
        }
    }

    // returns latest features published at or before virtual_time_ns, enforcing zero lookahead
    std::optional<std::vector<double>> get_as_of(const std::string& symbol,
                                                 const std::string& category,
                                                 int64_t virtual_time_ns) const {
        auto sym_it = store_.find(symbol);
        if (sym_it == store_.end()) return std::nullopt;

        auto cat_it = sym_it->second.find(category);
        if (cat_it == sym_it->second.end() || cat_it->second.empty()) return std::nullopt;

        const auto& series = cat_it->second;
        // find first record published strictly after virtual_time_ns
        auto it = std::upper_bound(
            series.begin(), series.end(), virtual_time_ns,
            [](int64_t t, const AltRecord& r) { return t < r.published_time_ns; }
        );

        if (it == series.begin()) {
            return std::nullopt;
        }
        return std::prev(it)->features;
    }

    void clear() {
        store_.clear();
    }
};

} // namespace curb