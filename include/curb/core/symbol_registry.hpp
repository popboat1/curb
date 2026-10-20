#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <stdexcept>

namespace curb {

// maps string tickers to dense 16-bit integer ids for zero-string overhead on simulation hot paths
class SymbolRegistry {
private:
    std::vector<std::string> id_to_symbol_;
    std::unordered_map<std::string, uint16_t> symbol_to_id_;

public:
    // intern ticker string into a stable 16-bit identifier
    uint16_t intern(const std::string& symbol) {
        auto it = symbol_to_id_.find(symbol);
        if (it != symbol_to_id_.end()) {
            return it->second;
        }
        if (id_to_symbol_.size() >= 65535) {
            throw std::runtime_error("SymbolRegistry capacity exceeded 65535 symbols");
        }
        uint16_t new_id = static_cast<uint16_t>(id_to_symbol_.size());
        id_to_symbol_.push_back(symbol);
        symbol_to_id_[symbol] = new_id;
        return new_id;
    }

    // look up ticker string view by interned 16-bit identifier
    [[nodiscard]] std::string_view lookup(uint16_t id) const {
        if (id >= id_to_symbol_.size()) {
            throw std::out_of_range("Invalid symbol id in SymbolRegistry");
        }
        return id_to_symbol_[id];
    }

    // safe noexcept lookup returning empty string view if not found
    [[nodiscard]] std::string_view symbol_of(uint16_t id) const noexcept {
        if (id >= id_to_symbol_.size()) return {};
        return id_to_symbol_[id];
    }

    // look up existing id without interning (returns 0 if not found)
    [[nodiscard]] uint16_t find_id(const std::string& symbol) const noexcept {
        auto it = symbol_to_id_.find(symbol);
        return (it != symbol_to_id_.end()) ? it->second : 0;
    }

    // number of registered symbols
    [[nodiscard]] size_t size() const noexcept {
        return id_to_symbol_.size();
    }

    // reset symbol tables
    void clear() noexcept {
        id_to_symbol_.clear();
        symbol_to_id_.clear();
    }
};

} // namespace curb
