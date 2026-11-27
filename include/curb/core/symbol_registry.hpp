#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace curb {

// maps string tickers to dense 0-based 16-bit ids without dangling views or races
class SymbolRegistry {
public:
    static constexpr size_t kMaxSymbols = 65535;

private:
    mutable std::shared_mutex mutex_;
    // deque preserves element addresses on growth so string_view keys/returns never dangle
    std::deque<std::string> id_to_symbol_;
    std::unordered_map<std::string_view, uint16_t> symbol_to_id_;

public:
    SymbolRegistry() = default;
    SymbolRegistry(const SymbolRegistry&) = delete;
    SymbolRegistry& operator=(const SymbolRegistry&) = delete;
    SymbolRegistry(SymbolRegistry&&) = delete;
    SymbolRegistry& operator=(SymbolRegistry&&) = delete;

    // intern ticker string into a stable 0-based 16-bit identifier
    uint16_t intern(std::string_view symbol) {
        {
            std::shared_lock lock(mutex_);
            auto it = symbol_to_id_.find(symbol);
            if (it != symbol_to_id_.end()) {
                return it->second;
            }
        }

        std::unique_lock lock(mutex_);
        auto it = symbol_to_id_.find(symbol);
        if (it != symbol_to_id_.end()) {
            return it->second;
        }
        if (id_to_symbol_.size() >= kMaxSymbols) {
            throw std::runtime_error("SymbolRegistry capacity exceeded 65535 symbols");
        }
        uint16_t new_id = static_cast<uint16_t>(id_to_symbol_.size());
        id_to_symbol_.emplace_back(symbol);
        symbol_to_id_.emplace(std::string_view(id_to_symbol_.back()), new_id);
        return new_id;
    }

    // look up ticker string view by interned 16-bit identifier
    [[nodiscard]] std::string_view lookup(uint16_t id) const {
        std::shared_lock lock(mutex_);
        if (id >= id_to_symbol_.size()) {
            throw std::out_of_range("Invalid symbol id in SymbolRegistry");
        }
        return id_to_symbol_[id];
    }

    // safe noexcept lookup returning empty string view if not found
    [[nodiscard]] std::string_view symbol_of(uint16_t id) const noexcept {
        std::shared_lock lock(mutex_);
        if (id >= id_to_symbol_.size()) return {};
        return id_to_symbol_[id];
    }

    // look up existing id without interning; nullopt avoids collision with id 0
    [[nodiscard]] std::optional<uint16_t> find_id(std::string_view symbol) const noexcept {
        std::shared_lock lock(mutex_);
        auto it = symbol_to_id_.find(symbol);
        if (it == symbol_to_id_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    // number of registered symbols
    [[nodiscard]] size_t size() const noexcept {
        std::shared_lock lock(mutex_);
        return id_to_symbol_.size();
    }

    // reset symbol tables; clear views before destroying owned strings
    void clear() noexcept {
        std::unique_lock lock(mutex_);
        symbol_to_id_.clear();
        id_to_symbol_.clear();
    }
};

} // namespace curb
