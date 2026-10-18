#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <array>

namespace curb {

enum class MboAction : uint8_t {
    Unknown = 0,
    Add = 1,        
    Cancel = 2,     
    Modify = 3,     
    Execute = 4,    
    Trade = 5,      
    Reset = 6     
};

class MboActionMapping {
private:
    std::unordered_map<std::string, MboAction> string_map_;
    std::array<MboAction, 256> char_map_{};

public:
    MboActionMapping() {
        char_map_.fill(MboAction::Unknown);
        load_stockbit_preset();
        load_databento_preset();
        load_itch_preset();
    }

    void load_stockbit_preset() {
        // stockbit official status strings
        string_map_["ORDER_STATUS_OPEN"] = MboAction::Add;
        string_map_["ORDER_STATUS_NEW"] = MboAction::Add;
        string_map_["ORDER_STATUS_AMENDED"] = MboAction::Modify;
        string_map_["ORDER_STATUS_AMEND"] = MboAction::Modify;
        string_map_["ORDER_STATUS_FULL_MATCH"] = MboAction::Execute;
        string_map_["ORDER_STATUS_PARTIAL_MATCH"] = MboAction::Execute;
        string_map_["ORDER_STATUS_WITHDRAWN"] = MboAction::Cancel;
        string_map_["ORDER_STATUS_MATCHED"] = MboAction::Execute;
        string_map_["ORDER_STATUS_PARTIAL_MATCHED"] = MboAction::Execute;

        // common aliases tested in test_feeds.cpp
        string_map_["NEW"] = MboAction::Add;
        string_map_["AMMEND"] = MboAction::Modify;
        string_map_["WITHDRAW"] = MboAction::Cancel;
        string_map_["MATCH"] = MboAction::Execute;
    }

    void load_databento_preset() {
        char_map_[static_cast<uint8_t>('A')] = MboAction::Add;
        char_map_[static_cast<uint8_t>('C')] = MboAction::Cancel;
        char_map_[static_cast<uint8_t>('M')] = MboAction::Modify;
        char_map_[static_cast<uint8_t>('F')] = MboAction::Execute;
        char_map_[static_cast<uint8_t>('T')] = MboAction::Trade;
        char_map_[static_cast<uint8_t>('R')] = MboAction::Reset;
    }

    void load_itch_preset() {
        // nasdaq / us itch single byte actions
        char_map_[static_cast<uint8_t>('U')] = MboAction::Modify;
        char_map_[static_cast<uint8_t>('D')] = MboAction::Cancel;
        char_map_[static_cast<uint8_t>('X')] = MboAction::Cancel;
        char_map_[static_cast<uint8_t>('E')] = MboAction::Execute;
    }

    void register_action(const std::string& str, MboAction action) {
        string_map_[str] = action;
        if (str.size() == 1) {
            char_map_[static_cast<uint8_t>(str[0])] = action;
        }
    }

    // o(1) single-byte lookup
    MboAction decode(char c) const noexcept {
        return char_map_[static_cast<uint8_t>(c)];
    }

    // string dictionary lookup
    MboAction decode(const std::string& str) const {
        if (str.size() == 1) {
            MboAction act = char_map_[static_cast<uint8_t>(str[0])];
            if (act != MboAction::Unknown) return act;
        }
        auto it = string_map_.find(str);
        return (it != string_map_.end()) ? it->second : MboAction::Unknown;
    }
};

} // namespace curb