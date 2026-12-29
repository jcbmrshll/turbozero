// One setting of a run: its name, where its value is, its range, and whether it may change while the
// run goes on.
#pragma once
#include <string>
#include <variant>
#include <vector>

#include "files.h"

struct Setting {
    std::string name;
    std::variant<int*, float*, std::string*> value;
    double least = 0, most = 0;
    bool live = false;

    std::string text() const {
        return std::visit([](auto* v) {
            if constexpr (std::is_same_v<decltype(v), std::string*>) return *v;
            else return shortest(*v);
        }, value);
    }
    void set(const std::string& text) const {
        std::visit([&](auto* v) {
            if constexpr (std::is_same_v<decltype(v), std::string*>) {
                *v = text;
            } else {
                auto number = *v;
                const char* end = text.data() + text.size();
                const auto [stop, error] = std::from_chars(text.data(), end, number);
                if (error != std::errc() || stop != end || !(number >= least && number <= most))
                    throw std::runtime_error(name + " can't be \"" + text + "\": it is a" +
                                             (std::is_same_v<decltype(number), int> ? " whole" : "") + " number from " +
                                             shortest(least) + " to " + shortest(most));
                *v = number;
            }
        }, value);
    }
};
