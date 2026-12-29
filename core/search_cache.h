// The network's answers for the positions it has seen lately. Games meet each other's positions, and
// their own again by another order of moves: in Connect Four nearly half of all.
//
// A position has one place, where a newer one that shares it takes over. So the memory is fixed: for
// 4096 games of Othello, 2^20 places of 288 bytes, or 300 MB.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "random.h"

template <class Input, class Answer>
class AnswerCache {
  public:
    explicit AnswerCache(size_t at_least) {
        while (size < at_least) size *= 2;
        entries.reset(static_cast<Entry*>(calloc(size, sizeof(Entry))));  // zeros, and no memory until it is used
    }

    void forget() { era++; }  // all of them: the network is another one

    // the one place where the answer for a position can be
    size_t place(const Input& input) const {
        uint64_t hash = 0;
        for (size_t at = 0; at < sizeof input; at += 8) {
            uint64_t word = 0;
            memcpy(&word, reinterpret_cast<const char*>(&input) + at, std::min<size_t>(8, sizeof input - at));
            hash = Random{hash ^ word}.next();
        }
        return hash & (size - 1);
    }
    const Answer* find(size_t place, const Input& input) const {
        const Entry& e = entries[place];
        return e.era == era && !memcmp(&e.input, &input, sizeof input) ? &e.answer : nullptr;
    }
    void put(size_t place, const Input& input, const Answer& answer) { entries[place] = {era, input, answer}; }

  private:
    struct Entry {
        uint32_t era;
        Input input;
        Answer answer;
    };
    struct Free {
        void operator()(Entry* p) const { free(p); }
    };
    size_t size = 1;
    uint32_t era = 1;
    std::unique_ptr<Entry[], Free> entries;
};
