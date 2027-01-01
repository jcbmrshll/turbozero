// A file of a dataset: whole games, and all that their searches found. dataset.py reads and checks them, and says what
// each column is. generate.cuh makes them.
//
// A file is text, then the columns' numbers. The text has a line "name value" for each setting they were made by, an
// empty line, a line "name type count width" for each column, and another empty line. The columns follow in that order,
// `count` rows of `width` little-endian numbers each. The first starts at the next multiple of 64 bytes, and so
// does each one after it. Types are numpy's: u1, i1, u2, f2, f4, u8.
#pragma once
#if __has_include(<cuda_fp16.h>)
#include <cuda_fp16.h>
#else
struct __half;  // files can be read without CUDA's headers
#endif

#include <map>
#include <string>
#include <vector>

#include "../../core/files.h"

namespace othello {
struct Column {
    std::string type;
    size_t width = 1;
    std::string bytes;
};
using Columns = std::map<std::string, Column>;

template <class T>
constexpr const char* TYPE_NAME = std::is_same_v<T, uint8_t>    ? "u1"
                                  : std::is_same_v<T, int8_t>   ? "i1"
                                  : std::is_same_v<T, uint16_t> ? "u2"
                                  : std::is_same_v<T, __half>   ? "f2"
                                  : std::is_same_v<T, float>    ? "f4"
                                  : std::is_same_v<T, uint64_t> ? "u8"
                                                                : nullptr;

// Adds a row to a column, which is made by its first
template <class T>
void add_row(Columns& columns, const std::string& name, const T* values, size_t width) {
    Column& c = columns.try_emplace(name, Column{TYPE_NAME<T>, width, {}}).first->second;
    if (c.type != TYPE_NAME<T> || c.width != width) throw std::logic_error("column " + name + " has another type");
    c.bytes.append(reinterpret_cast<const char*>(values), width * sizeof(T));
}
template <class T>
void add(Columns& columns, const std::string& name, T value) { add_row(columns, name, &value, 1); }

inline size_t padded(size_t size) { return (size + 63) / 64 * 64; }

inline void write_columns(const std::string& path, const std::string& settings, const Columns& columns) {
    std::string head = settings + "\n";
    for (const auto& [name, c] : columns)
        head += name + " " + c.type + " " + std::to_string(c.bytes.size() / c.width / (c.type[1] - '0')) + " " + std::to_string(c.width) + "\n";
    head += "\n";
    head.resize(padded(head.size()));
    NewFile file(path);
    file.write(head.data(), head.size());
    for (const auto& [name, c] : columns) {
        const std::string rest(padded(c.bytes.size()) - c.bytes.size(), '\0');
        file.write(c.bytes.data(), c.bytes.size()), file.write(rest.data(), rest.size());
    }
    file.place();
}
}  // namespace othello
