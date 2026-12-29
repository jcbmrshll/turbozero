// Files: .npz archives as numpy writes and donnager reads them, self-play shards, and
// writing a file whole or not at all.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "layout.h"

struct Array {
    std::string type;  // numpy's, e.g. "<f4"
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    int64_t size() const;
    const float* f32() const;  // checked to be "<f4"
    template <class T>
    const T* as() const {
        return reinterpret_cast<const T*>(bytes.data());
    }
};

// Arrays in the order they were added, as an uncompressed .npz
class NpzWriter {
  public:
    void add(const std::string& name, const char* type, const std::vector<int64_t>& shape, const void* data);
    void add(const std::string& name, const std::vector<int64_t>& shape, const float* data) {
        add(name, "<f4", shape, data);
    }
    void scalar(const std::string& name, int64_t value) { add(name, "<i8", {}, &value); }
    std::vector<uint8_t> finish();  // the archive; the writer is then empty

  private:
    std::vector<uint8_t> out_, directory_;
    int entries_ = 0;
};

std::map<std::string, Array> read_npz(const std::string& path);  // stored or deflated

// The samples of a .tzs.zst shard, and its header's created_at; throws if it isn't whole
struct Shard {
    std::string path;  // relative to the run's shards directory
    double created_at = 0;
    std::vector<SelfplaySample> samples;
};
Shard decode_shard(const std::string& path, const std::vector<uint8_t>& data);

std::vector<uint8_t> read_file(const std::string& path);
void write_atomic(const std::string& path, const void* data, size_t size);
