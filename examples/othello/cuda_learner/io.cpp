#include "io.h"

#include <zlib.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

// libzstd's stable C interface: Ubuntu ships the library without its header
extern "C" {
size_t ZSTD_decompress(void* dst, size_t capacity, const void* src, size_t size);
unsigned ZSTD_isError(size_t code);
}

int64_t Array::size() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

const float* Array::f32() const {
    if (type != "<f4") throw std::runtime_error("an array is " + type + ", not <f4");
    return as<float>();
}

namespace {
void put(std::vector<uint8_t>& v, uint64_t x, int bytes) {
    for (int i = 0; i < bytes; i++) v.push_back(uint8_t(x >> (8 * i)));
}
uint64_t get(const std::vector<uint8_t>& v, size_t at, int bytes) {
    if (at + bytes > v.size()) throw std::runtime_error("a file is cut short");
    uint64_t x = 0;
    for (int i = 0; i < bytes; i++) x |= uint64_t(v[at + i]) << (8 * i);
    return x;
}
int item_size(const std::string& type) { return atoi(type.c_str() + 2); }
}  // namespace

void NpzWriter::add(const std::string& name, const char* type, const std::vector<int64_t>& shape, const void* data) {
    std::string header = std::string("{'descr': '") + type + "', 'fortran_order': False, 'shape': (";
    int64_t n = 1;
    for (size_t i = 0; i < shape.size(); i++) {
        header += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
        n *= shape[i];
    }
    header += "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    std::vector<uint8_t> npy = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    put(npy, header.size(), 2);
    npy.insert(npy.end(), header.begin(), header.end());
    const size_t bytes = size_t(n) * item_size(type), size = npy.size() + bytes;
    if (out_.size() + size >= 0xffffffffull) throw std::runtime_error("an .npz over 4 GB");
    uint32_t crc;
    crc = crc32(0, npy.data(), npy.size());
    crc = crc32_z(crc, static_cast<const uint8_t*>(data), bytes);
    const std::string file = name + ".npy";
    const uint32_t offset = out_.size();
    // the fields a local header and the directory's entry share
    auto common = [&](std::vector<uint8_t>& v) {
        put(v, 20, 2);  // the version needed to read it
        put(v, 0, 2), put(v, 0, 2), put(v, 0, 2), put(v, 0x21, 2);  // no flags, stored, 1980-01-01
        put(v, crc, 4), put(v, size, 4), put(v, size, 4), put(v, file.size(), 2), put(v, 0, 2);
    };
    put(out_, 0x04034b50, 4);
    common(out_);
    out_.insert(out_.end(), file.begin(), file.end());
    out_.insert(out_.end(), npy.begin(), npy.end());
    const uint8_t* d = static_cast<const uint8_t*>(data);
    out_.insert(out_.end(), d, d + bytes);
    put(directory_, 0x02014b50, 4), put(directory_, 20, 2);
    common(directory_);
    put(directory_, 0, 2), put(directory_, 0, 2), put(directory_, 0, 2), put(directory_, 0, 4);
    put(directory_, offset, 4);
    directory_.insert(directory_.end(), file.begin(), file.end());
    entries_++;
}

std::vector<uint8_t> NpzWriter::finish() {
    const uint32_t at = out_.size(), size = directory_.size();
    out_.insert(out_.end(), directory_.begin(), directory_.end());
    put(out_, 0x06054b50, 4), put(out_, 0, 4), put(out_, entries_, 2), put(out_, entries_, 2);
    put(out_, size, 4), put(out_, at, 4), put(out_, 0, 2);
    std::vector<uint8_t> whole = std::move(out_);
    out_.clear(), directory_.clear(), entries_ = 0;
    return whole;
}

std::map<std::string, Array> read_npz(const std::string& path) {
    const std::vector<uint8_t> f = read_file(path);
    if (f.size() < 22) throw std::runtime_error(path + " isn't an .npz");
    size_t end = f.size() - 22;
    if (get(f, end, 4) != 0x06054b50) throw std::runtime_error(path + " isn't an .npz");
    size_t entry = get(f, end + 16, 4);
    std::map<std::string, Array> arrays;
    for (int left = get(f, end + 10, 2); left > 0; left--) {
        const int method = get(f, entry + 10, 2);
        const size_t packed = get(f, entry + 20, 4), size = get(f, entry + 24, 4);
        const size_t name_size = get(f, entry + 28, 2);
        const size_t local = get(f, entry + 42, 4);
        std::string name(f.begin() + entry + 46, f.begin() + entry + 46 + name_size);
        name.resize(name.size() - 4);  // .npy
        entry += 46 + name_size + get(f, entry + 30, 2) + get(f, entry + 32, 2);
        const size_t data = local + 30 + get(f, local + 26, 2) + get(f, local + 28, 2);
        if (data + packed > f.size()) throw std::runtime_error(path + " is cut short");
        std::vector<uint8_t> npy(size);
        if (method == 0) {
            memcpy(npy.data(), &f[data], size);
        } else {
            z_stream z{};
            inflateInit2(&z, -MAX_WBITS);
            z.next_in = const_cast<uint8_t*>(&f[data]), z.avail_in = packed;
            z.next_out = npy.data(), z.avail_out = size;
            const int code = inflate(&z, Z_FINISH);
            inflateEnd(&z);
            if (code != Z_STREAM_END) throw std::runtime_error(path + ": " + name + " is corrupt");
        }
        const size_t header_size = get(npy, 8, 2);
        const std::string header(npy.begin() + 10, npy.begin() + 10 + header_size);
        Array a;
        const size_t type = header.find("'descr': '") + 10, shape = header.find("'shape': (") + 10;
        a.type = header.substr(type, header.find('\'', type) - type);
        for (size_t i = shape; header[i] != ')';) {
            if (header[i] >= '0' && header[i] <= '9') {
                size_t used;
                a.shape.push_back(std::stoll(header.substr(i), &used));
                i += used;
            } else {
                i++;
            }
        }
        a.bytes.assign(npy.begin() + 10 + header_size, npy.end());
        if (int64_t(a.bytes.size()) != a.size() * item_size(a.type))
            throw std::runtime_error(path + ": " + name + " isn't the size its header says");
        arrays[name] = std::move(a);
    }
    return arrays;
}

Shard decode_shard(const std::string& path, const std::vector<uint8_t>& data) {
    if (data.size() < 8 || memcmp(data.data(), "TZS1", 4)) throw std::runtime_error("not a shard");
    const size_t header_size = get(data, 4, 4), body = 8 + header_size;
    if (body > data.size()) throw std::runtime_error("a shard's header is cut short");
    const std::string header(data.begin() + 8, data.begin() + body);
    // the header is Python's json.dumps of flat fields: these two are found by their names
    auto number = [&](const char* name) {
        const size_t at = header.find(std::string("\"") + name + "\":");
        if (at == std::string::npos) throw std::runtime_error(std::string("a shard without ") + name);
        return atof(header.c_str() + at + strlen(name) + 3);
    };
    Shard s;
    s.path = path;
    s.created_at = number("created_at");
    s.samples.resize(size_t(number("num_samples")));
    const size_t want = s.samples.size() * sizeof(SelfplaySample);
    const size_t got = ZSTD_decompress(s.samples.data(), want, &data[body], data.size() - body);
    if (ZSTD_isError(got) || got != want) throw std::runtime_error("a shard's samples aren't whole");
    return s;
}

std::vector<uint8_t> read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("can't open " + path);
    std::vector<uint8_t> data(std::filesystem::file_size(path));
    const size_t got = fread(data.data(), 1, data.size(), f);
    fclose(f);
    if (got != data.size()) throw std::runtime_error("can't read " + path);
    return data;
}

void write_atomic(const std::string& path, const void* data, size_t size) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    const std::string part = path + ".part";
    FILE* f = fopen(part.c_str(), "wb");
    if (!f) throw std::runtime_error("can't write " + part);
    const bool wrote = fwrite(data, 1, size, f) == size;
    if (fclose(f) || !wrote) throw std::runtime_error("can't write " + part);
    std::filesystem::rename(part, path);
}
