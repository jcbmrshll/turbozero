// A run's files: the directory a dashboard reads, the weights each epoch publishes, and the state
// a run resumes from. All but the logs are written aside, then renamed: a reader never sees half.
//
//     config.json     the settings the run was started with
//     status          what it is doing ("epoch 3/200: training"), or how it ended ("finished")
//     metrics.jsonl   a line an epoch: {"step": 3, "time": 1765700000.2, "loss": 2.64, ...}
//     live            yours to write: settings to change at the next epoch, "name value" a line
//     changes.jsonl   what `live` changed, or the command line of a run that goes on, and when
//     from.json       of a run that began with --from: which run, after how many epochs, which settings differ
//     state           the newest save
//     trees           what was searched of its unfinished games, unless others play too. Without it, or with that of
//                     another save, the run goes on, but with other bits
//     states/         000400/state: the save after 400 epochs, by --keep-every. --from takes states/000400 too
//     weights/        000003.weights: the averaged weights after epoch 3
//     add             yours to write: numbers for the next line of metrics.jsonl, "name value" a line
//     play/           what passes between a learner and its players on other machines (exchange.h)
//
// A .weights file is a line of text for each tensor, "name dim dim ...", an empty line, then every
// tensor's numbers in that order, as little-endian float32. A normalization's statistics are named as
// its scale and offset are: stem.mean and stem.var beside stem.a and stem.b. In Python:
//
//     head, data = open(path, "rb").read().split(b"\n\n", 1)
//     data, at, tensors = np.frombuffer(data, "<f4"), 0, {}
//     for name, *shape in map(str.split, head.decode().split("\n")):
//         shape = [int(d) for d in shape]
//         tensors[name] = data[at : at + math.prod(shape)].reshape(shape)
//         at += math.prod(shape)
#pragma once
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "clock.h"
#include "gpu.h"

// the shortest text that reads back as the same number
template <class T>
std::string shortest(T value) {
    char text[64];
    return {text, std::to_chars(text, text + sizeof text, value).ptr};
}

inline std::string read_file(const std::string& path) {  // empty if there is none
    std::string text;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        char piece[1 << 16];
        while (const size_t n = fread(piece, 1, sizeof piece, f)) text.append(piece, n);
        fclose(f);
    }
    return text;
}

// A file that takes its place, and its name, once it is whole
class NewFile {
  public:
    explicit NewFile(const std::string& path) : path(path), file(fopen((path + ".part").c_str(), "wb")) {
        if (!file) throw std::runtime_error("can't write " + path + ".part");
    }
    NewFile(const NewFile&) = delete;
    ~NewFile() {
        if (file) fclose(file);
    }
    void write(const void* data, size_t size) { whole &= fwrite(data, 1, size, file) == size; }
    void place() {
        whole &= !fclose(file);
        file = nullptr;
        if (!whole) throw std::runtime_error("can't write all of " + path + ".part");
        std::filesystem::rename(path + ".part", path);
    }

  private:
    const std::string path;
    FILE* file;
    bool whole = true;
};
inline void replace_file(const std::string& path, const std::string& text) {
    NewFile file(path);
    file.write(text.data(), text.size());
    file.place();
}

// What a run goes on from. The same calls save it and load it, so that nothing is saved and then
// forgotten. Each array follows its name and size, which must be those asked for
class StateFile {
  public:
    StateFile(const std::string& path, bool saving) : saving(saving), path(path) {
        if (saving) to = std::make_unique<NewFile>(path);
        else if (!(from = fopen(path.c_str(), "rb"))) throw std::runtime_error("can't read " + path);
    }
    StateFile(const StateFile&) = delete;
    ~StateFile() {
        if (from) fclose(from);
    }
    const bool saving;

    template <class T>
    void operator()(const char* name, T* values, size_t n) {
        static_assert(std::is_trivially_copyable_v<T>);
        char label[64] = {}, found[64] = {};
        snprintf(label, sizeof label, "%s, %zu bytes", name, n * sizeof(T));
        if (saving) return to->write(label, sizeof label), to->write(values, n * sizeof(T));
        if (fread(found, 1, sizeof found, from) != sizeof found || memcmp(label, found, sizeof label))
            throw std::runtime_error(path + " was saved by another program, or an older version of this one: it has \"" + std::string(found, strnlen(found, 63)) +
                                     "\" where this program keeps \"" + label + "\"");
        if (fread(values, sizeof(T), n, from) != n) throw std::runtime_error(path + " is cut short");
    }
    template <class T>
    void on_gpu(const char* name, T* values, size_t n) {
        std::vector<T> host = saving ? to_host(values, n) : std::vector<T>(n);
        (*this)(name, host.data(), n);
        if (!saving) to_device(values, host.data(), n);
    }
    bool next_is(const char* name) {  // of a file that is read: for what not every save has
        char found[64] = {};
        const long at = ftell(from);
        const bool whole = fread(found, 1, sizeof found, from) == sizeof found;
        fseek(from, at, SEEK_SET);
        return whole && std::string(found, strnlen(found, sizeof found)).starts_with(std::string(name) + ", ");
    }
    void text(const char* name, std::string& text) {
        size_t size = text.size();
        (*this)("size of a text", &size, 1);
        text.resize(size);
        (*this)(name, text.data(), size);
    }
    void place() { to->place(); }  // a saved one is there from now on

  private:
    const std::string path;
    std::unique_ptr<NewFile> to;
    FILE* from = nullptr;
};

struct Tensor {
    std::string name;
    std::vector<int> shape;
    std::vector<float> values;
};
inline std::string weights_file(const std::vector<Tensor>& tensors) {  // what a .weights file has in it
    std::string file;
    for (const Tensor& t : tensors) {
        file += t.name;
        for (int d : t.shape) file += " " + std::to_string(d);
        file += "\n";
    }
    file += "\n";
    for (const Tensor& t : tensors) file.append(reinterpret_cast<const char*>(t.values.data()), t.values.size() * sizeof(float));
    return file;
}
inline void write_weights(const std::string& path, const std::vector<Tensor>& tensors) {
    replace_file(path, weights_file(tensors));
}
inline std::vector<Tensor> tensors_of(const std::string& file, const std::string& path) {
    const size_t head = file.find("\n\n");
    if (head == std::string::npos) throw std::runtime_error(path + " isn't a file of weights");
    std::vector<Tensor> tensors;
    std::istringstream lines(file.substr(0, head));
    size_t at = head + 2;
    for (std::string line; std::getline(lines, line);) {
        std::istringstream words(line);
        Tensor t;
        words >> t.name;
        size_t size = 1;
        for (int d; words >> d; size *= d) t.shape.push_back(d);
        if (at + size * sizeof(float) > file.size()) throw std::runtime_error(path + " is cut short");
        t.values.resize(size);
        memcpy(t.values.data(), &file[at], size * sizeof(float));
        at += size * sizeof(float);
        tensors.push_back(std::move(t));
    }
    return tensors;
}
inline std::vector<Tensor> read_weights(const std::string& path) { return tensors_of(read_file(path), path); }
// Fills in the values of `wanted`, found by name: `tensors`, from the file `path`, must be those and no other
inline void take_weights(std::vector<Tensor> tensors, const std::string& path, std::vector<Tensor>& wanted) {
    std::map<std::string, Tensor> found;
    for (Tensor& t : tensors) found[t.name] = std::move(t);
    for (Tensor& t : wanted) {
        const auto same = found.extract(t.name);
        if (!same) throw std::runtime_error(path + " has no " + t.name + ", which this network has");
        if (same.mapped().shape != t.shape)
            throw std::runtime_error(path + " has " + t.name + " in another shape than this network");
        t.values = std::move(same.mapped().values);
    }
    if (!found.empty()) throw std::runtime_error(path + " has " + found.begin()->first + ", which this network hasn't");
}
inline void read_weights(const std::string& path, std::vector<Tensor>& wanted) {
    take_weights(read_weights(path), path, wanted);
}

using Metrics = std::map<std::string, double>;

// a line of a .jsonl file: `fields` are JSON already
inline std::string in_quotes(const std::string& text) {
    std::ostringstream quoted;
    quoted << std::quoted(text);
    return quoted.str();
}
inline void append_row(const std::string& path, int step, const std::map<std::string, std::string>& fields) {
    char start[64];
    snprintf(start, sizeof start, "{\"step\": %d, \"time\": %.3f", step, unix_time());
    std::string row = start;
    for (const auto& [name, value] : fields) row += ", \"" + name + "\": " + value;
    FILE* f = fopen(path.c_str(), "a");
    if (!f) throw std::runtime_error("can't write " + path);
    fputs((row + "}\n").c_str(), f);
    fclose(f);
}
