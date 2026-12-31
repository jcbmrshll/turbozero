// precision: cpu
// Self-play's games that begin at positions from a file, or after moves from the usual one.
#include "../../../core/starts.h"
#include "../game.h"

#include <unistd.h>

#include <cstdio>

int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-72s %s\n", what, ok ? "ok" : "FAILED");
}
bool same(const Othello::State& a, const Othello::State& b) { return a.me == b.me && a.opp == b.opp && a.player == b.player; }

int main() {
    const std::string path = std::filesystem::temp_directory_path() / ("starts_test." + std::to_string(getpid()));
    auto write = [&](const std::vector<Othello::Input>& positions, size_t extra = 0) {
        std::string bytes(reinterpret_cast<const char*>(positions.data()), positions.size() * sizeof(positions[0]));
        replace_file(path, bytes + std::string(extra, 'x'));
    };
    auto refusal = [&](const std::string& file) -> std::string {
        Starts<Othello> starts;
        starts.file = file;
        try {
            starts.load();
            return "";
        } catch (const std::exception& e) {
            return e.what();
        }
    };

    // positions of 13 discs, which start() never gives
    Random random{3};
    std::vector<Othello::Input> positions;
    while (positions.size() < 50) {
        Othello::State s = Othello::start(random);
        Othello::play(s, __builtin_ctzll(s.moves));
        if (s.moves) positions.push_back(Othello::input(s));
    }
    write(positions);

    Starts<Othello> starts;
    check("half of the games have an opening, if nothing else is set", starts.openings == 0.5f);
    starts.openings = 0;
    starts.load();
    Random a{5}, b{5};
    bool plain = true;
    for (int i = 0; i < 1000; i++) plain &= same(starts.start(a), Othello::start(b));
    check("with neither a file nor openings all begin by start()", plain && a.state == b.state);

    starts.file = path, starts.share = 0.3f;
    starts.load();
    constexpr int GAMES = 20000;
    std::vector<int> times(positions.size());
    int others = 0, unknown = 0;
    for (int i = 0; i < GAMES; i++) {
        const Othello::State s = starts.start(random);
        if (__builtin_popcountll(s.me | s.opp) == 12) {
            others++;
            continue;
        }
        size_t row = 0;
        while (row < positions.size() && (positions[row].me != s.me || positions[row].opp != s.opp)) row++;
        if (row == positions.size() || s.player || !s.moves) unknown++;
        else times[row]++;
    }
    const double each = 0.3 * GAMES / positions.size();
    double spread = 0;
    for (int n : times) spread += (n - each) * (n - each) / each;  // chi squared, of 49 degrees
    check("the others are positions of the file as they are there", !unknown);
    check("their share is as set", fabs(others - 0.7 * GAMES) < 4.5 * sqrt(0.21 * GAMES));
    check("each comes as often", spread < 49 + 4.5 * sqrt(98));
    starts.share = 1;
    bool all = true;
    for (int i = 0; i < 1000; i++) {
        const Othello::State s = starts.start(random);
        all &= __builtin_popcountll(s.me | s.opp) == 13;
    }
    check("all of them, if so set", all);
    starts.file.clear(), starts.load();
    check("none again, once the setting is empty", __builtin_popcountll(starts.start(random).me) < 10 && same(starts.start(a = {7}), Othello::start(b = {7})));

    // openings, against the shares that games/othello/board.py's rules give with each move as likely
    constexpr uint64_t CORNERS = 0xc3c300000000c3c3, BOX = 0x00003c3c3c3c0000;
    int corner = 0, box = 0, few = 0, wrong = 0, open = 0, passes = 0;
    starts.openings = 1;
    for (int i = 0; i < 4 * GAMES; i++) {
        const Othello::State s = starts.start(random);
        const uint64_t all = s.me | s.opp;
        wrong += __builtin_popcountll(all) != 12 || !s.moves || s.over || s.player != !Othello::position(s.opp, s.me, 0).moves * s.player;
        passes += s.player;
        corner += !!(all & CORNERS), box += !(all & ~BOX), few += std::min(__builtin_popcountll(s.me), __builtin_popcountll(s.opp)) <= 3;
        open += __builtin_popcountll(s.moves);
    }
    const auto near = [&](double found, double share) { return fabs(found / (4 * GAMES) - share) < 4.5 * sqrt(share / (4 * GAMES)); };
    check("openings are 8 moves in, and a pass where one has to come", !wrong && near(passes, 0.00078));
    check("each move of them is as likely", near(corner, 0.2563) && near(box, 0.0198) && near(few, 0.0503) && fabs(double(open) / (4 * GAMES) - 7.5656) < 0.05);
    starts.openings = 0.5f, corner = 0;
    for (int i = 0; i < 4 * GAMES; i++) {
        const Othello::State s = starts.start(random);
        corner += !!((s.me | s.opp) & CORNERS);
    }
    check("half of the games have one, if so set, and the others begin as before", near(corner, 0.2563 / 2));

    const Othello::Input good = positions[0];
    write({good}, 5);
    check("a file cut off is refused", refusal(path).find("21 bytes") != std::string::npos);
    write({good, good, {good.me | (good.opp & -good.opp), good.opp}});
    check("one with two discs on a square, with its row", refusal(path).find("row 2 of " + path + " has two discs") != std::string::npos);
    write({good, {1, 0}});
    check("one without a move", refusal(path).find("row 1 of " + path + " has no move") != std::string::npos);
    write({});
    check("an empty one", refusal(path).find("no positions") != std::string::npos);
    std::filesystem::remove(path);
    check("and none", refusal(path).find("no positions") != std::string::npos);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
