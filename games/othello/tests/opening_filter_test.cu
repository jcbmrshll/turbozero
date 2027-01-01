// precision: cpu
// Which openings start() can give too, self-play and distillation without them, and the option that says so.
// `classify` instead reads positions, "me opp" a line, and prints their classes: tests/test_opening_filter.py compares
// those with reachability.py's.
#include "../../../core/starts.h"
#include "../distill/dataset_loader.h"
#include "../opening_filter.h"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <thread>

using namespace othello::distill;
using othello::OpeningClass, othello::classify_opening, othello::is_ggs_reachable;

int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-88s %s\n", what, ok ? "ok" : "FAILED");
}
bool same(const Othello::State& a, const Othello::State& b) { return a.me == b.me && a.opp == b.opp && a.player == b.player; }
bool whole(const Othello::State& s) { return std::popcount(s.me | s.opp) == 12 && !(s.me & s.opp) && s.moves && !s.over; }

int classify_lines() {
    unsigned long long me, opp;
    while (scanf("%llu %llu", &me, &opp) == 2) printf("%d\n", int(classify_opening(me, opp)));
    return 0;
}

std::string refusal(const auto& act) {
    try {
        act();
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

void test_classes() {
    Random random{11};
    bool given = true, turned = true;
    int ood = 0;
    for (int i = 0; i < 20000; i++) {
        const Othello::State s = Othello::start(random);
        given &= is_ggs_reachable(s.me, s.opp);
    }
    check("all that start() gives counts as such", given);
    constexpr int OPENINGS = 20000;
    std::vector<Othello::Input> openings;
    for (int i = 0; i < OPENINGS; i++) openings.push_back(Othello::input(Othello::opening(random)));
    std::vector<OpeningClass> classes;
    for (const auto& x : openings) classes.push_back(classify_opening(x.me, x.opp)), ood += classes.back() != OpeningClass::IN_DIST;
    for (int i = 0; i < 2000; i++) {
        const Othello::Input t = Othello::turn(openings[i], 1 + i % 7);
        turned &= othello::OpeningClassifier{}(t.me, t.opp) == classes[i];
    }
    check("a position turned has the same class, in a classifier that hasn't seen it", turned);
    check("about half of the openings are out of its reach", ood > 0.44 * OPENINGS && ood < 0.52 * OPENINGS);
    std::atomic<int> wrong = 0;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&] {
            for (int i = 0; i < OPENINGS; i++) wrong += classify_opening(openings[i].me, openings[i].opp) != classes[i];
        });
    for (std::thread& t : threads) t.join();
    check("threads at once find the same", !wrong);
}

void test_self_play() {
    Random random{12};
    bool right = true;
    for (int i = 0; i < 20000; i++) {
        const Othello::State s = sample_ood_opening(random);
        right &= whole(s) && !is_ggs_reachable(s.me, s.opp);
    }
    check("openings drawn without start()'s have 12 discs, a move, and are none of those", right);

    Starts<Othello> starts;
    Random a{13}, b{13};
    bool as_before = !starts.opening_ood_only;
    for (int i = 0; i < 2000; i++)
        as_before &= same(starts.start(a), b.uniform() < 0.5f ? Othello::opening(b) : Othello::start(b));
    check("self-play has all openings unless it is set otherwise", as_before && a.state == b.state);

    const std::vector<Setting> list = starts.list();
    const auto setting = std::find_if(list.begin(), list.end(), [](const Setting& s) { return s.name == "opening_ood_only"; });
    check("the setting is there, and can change while a run goes on", setting != list.end() && setting->live);
    setting->set("1");
    check("it is 0 or 1", starts.opening_ood_only == 1 && !refusal([&] { setting->set("2"); }).empty());
    constexpr int GAMES = 40000;
    int ood = 0;
    for (int i = 0; i < GAMES; i++) {
        const Othello::State s = starts.start(random);
        ood += !is_ggs_reachable(s.me, s.opp);
    }
    check("with it, the share of games out of start()'s reach is opening_share", fabs(ood - 0.5 * GAMES) < 4.5 * sqrt(0.25 * GAMES));
}

void test_specs() {
    auto specs = parse_data_specs("dirA:0.45:ood,dirB:0.55");
    check("a filter after a ratio", specs.size() == 2 && specs[0].path == "dirA" && fabs(specs[0].ratio - 0.45) < 1e-9 &&
                                        specs[0].filter == OpeningFilter::OOD && specs[1].path == "dirB" &&
                                        fabs(specs[1].ratio - 0.55) < 1e-9 && specs[1].filter == OpeningFilter::ALL);
    specs = parse_data_specs("dirA:ood");
    check("and without one", specs.size() == 1 && specs[0].path == "dirA" && specs[0].ratio == 1 && specs[0].filter == OpeningFilter::OOD);
    specs = parse_data_specs("dirA:0.5,a:b/c,d:e:2");
    check("none, and colons in a path", specs[0].path == "dirA" && specs[0].filter == OpeningFilter::ALL && specs[1].path == "a:b/c" &&
                                            specs[2].path == "d:e" && specs[2].ratio == 2 * specs[1].ratio);
    bool all = true;
    for (int f = 0; f < 5; f++) all &= parse_data_specs(std::string("d:1:") + OPENING_FILTERS[f])[0].filter == OpeningFilter(f);
    check("each filter by its name", all);
    check("an unknown one is refused", refusal([] { parse_data_specs("dirA:0.45:odd"); }).find("unknown opening filter \"odd\"") == 0);
    check("so is a ratio of 0", !refusal([] { parse_data_specs("dirA:0:ood"); }).empty());
}

void test_loader() {
    // games of one position each, of every class in turn
    Random random{14};
    std::vector<Othello::Input> starts;
    while (starts.size() < 90) {
        const Othello::Input x = Othello::input(Othello::opening(random));
        if (classify_opening(x.me, x.opp) == OpeningClass(starts.size() % 3)) starts.push_back(x);
    }
    othello::Columns c;
    for (const Othello::Input& x : starts) {
        const Othello::State s = Othello::position(x.me, x.opp, 0);
        othello::add(c, "game_moves", uint8_t(1)), othello::add(c, "me", s.me), othello::add(c, "opp", s.opp), othello::add(c, "legal", s.moves);
        othello::add(c, "flags", uint8_t(FLAG_FULL)), othello::add(c, "action", uint8_t(std::countr_zero(s.moves))), othello::add(c, "margin", int8_t(0));
        for (int i = 0; i < std::popcount(s.moves); i++) othello::add(c, "visits", uint16_t(1));
    }
    const std::string path = std::filesystem::temp_directory_path() / ("opening_filter_test." + std::to_string(getpid()) + ".games");
    othello::write_columns(path, "file_games 90\n", c);

    LoaderConfig config;
    config.holdout_games = 30;
    const auto boards = [&](const DatasetLoader& l, bool holdout, size_t source = 0) {
        std::vector<std::pair<uint64_t, uint64_t>> all;
        const size_t n = holdout ? l.total_holdout_positions() : l.source_train_size(source);
        for (size_t i = 0; i < n; i++) {
            const RowView row = holdout ? l.holdout_row(i) : l.train_row(source, i);
            if (row.source_idx == source) all.push_back({row.me(), row.opp()});
        }
        return all;
    };
    bool right = true;
    for (int f = 0; f < 5; f++) {
        config.data = path + ":" + OPENING_FILTERS[f];
        const DatasetLoader loader(config);
        std::vector<std::pair<uint64_t, uint64_t>> train, holdout;
        for (size_t i = 0; i < starts.size(); i++)
            if (keeps(OpeningFilter(f), OpeningClass(i % 3))) (i < 60 ? train : holdout).push_back({starts[i].me, starts[i].opp});
        const SourceStats& st = loader.source_stats()[0];
        right &= boards(loader, false) == train && boards(loader, true) == holdout && st.train_games == train.size() && st.holdout_games == holdout.size();
        if (f) right &= st.kept_games == train.size() + holdout.size() && st.opening_games[0] == 30 && st.opening_games[1] == 30 && st.opening_games[2] == 30;
    }
    check("each filter keeps its games alone, and holds out of them those it would without", right);
    config.data = path + ":0.5:in_dist," + path + ":0.5:ood";
    const DatasetLoader both(config);
    check("two parts of one file", boards(both, false, 0).size() == 20 && boards(both, false, 1).size() == 40);
    config.data = "tests/data/000000.games:ood", config.holdout_games = 0;
    check("a source without such a game is refused", refusal([&] { DatasetLoader{config}; }).find("with the opening filter ood") != std::string::npos);
    std::filesystem::remove(path);
}

void test_non_flipsight() {
    check("flipsight_opening_set has exact 67,245 canonical openings", othello::flipsight_opening_set().size() == 67245);
    Random rng{21};
    bool all_fs = true;
    for (int i = 0; i < 5000; i++) {
        const Othello::State s = Othello::opening(rng);
        all_fs &= othello::is_flipsight_opening(s.me, s.opp);
    }
    check("every Othello::opening() draw is in flipsight_opening_set", all_fs);
    int ggs_in_fs = 0;
    for (int i = 0; i < 10000; i++) {
        const Othello::State s = Othello::start(rng);
        ggs_in_fs += othello::is_flipsight_opening(s.me, s.opp);
    }
    check("about 4-5% of Othello::start() draws overlap FlipSight", ggs_in_fs > 300 && ggs_in_fs < 600);
    bool none_fs = true;
    for (int i = 0; i < 5000; i++) {
        const Othello::State s = sample_non_flipsight_start(rng);
        none_fs &= whole(s) && !othello::is_flipsight_opening(s.me, s.opp);
    }
    check("sample_non_flipsight_start rejects all FlipSight overlap", none_fs);
    auto specs = parse_data_specs("fs:0.75,ggs:0.25:non_flipsight");
    check("non_flipsight filter parses cleanly", specs.size() == 2 && specs[0].filter == OpeningFilter::ALL &&
                                                     specs[1].filter == OpeningFilter::NON_FLIPSIGHT);
}

int main(int argc, char** argv) {
    if (argc > 1 && !strcmp(argv[1], "classify")) return classify_lines();
    test_classes();
    test_self_play();
    test_specs();
    test_loader();
    test_non_flipsight();
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}
