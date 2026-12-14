#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <list>
#include <unordered_map>
#include <vector>
#include <cstdint>
namespace py = pybind11;
using namespace pybind11::literals;
using Bytes = int64_t;
struct Tile {
    int expert, weight, m, n, rows, cols;
};
using Tiles = std::vector<Tile>;
int width(int k, int bk, int step) { return 32 * ((std::min(bk, k - step * bk) + 15) / 16); }

// Allocation and projection are part of the physical address. Hash collisions
// must never identify two panels, including when testing Graph recurrence.
using Key = std::array<int, 6>;
struct Hash {
    size_t operator()(const Key &key) const {
        size_t h = 0;
        for (auto v : key)
            h = h * 1000003 + v;
        return h;
    }
};
struct Packet {
    int worker, step, wait;
    double earliest;
    std::array<std::pair<Key, int>, 2> fills;
    int count;
    void reset(int w, int s, double at) {
        worker = w;
        step = s;
        wait = 1;
        earliest = at;
        count = 0;
    }
};
struct Panel {
    bool seen = false, pending = false;
    std::vector<Packet *> followers;
    double expires = 0;
    int previous = 0;
};
struct Role {
    Bytes requests = 0, hits = 0, merges = 0;
    double hbm = 0;
    py::dict report() const {
        double n = std::max<Bytes>(1, requests);
        return py::dict("requests"_a = requests, "hits"_a = hits, "merges"_a = merges,
                        "hbm_bytes"_a = hbm, "hits_fraction"_a = hits / n,
                        "merges_fraction"_a = merges / n);
    }
};
struct Counters {
    Role roles[2];
    Bytes l2 = 0, refills = 0, evictions = 0, rewritten = 0;
    double hbm = 0;
};
struct Cache {
    using Entries = std::list<std::tuple<Key, int, bool>>;
    Entries entries, snapshot;
    std::unordered_map<Key, Entries::iterator, Hash> index;
    std::unordered_map<Key, Panel, Hash> panels;
    Bytes limit, used = 0, dirty = 0, writeback = 0, revision = 0;
    Counters stats;
    int stage = 0, bank = 0, activation = 0, pending = 0;
    double first[2];
    Cache(Bytes capacity, double a, double b) : limit(capacity), first{a, b} {}
    void begin(int s, int b, int a) {
        if (pending || writeback)
            throw std::runtime_error("undrained cache");
        stage = s;
        bank = b;
        activation = a;
        stats = {};
        panels.clear();
    }
    Bytes signature() {
        if (entries != snapshot) {
            snapshot = entries;
            ++revision;
        }
        return revision;
    }
    Key output(const Tile &t) const { return {2, stage, t.expert, t.m, t.n, 0}; }
    bool touch(const Key &key) {
        auto it = index.find(key);
        if (it == index.end())
            return false;
        entries.splice(entries.end(), entries, it->second);
        return true;
    }
    void insert(const Key &key, int size, bool modified = false) {
        auto [it, added] = index.try_emplace(key);
        if (!added) {
            auto old = it->second;
            used -= std::get<1>(*old);
            if (std::get<2>(*old)) {
                dirty -= std::get<1>(*old);
                stats.rewritten += std::get<1>(*old);
            }
            entries.erase(old);
        }
        entries.emplace_back(key, size, modified);
        it->second = std::prev(entries.end());
        used += size;
        if (modified)
            dirty += size;
        while (used > limit) {
            auto &[victim, bytes, changed] = entries.front();
            ++stats.evictions;
            used -= bytes;
            if (changed) {
                dirty -= bytes;
                writeback += bytes;
            }
            index.erase(victim);
            entries.pop_front();
        }
    }
    double read(const Key &key, int bytes, Packet &packet, Panel &panel) {
        auto &role = stats.roles[key[0]];
        ++role.requests;
        stats.l2 += bytes;
        if (touch(key)) {
            ++role.hits;
            return 0;
        }
        if (panel.pending) {
            ++role.merges;
            panel.followers.push_back(&packet);
            ++packet.wait;
            return 0;
        }
        double miss = panel.seen ? 1 : first[key[0]];
        stats.refills += panel.seen;
        panel.seen = true;
        if (miss) {
            panel.pending = true;
            ++pending;
            packet.fills[packet.count++] = {key, bytes};
            stats.hbm += bytes * miss;
            role.hbm += bytes * miss;
        } else
            insert(key, bytes);
        return miss;
    }
    template <class Release> void filled(Packet &p, Release release) {
        for (int i = 0; i < p.count; ++i) {
            auto &[key, bytes] = p.fills[i];
            insert(key, bytes);
            auto &panel = panels.at(key);
            panel.pending = false;
            --pending;
            for (auto follower : panel.followers)
                release(*follower);
            panel.followers.clear();
        }
    }
    py::dict swiglu(const Tiles &old, const Tiles &next, int s, int k, int bk, int steps) {
        Bytes reads = 0;
        for (auto &t : old)
            if (!touch(output(t)))
                reads += 2 * t.rows * t.cols;
        for (auto &t : next)
            if (t.n == 0)
                for (int j = 0; j < steps; ++j)
                    insert({0, s, 0, t.expert, t.m, j}, width(k, bk, j) * t.rows, true);
        Bytes written = writeback;
        writeback = 0;
        return py::dict("hbm_read_bytes"_a = reads, "hbm_write_bytes"_a = written,
                        "dirty_resident_bytes"_a = dirty);
    }
    py::dict report() const {
        return py::dict("panels"_a =
                            py::dict("a"_a = stats.roles[0].report(), "b"_a = stats.roles[1].report()),
                        "resident_bytes"_a = used, "evictions"_a = stats.evictions,
                        "rewritten_bytes"_a = stats.rewritten);
    }
};
