#include "cache.hpp"
#include <pybind11/stl_bind.h>
PYBIND11_MAKE_OPAQUE(Tiles);
#include <cmath>
#include <deque>
#include <queue>
#include <limits>
constexpr double inf = std::numeric_limits<double>::infinity();

// Goals are cumulative. Every arrival reprices only unfinished service.
struct Link {
    struct Request {
        double goal;
        bool store;
        Packet *packet;
    };
    std::vector<double> rates, stores;
    std::deque<Request> queue;
    double last = 0, served = 0, rate = 0, submitted = 0, busy = 0, due = inf;
    size_t peak = 0;
    Link(py::dict curves, const char *name)
        : rates(curves[name].cast<std::vector<double>>()),
          stores(name == std::string("l2") ? curves["store"].cast<std::vector<double>>() : rates) {}
    void advance(double now) {
        if (now < last || now > due + 1e-8)
            throw std::runtime_error("skipped service event");
        if (!queue.empty()) {
            double dt = now - last;
            served += dt * rate;
            busy += dt;
        }
        last = now;
    }
    void schedule() {
        size_t n = queue.size();
        peak = std::max(peak, n);
        if (!n) {
            due = inf;
            return;
        }
        auto &head = queue.front();
        auto &curve = head.store ? stores : rates;
        rate = curve[std::min(n, curve.size() - 1)];
        due = last + std::max(0., head.goal - served) / rate;
    }
    void push(double now, double bytes, Packet *p, bool store = false) {
        if (!(bytes > 0 && std::isfinite(bytes)))
            throw std::invalid_argument("invalid packet");
        advance(now);
        submitted += bytes;
        queue.push_back({submitted, store, p});
        schedule();
    }
    Packet *pop() {
        advance(due);
        auto head = queue.front();
        served = head.goal;
        queue.pop_front();
        schedule();
        return head.packet;
    }
};

enum Kind { setup, copy, ready, mma_done, refilled, convert, scalar_store, store, retire };
constexpr const char *names[] = {"setup",   "copy",         "ready", "mma_done", "refilled",
                                 "convert", "scalar_store", "store", "retire"};
struct Event {
    double at;
    uint64_t order;
    Kind kind;
    int worker, step;
    bool operator<(const Event &b) const { return at == b.at ? order > b.order : at > b.at; }
};
struct Task {
    int tile = -1, step = 0, credits = 0;
    bool running = false;
    double free = 0, issue = 0, store_bytes = 0;
};
struct Ring {
    const Tiles &tiles;
    Cache &cache;
    Link l2, hbm;
    int capacity, depth, k, bk, steps, next, done = 0, active = 0, peak = 0, switches = 0;
    bool direct, production, w13, tx, trace;
    double setup_us, visit, readmit, tensor, sync, readout, prepare, refill, latency, extra, tma_speed,
        ep_speed;
    double merge_half = 0, store_fraction = 0, scatter = 0;
    double at = 0, scheduler_us = 0, tensor_us = 0, sync_us = 0, epilogue_us = 0, refill_us = 0,
           prepare_us = 0, scalar_us = 0;
    double first_wait = 0, store_wait = 0, merged = 0, requested = 0, forwarded = 0, store_l2 = 0;
    Bytes local_read = 0, local_write = 0, global_store = 0;
    std::vector<Task> tasks;
    // A slot remains pinned until both links and all merged dependencies
    // finish, then its MMA releases the credit for step + depth.
    std::vector<Packet> packets;
    std::vector<char> ready_slots;
    std::vector<double> wait, endings;
    std::priority_queue<Event> events;
    uint64_t order = 0;
    py::list timeline, retires;
    Ring(const Tiles &tiles, Cache &cache, py::dict curves, py::dict c, py::dict params, bool trace)
        : tiles(tiles), cache(cache), l2(curves, "l2"), hbm(curves, "hbm"),
          capacity(c["capacity"].cast<int>()), depth(c["depth"].cast<int>()), k(c["k"].cast<int>()),
          bk(c["bk"].cast<int>()), steps(c["steps"].cast<int>()), next(capacity),
          direct(c["direct"].cast<bool>()), production(c["production"].cast<bool>()),
          w13(c["w13"].cast<bool>()), tx(params.size() != 0), trace(trace),
          setup_us(c["setup"].cast<double>()), visit(c["visit"].cast<double>()),
          readmit(c["readmit"].cast<double>()), tensor(c["tensor"].cast<double>()),
          sync(c["sync"].cast<double>()), readout(c["readout"].cast<double>()),
          prepare(c["prepare"].cast<double>()), refill(c["refill"].cast<double>()),
          latency(c["latency"].cast<double>()), extra(c["extra"].cast<double>()),
          tma_speed(c["tma_speed"].cast<double>()), ep_speed(c["ep_speed"].cast<double>()) {
        if (capacity <= 0 || size_t(capacity) > tiles.size() || depth <= 0 || depth > 64 || steps <= 0 ||
            bk <= 0 || k <= 0 || l2.rates.size() < 2 || l2.stores.size() < 2 || hbm.rates.size() < 2)
            throw std::invalid_argument("invalid ring");
        if (tx) {
            merge_half = params["merge_half_bytes"].cast<double>();
            store_fraction = params["store_fraction"].cast<double>();
            scatter = params["scatter_bytes_per_us"].cast<double>();
        }
        tasks.resize(capacity);
        packets.resize(capacity * depth);
        ready_slots.resize(packets.size());
        wait.resize(capacity);
        endings.resize(capacity);
    }
    void send(double time, Kind kind, int w, int step = -1) {
        events.push({time, order++, kind, w, step});
    }
    py::dict record(const char *name, int w, int step = -1) {
        py::dict r("time_us"_a = at, "kind"_a = name, "worker"_a = w, "tile"_a = tasks[w].tile,
                   "step"_a = step);
        timeline.append(r);
        return r;
    }
    void start(int w, int i) {
        if (i >= int(tiles.size()))
            return;
        ++active;
        auto &t = tasks[w];
        bool admit = direct || i == w;
        switches += t.tile >= 0 && tiles[t.tile].expert != tiles[i].expert;
        scheduler_us += visit;
        double admission = admit ? setup_us : 0;
        if (direct && i != w)
            admission += readmit;
        t = Task{};
        t.tile = i;
        t.free = at + visit + admission;
        if (trace) {
            auto r = record(admit ? "admit" : "visit", w);
            r["expert"] = tiles[i].expert;
            r["setup_us"] = t.free - at;
        }
        send(t.free, setup, w);
    }
    int slot(int w, int s) const { return w * depth + s % depth; }
    void issue(int w) {
        auto &t = tasks[w];
        auto &bit = ready_slots[slot(w, t.step)];
        if (t.running || !bit)
            return;
        bit = 0;
        t.running = true;
        wait[w] += at - t.free;
        if (!t.step)
            first_wait += at - t.free;
        tensor_us += tensor;
        sync_us += sync;
        double end = at + (tensor + sync);
        if (trace)
            record("mma", w, t.step)["end_us"] = end;
        send(end, mma_done, w, t.step);
    }
    void release(Packet &p) {
        if (--p.wait == 0)
            send(std::max(at, p.earliest), ready, p.worker, p.step);
    }
    void transfer(int w, int step) {
        auto &t = tasks[w];
        auto &tile = tiles[t.tile];
        if (++t.credits > depth)
            throw std::runtime_error("ring overwrite");
        peak = std::max(peak, t.credits);
        auto &p = packets[slot(w, step)];
        p.reset(w, step, at);
        int bytes = width(k, bk, step), a = bytes * tile.rows, b = bytes * tile.cols;
        Key ka = {0, cache.stage, cache.activation, tile.expert, tile.m, step};
        Key kb = {1, cache.stage, cache.bank, tile.weight, tile.n, step};
        auto &panel = cache.panels[ka];
        double ma = cache.read(ka, a, p, panel), mb = cache.read(kb, b, p, cache.panels[kb]);
        double size = a + b, dram = a * ma + b * mb, miss = 1 - (1 - ma) * (1 - mb);
        double floor = (latency + miss * extra) / tma_speed;
        p.earliest += std::max(0., floor - (step >= depth ? refill : 0.));
        if (tx) {
            if (at < panel.expires) {
                double outstanding = double(active) * a / std::max(1, std::abs(t.tile - panel.previous));
                double reduction = a * outstanding / (outstanding + merge_half);
                merged += reduction;
                size -= reduction;
            } else
                panel.expires = at + floor;
            panel.previous = t.tile;
            requested += size;
            forwarded += dram / 2;
        }
        l2.push(at, size, &p);
        if (dram) {
            ++p.wait;
            hbm.push(at, dram, &p);
        }
        if (trace) {
            auto r = record("copy", w, step);
            r["l2_bytes"] = size;
            r["hbm_bytes"] = dram;
            r["occupied"] = t.credits;
        }
    }
    void finish(Link &link) {
        at = link.due;
        auto p = link.pop();
        if (!p)
            return;
        int w = p->worker;
        if (p->step < 0) {
            int i = tasks[w].tile;
            Key key = tx ? cache.output(tiles[i]) : Key{2, 0, i, 0, 0, 0};
            cache.insert(key, -p->step, true);
            if (tx) {
                store_wait += std::max(0., at - p->earliest);
                if (trace)
                    record("store_complete", w);
            }
            send(std::max(p->earliest, at), retire, w);
        } else {
            if (&link == &hbm)
                cache.filled(*p, [this](Packet &x) { release(x); });
            if (trace)
                record(&link == &hbm ? "hbm_done" : "l2_done", w, p->step);
            release(*p);
        }
        if (cache.writeback) {
            hbm.push(at, cache.writeback, nullptr, true);
            cache.writeback = 0;
        }
    }
    void process(Event e) {
        at = e.at;
        int w = e.worker, s = e.step;
        auto &t = tasks[w];
        auto &tile = tiles[t.tile];
        int payload = 2 * tile.rows * tile.cols;
        if (trace && e.kind != copy) {
            if (e.kind == store || e.kind == convert || e.kind == scalar_store)
                record(names[e.kind], w)["payload_bytes"] = s;
            else
                record(names[e.kind], w, s);
        }
        switch (e.kind) {
        case setup:
            for (int j = 0; j < std::min(depth, steps); ++j)
                send(at, copy, w, j);
            break;
        case copy:
            transfer(w, s);
            break;
        case ready:
            ready_slots[slot(w, s)] = 1;
            issue(w);
            break;
        case mma_done:
            ++t.step;
            --t.credits;
            if (s + depth < steps && refill) {
                refill_us += refill;
                send(at + refill, refilled, w, s + depth);
                break;
            }
            t.running = false;
            t.free = at;
            if (s + depth < steps)
                send(at, copy, w, s + depth);
            if (t.step < steps)
                issue(w);
            else if (tx) {
                epilogue_us += readout;
                if (trace)
                    record("readout", w)["end_us"] = at + readout;
                send(at + readout, convert, w, payload);
            } else {
                double duration = production ? readout : readout + prepare;
                epilogue_us += duration;
                send(at + duration, store, w, production && w13 ? payload / 2 : payload);
            }
            break;
        case refilled:
            t.running = false;
            t.free = at;
            send(at, copy, w, s);
            issue(w);
            break;
        case convert: {
            if (tile.cols % 8)
                throw std::invalid_argument("unaligned fixed output");
            int sectors = tile.rows * (tile.cols / 8) * 64;
            int load = 128 * 36 + ((tile.rows + 1) / 2) * 16 * 32, spill = 128 * (256 + 28);
            t.store_bytes = sectors * store_fraction;
            t.issue = sectors / scatter / ep_speed;
            local_read += load;
            local_write += spill;
            global_store += sectors;
            store_l2 += t.store_bytes;
            prepare_us += prepare;
            scalar_us += t.issue;
            l2.push(at, load, nullptr);
            l2.push(at, spill, nullptr, true);
            send(at + prepare, scalar_store, w, s);
            break;
        }
        case scalar_store:
        case store: {
            auto &p = packets[slot(w, 0)];
            p.reset(w, -s, at + t.issue);
            l2.push(at, tx ? t.store_bytes : s, &p, true);
            break;
        }
        case retire:
            if (t.credits || t.step != steps)
                throw std::runtime_error("premature release");
            --active;
            ++done;
            endings[w] = at;
            if (trace)
                retires.append(py::dict("tile"_a = t.tile, "worker"_a = w, "retire_us"_a = at,
                                        "busy_after"_a = active));
            start(w, direct ? next++ : t.tile + capacity);
            break;
        }
    }
    void run() {
        for (int w = 0; w < capacity; ++w)
            start(w, w);
        while (!events.empty() || !l2.queue.empty() || !hbm.queue.empty()) {
            // Exact tie order: HBM, L2, then heap insertion order.
            Link &link = hbm.due <= l2.due ? hbm : l2;
            if (link.due < inf && (events.empty() || link.due <= events.top().at))
                finish(link);
            else {
                if (events.empty())
                    throw std::runtime_error("non-finite service");
                auto e = events.top();
                events.pop();
                process(e);
            }
        }
        if (done != int(tiles.size()) || active || cache.pending)
            throw std::runtime_error("deadlock or leaked resource");
    }
    py::dict result() {
        auto &c = cache.stats;
        py::dict service("scheduler"_a = scheduler_us, "tensor"_a = tensor_us, "sync"_a = sync_us,
                         "epilogue"_a = epilogue_us);
        if (refill_us)
            service["refill"] = refill_us;
        if (tx) {
            service["convert_and_prepare"] = prepare_us;
            service["scalar_issue"] = scalar_us;
        }
        py::dict resources("l2_read_bytes"_a = c.l2, "hbm_read_bytes"_a = c.hbm,
                           "service_us"_a = service, "weight_hbm_bytes"_a = c.roles[1].hbm,
                           "merged_reads"_a = c.roles[0].merges + c.roles[1].merges,
                           "cache_hits"_a = c.roles[0].hits + c.roles[1].hits, "refills"_a = c.refills,
                           "dirty_resident_bytes"_a = cache.dirty,
                           "peak_packets"_a = py::dict("l2"_a = l2.peak, "hbm"_a = hbm.peak),
                           "device_busy_us"_a = py::dict("l2"_a = l2.busy, "hbm"_a = hbm.busy));
        py::dict counters("copy"_a = requested, "forwarded"_a = forwarded, "merged"_a = merged,
                          "local_read"_a = local_read, "local_write"_a = local_write,
                          "global_store"_a = global_store, "store_l2"_a = store_l2);
        return py::dict("at"_a = at, "resources"_a = resources, "counters"_a = counters,
                        "served"_a = py::make_tuple(l2.served, hbm.served), "switches"_a = switches,
                        "peak"_a = peak, "wait"_a = wait, "endings"_a = endings,
                        "first_wait"_a = first_wait, "store_wait"_a = store_wait, "trace"_a = retires,
                        "timeline"_a = timeline);
    }
};
#include "wave.hpp"
PYBIND11_MODULE(_native, m) {
    m.def("reserve", &reserve);
    m.def("blocks", &blocks);
    m.def("geometry", &geometry);
    m.def("costs", &costs);
    m.attr("abi") = 1;
    py::class_<Tiles>(m, "Tiles").def(py::init([](std::vector<std::array<int, 6>> rows) {
        Tiles out;
        out.reserve(rows.size());
        for (auto &a : rows)
            out.push_back({a[0], a[1], a[2], a[3], a[4], a[5]});
        return out;
    }));
    py::class_<Cache>(m, "Cache")
        .def(py::init<Bytes, double, double>())
        .def("begin", &Cache::begin)
        .def("signature", &Cache::signature)
        .def("swiglu", &Cache::swiglu)
        .def("report", &Cache::report)
        .def_readonly("dirty", &Cache::dirty);
    m.def("execute", [](const Tiles &tiles, Cache &cache, py::dict curves, py::dict c, py::dict params,
                        bool trace) {
        Ring ring(tiles, cache, curves, c, params, trace);
        ring.run();
        return ring.result();
    });
}
