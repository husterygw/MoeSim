#pragma once
// Homogeneous low-precision wave. Keep the same arithmetic order as reserve,
// including the idle split-K partner on the last round.
py::tuple reserve(py::dict terms, py::dict work, double start, bool trace) {
    int steps = work["steps"].cast<int>(), depth = work["depth"].cast<int>();
    if (steps <= 0 || depth <= 0)
        throw std::invalid_argument("invalid wave dimensions");
    std::vector<double> slots(depth, start);
    double service = start, mma = start, wait = 0;
    double cost = std::max({terms["l2"].cast<double>(), terms["hbm"].cast<double>(),
                            terms["gather"].cast<double>()}) /
                  steps;
    double latency = terms["ready"].cast<double>() / std::ceil(double(steps) / depth);
    double compute = terms["tensor"].cast<double>() / steps;
    py::list timeline;
    for (int i = 0; i < steps; ++i) {
        int pos = i % depth;
        double issue = std::max(service, slots[pos]);
        service = issue + cost;
        double ready_at = std::max(service, issue + latency);
        double consume = std::max(ready_at, mma);
        wait += consume - mma;
        mma = consume + compute;
        slots[pos] = mma;
        if (trace)
            timeline.append(py::dict("step"_a = i, "slot"_a = pos, "issue_us"_a = issue,
                                     "ready_us"_a = ready_at, "mma_us"_a = consume,
                                     "release_us"_a = mma));
    }
    return py::make_tuple(mma, timeline, wait);
}

// Materialize just the active block counts, in original expert order.
py::list blocks(py::sequence rows, int size) {
    if (size <= 0)
        throw std::invalid_argument("invalid block size");
    py::list result;
    for (auto item : rows) {
        auto x = py::cast<Bytes>(item);
        if (x)
            result.append(Bytes(std::ceil(double(x) / size)));
    }
    return result;
}
py::list costs(double panel, double cold, py::list counts) {
    py::list values(counts.size());
    size_t i = 0;
    for (auto n : counts)
        values[i++] = std::max(panel * py::cast<Bytes>(n), cold);
    return values;
}

// One integer pass for both projection_demand and packing. For wide
// NVFP4 count pairs of matching remainders, including each CTA itself.
py::tuple geometry(py::sequence hist, int block, bool wide) {
    if (block <= 0)
        throw std::invalid_argument("invalid tile");
    Bytes active = 0, rows = 0, count = 0, masked = 0;
    std::vector<Bytes> tails(wide ? block : 0);
    for (auto item : hist) {
        auto value = py::cast<Bytes>(item);
        if (!value)
            continue;
        ++active;
        rows += value;
        count += Bytes(std::ceil(double(value) / block));
        if (wide && value % block)
            ++tails.at(value % block);
    }
    for (size_t i = 1; i < tails.size(); ++i)
        masked += (block - i) * tails[i] * tails[i];
    return py::make_tuple(active, rows, count, masked);
}
