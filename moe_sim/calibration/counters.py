"""Nsight Compute observations for fixed templates and NVFP4 projections."""

import csv


METRICS = ("dram__bytes_read.sum", "lts__t_sectors_op_read.sum", "smsp__inst_executed_pipe_tensor.sum")


def extract_counters(cases, path):
    launches = {}
    with open(path, encoding="utf-8") as stream:
        for row in csv.DictReader(line for line in stream if line.startswith('"')):
            launch = launches.setdefault(row["ID"], {"symbol": row["Kernel Name"], "metrics": {}})
            value = row["Metric Value"].replace(",", "")
            launch["metrics"][row["Metric Name"]] = (
                float(value) if row["Metric Unit"] == "%" else int(value)
            )
    kernels = list(launches.values())
    if len(kernels) != 2 * len(cases):
        raise ValueError("expected two profiled MoE projections per counter case")
    return [row | {"projections": kernels[2 * index : 2 * index + 2]} for index, row in enumerate(cases)]
