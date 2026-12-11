"""Read archived geometry separately from paired end-to-end timings."""

from collections import Counter
from pathlib import Path

from moe_sim.microarch import file_digest


PROJECTION = ["framework", "version", "device", "op_name", "kernel_source", "moe_dtype", "num_tokens",
              "hidden_size", "inter_size", "topk", "num_experts", "moe_tp_size", "moe_ep_size", "distribution"]
SHAPE_KEYS = ("hidden_size", "inter_size", "num_experts", "topk")


def archive_geometry(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=PROJECTION,
                          filters=[("moe_tp_size", "=", 1), ("moe_ep_size", "=", 1)])
    rows = table.to_pylist()
    geometry = Counter(tuple(row[key] for key in SHAPE_KEYS) for row in rows)
    return {"archive": Path(path).name, "sha256": file_digest(path), "rows_tp1_ep1": len(rows),
            "backend_precision_rows": [{"kernel": key[0], "precision": key[1], "count": count}
                                       for key, count in sorted(Counter((row["kernel_source"], row["moe_dtype"])
                                                                      for row in rows).items())],
            "representative_shapes": [{"hidden_size": h, "intermediate_size": i, "num_experts": e, "top_k": k,
                                       "rows": count} for (h, i, e, k), count in geometry.most_common()],
            "latency_column_read": False,
            "histogram_available": False,
            "validation_scope": "legacy_archive_geometry_only"}
