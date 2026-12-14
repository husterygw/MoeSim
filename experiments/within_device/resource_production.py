"""Timing-blind worker replay and paired comparisons."""




def inputs(r):
    if (
        r["route"]["vllm"] != "0.32.0"
        or r["route"]["expert_class"] != "TrtLlmBf16ExpertsMonolithic"
        or r["protocol"] != "single_weight_independent_cuda_graph_per_routing_seed"
    ):
        raise ValueError("worker route changed")
    return dict(
        case=r["case"],
        histograms=r["histograms"],
        boundary=r["route"]["boundary"],
        kernel_names=[[k["name"] for k in tr] for tr in r["cuda_traces"]],
    )
