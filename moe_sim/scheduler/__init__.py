"""Worker assignment without a global wave barrier."""

def queues(geometry, template, device, resident_ctas):
    count = len(geometry.tiles)
    capacity = device["sm_count"] * resident_ctas
    if template.workers is not None and template.workers > capacity:
        raise ValueError("persistent grid exceeds the validated resident capacity")
    if template.scheduler == "direct":
        return min(capacity, count), None
    workers = min(template.workers or capacity, count)
    return workers, [iter(range(p, count, workers)) for p in range(workers)]
