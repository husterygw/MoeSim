"""Local routed expert operator."""

def predict_local(workload, profile, *, solver="m3"):
    from .local import predict
    return predict(workload, profile, solver=solver)
