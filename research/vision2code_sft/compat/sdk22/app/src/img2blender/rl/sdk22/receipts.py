"""Normalize verified full-state receipts without reading compatibility-only masters."""


def normalized_receipt(worker, value):
    from img2blender.rl.checkpoint_audit import fingerprint

    # Includes every group's Adam step/settings and every real optimizer slot,
    # including precision-aware master remainders. Do not infer updates from the
    # stale compatibility fp32 parameter groups.
    value = dict(value)
    value["weights"] = dict(
        value["weights"],
        coverage="full",
        tensor_count=sum(1 for _ in worker.model.named_parameters()),
    )
    value["optimizer"] = fingerprint(optimizer_payload(worker.optimizer))
    value["scheduler"] = fingerprint(worker.scheduler.state_dict())
    value["worker_rng"] = value["native_rng_sha256"]
    return value


def optimizer_payload(optimizer):
    """Hash actual slots and Adam group counters, including sharded ProxyDicts.

    Megatron's chained state supports items(), not necessarily dict.get(). The
    precision-aware master remainder is an actual slot; compatibility FP32
    parameter lists are deliberately not substituted for that slot.
    """
    children = getattr(optimizer, "chained_optimizers", None)
    if children is not None:
        return [optimizer_payload(child) for child in children]
    state = optimizer._get_state() if hasattr(optimizer, "_get_state") else optimizer.state
    return {
        "slots": [(i, values) for i, (_, values) in enumerate(state.items())],
        "groups": [
            {key: value for key, value in group.items() if key != "params"}
            for group in optimizer.param_groups
        ],
        "group_sizes": [len(group["params"]) for group in optimizer.param_groups],
        "grad_scaler": optimizer.grad_scaler.state_dict()
        if getattr(optimizer, "grad_scaler", None)
        else None,
    }
