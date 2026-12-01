"""Cheap configuration checks delegated to the pinned native training runtime."""


def validate_sequence_packing(policy):
    """Reject incompatible padding before allocating workers or generating rollouts."""
    if not policy.get("sequence_packing", {}).get("enabled", False):
        return {"enabled": False}

    from nemo_rl.models.megatron.data import _get_pack_sequence_parameters_for_megatron

    try:
        individual, packed_multiple, packed_length = _get_pack_sequence_parameters_for_megatron(
            policy["megatron_cfg"],
            policy["make_sequence_length_divisible_by"],
            policy["max_total_sequence_length"],
        )
    except AssertionError as exc:
        raise ValueError(f"Invalid native NeMo sequence packing configuration: {exc}") from exc
    return {
        "enabled": True,
        "individual_sequence_multiple": individual,
        "packed_sequence_multiple": packed_multiple,
        "packed_sequence_length": packed_length,
    }
