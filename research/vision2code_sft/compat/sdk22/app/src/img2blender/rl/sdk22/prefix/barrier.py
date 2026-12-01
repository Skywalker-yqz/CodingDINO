"""Engine-level invalidation, before any worker can receive changed weights."""


def validate_version(version):
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError('Nonnegative integer weight version required')


async def invalidate(engine, version):
    validate_version(version)
    # Encoder reset must go through AsyncLLM: worker-only reset leaves stale
    # scheduler residency, which previously caused Encoder cache miss.
    cleared = await engine.reset_prefix_cache()
    if cleared is not True:
        raise RuntimeError('Prefix cache did not acknowledge a quiescent reset')
    await engine.reset_encoder_cache()
    await engine.reset_mm_cache()
    receipts = await engine.collective_rpc('authorize_prefix_refit', args=(version,))
    if len(receipts) != 4 or not all(r.get('version') == version and
                                   r.get('drained') is True for r in receipts):
        raise RuntimeError('All TP ranks must acknowledge cache invalidation')
    return dict(version=version, native_prefix_reset=True,
                scheduler_and_worker_encoder_reset=True, processor_reset=True,
                ranks=receipts)
