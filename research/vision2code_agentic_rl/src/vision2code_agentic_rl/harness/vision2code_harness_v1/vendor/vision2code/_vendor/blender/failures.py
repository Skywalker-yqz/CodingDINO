"""Failure attribution shared by the isolated worker and its host-side tests."""

import errno


class ExecutionInfrastructureError(RuntimeError):
    pass


def _storage_failure(error):
    storage_errors = {
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EIO,
        errno.EROFS,
        errno.EMFILE,
        errno.ENFILE,
    }
    if isinstance(error, OSError) and error.errno in storage_errors:
        return True
    return any(
        message in str(error).lower()
        for message in (
            "no space left",
            "disk quota exceeded",
            "input/output error",
            "read-only file system",
        )
    )


def error_kind(error, stage):
    if isinstance(error, ExecutionInfrastructureError) or _storage_failure(error):
        return "infrastructure"
    if stage in {"bootstrap", "save"}:
        return "infrastructure"
    if stage in {"source", "probe"}:
        return "model"
    # Deliberate validators use ValueError; unexpected errors in trusted code are infrastructure.
    if isinstance(error, ValueError):
        return "model"
    return "infrastructure"


def record_evidence_error(errors, error):
    """Keep an unsupported probe inconclusive, but never hide a failed measurement.

    RNA mutations can legitimately reject a parameter or unsupported operation in
    an otherwise valid scene. Renderer and output-I/O failures must be explicitly
    attributed at their boundary; they cannot establish a negative tool result.
    """
    if isinstance(error, ExecutionInfrastructureError):
        raise error
    if (
        isinstance(error, (OSError, MemoryError))
        or _storage_failure(error)
        or not isinstance(
            error, (ValueError, TypeError, AttributeError, ReferenceError, RuntimeError)
        )
    ):
        raise ExecutionInfrastructureError(
            "Tool evidence measurement failed: " + str(error)
        ) from error
    errors.append(str(error))
