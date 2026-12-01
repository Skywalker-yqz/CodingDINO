"""By-reference Arrow reconstruction avoids Dill recursively capturing pyarrow.

Preserves HF's chunk-independent representation; no fingerprint/row is skipped.
"""


def rebuild_table(schema, columns):
    import pyarrow as pa

    return pa.Table.from_arrays(columns, schema=schema)


def rebuild_chunked(array):
    import pyarrow as pa

    return pa.chunked_array([array])


def save_table(pickler, obj):
    pickler.save_reduce(
        rebuild_table, (obj.schema, [c.combine_chunks() for c in obj.columns]), obj=obj
    )


def save_chunked(pickler, obj):
    pickler.save_reduce(rebuild_chunked, (obj.combine_chunks(),), obj=obj)


def install():
    import pyarrow as pa
    from datasets.utils._dill import Pickler

    Pickler.dispatch[pa.Table] = save_table
    Pickler.dispatch[pa.ChunkedArray] = save_chunked
