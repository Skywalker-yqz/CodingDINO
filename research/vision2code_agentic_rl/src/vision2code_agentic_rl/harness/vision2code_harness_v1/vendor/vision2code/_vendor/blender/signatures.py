"""Compare trusted geometry signatures, tolerating only UV float round-trip noise."""

import base64
import binascii
import hashlib
import json
import math
import zlib
from collections import defaultdict, deque

_MISSING = object()
_UV_TOLERANCE = 1e-5
_GEOMETRY_FIELDS = (
    "vertices",
    "faces",
    "canonical_vertex_sha256",
    "canonical_face_sha256",
)


def mesh_face_coordinates(vertices, indices):
    """Reject invalid model topology instead of crashing the trusted inspector."""
    indices = tuple(indices)
    if any(index < 0 or index >= len(vertices) for index in indices):
        raise ValueError(
            f"Invalid mesh topology: polygon vertex index outside [0, {len(vertices)}). "
            "Add every referenced vertex before constructing mesh faces."
        )
    return tuple(vertices[index] for index in indices)


def canonical_rotation(values, key=None):
    """Same lexicographic rotation as exhaustive search, pruning larger starts.

    A least rotation must start at the smallest corner key. Preserve the first
    index on ties, including distinct UV values with identical coordinate keys.
    No orientation reversal, quantization or tolerance is introduced here.
    """
    keys = values if key is None else tuple(key(value) for value in values)
    least = min(keys)
    starts = [index for index, value in enumerate(keys) if value == least]
    start = starts[0] if len(starts) == 1 else min(
        starts, key=lambda index: keys[index:] + keys[:index])
    return values[start:] + values[:start]


def model_evidence(value):
    """Expose compact evidence; retain full measurement/UV data in the raw report."""
    if isinstance(value, dict):
        if (
            set(value) == {"geometry", "state_sha256"}
            and isinstance(value["geometry"], dict)
            and isinstance(value["state_sha256"], str)
            and len(value["state_sha256"]) == 64
            and all(character in "0123456789abcdef" for character in value["state_sha256"])
            and all(
                isinstance(item, dict)
                and all(
                    type(item.get(key)) is int and item[key] >= 0 for key in ("vertices", "faces")
                )
                for item in value["geometry"].values()
            )
        ):
            geometry = value["geometry"]
            return {
                "measurement_sha256": hashlib.sha256(
                    json.dumps(
                        value, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode()
                ).hexdigest(),
                "state_sha256": value["state_sha256"],
                "objects": len(geometry),
                "vertices": sum(item["vertices"] for item in geometry.values()),
                "faces": sum(item["faces"] for item in geometry.values()),
            }
        return {
            key: model_evidence(item) for key, item in value.items() if key != "material_uv_payload"
        }
    if isinstance(value, list):
        return [model_evidence(item) for item in value]
    if isinstance(value, tuple):
        return tuple(model_evidence(item) for item in value)
    return value


def _decode_payload(value):
    if not isinstance(value, str):
        return None
    try:
        compressed = base64.b64decode(value, validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed) + decoder.flush()
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            return None
        return json.loads(raw.decode("utf-8"))
    except (ValueError, binascii.Error, zlib.error, UnicodeError, RecursionError):
        return None


def _valid_payload(payload):
    if not isinstance(payload, dict) or set(payload) != {"materials", "layers", "faces"}:
        return False
    materials, layers, faces = payload["materials"], payload["layers"], payload["faces"]
    if not isinstance(materials, list) or not all(
        name is None or isinstance(name, str) for name in materials
    ):
        return False
    if not isinstance(layers, list) or not all(
        isinstance(layer, list)
        and len(layer) == 2
        and isinstance(layer[0], str)
        and type(layer[1]) is bool
        for layer in layers
    ):
        return False
    if not isinstance(faces, list):
        return False
    for face in faces:
        if (
            not isinstance(face, list)
            or len(face) != 2
            or type(face[0]) is not int
            or face[0] < 0
            or not isinstance(face[1], list)
            or len(face[1]) < 3
        ):
            return False
        for corner in face[1]:
            if not isinstance(corner, list) or len(corner) != 2:
                return False
            coords, uv = corner
            if (
                not isinstance(coords, list)
                or len(coords) != 3
                or not all(type(value) is int for value in coords)
                or not isinstance(uv, list)
                or len(uv) != 2 * len(layers)
            ):
                return False
            try:
                if not all(type(value) in (int, float) and math.isfinite(value) for value in uv):
                    return False
            except OverflowError:
                return False
    return True


def _face_key(face):
    coordinates = tuple(tuple(corner[0]) for corner in face[1])
    cycle = min(coordinates[index:] + coordinates[:index] for index in range(len(coordinates)))
    return face[0], cycle


def _face_uv_matches(left, right):
    """Compare attached UVs under forward geometry-cycle rotations only."""
    count = len(left)
    for shift in range(count):
        rotated = right[shift:] + right[:shift]
        if any(a[0] != b[0] for a, b in zip(left, rotated)):
            continue
        if all(
            abs(a_uv - b_uv) <= _UV_TOLERANCE
            for a, b in zip(left, rotated)
            for a_uv, b_uv in zip(a[1], b[1])
        ):
            return True
    return False


def _face_group_matches(left, right):
    if len(left) != len(right):
        return False
    if left == right:
        return True
    if len(left) == 1:
        return _face_uv_matches(left[0], right[0])
    # Coincident faces retain multiplicity. UV tolerance can create overlapping
    # choices, so augment a bipartite matching instead of committing greedily.
    neighbors = [
        [index for index, candidate in enumerate(right) if _face_uv_matches(face, candidate)]
        for face in left
    ]
    left_match, right_match = {}, {}
    for start in range(len(left)):
        queue, seen_left, reached_right = deque([start]), {start}, {}
        available = None
        while queue and available is None:
            current = queue.popleft()
            for candidate in neighbors[current]:
                if candidate in reached_right:
                    continue
                reached_right[candidate] = current
                if candidate not in right_match:
                    available = candidate
                    break
                matched = right_match[candidate]
                if matched not in seen_left:
                    seen_left.add(matched)
                    queue.append(matched)
        if available is None:
            return False
        while available is not None:
            current = reached_right[available]
            previous = left_match.get(current)
            left_match[current] = available
            right_match[available] = current
            available = previous
    return True


def _appearance_matches(left, right, face_count):
    left, right = _decode_payload(left), _decode_payload(right)
    if not _valid_payload(left) or not _valid_payload(right):
        return False
    if left["materials"] != right["materials"] or left["layers"] != right["layers"]:
        return False
    if len(left["faces"]) != face_count or len(right["faces"]) != face_count:
        return False
    left_groups, right_groups = defaultdict(list), defaultdict(list)
    for face in left["faces"]:
        left_groups[_face_key(face)].append(face[1])
    for face in right["faces"]:
        right_groups[_face_key(face)].append(face[1])
    return left_groups.keys() == right_groups.keys() and all(
        _face_group_matches(faces, right_groups[key]) for key, faces in left_groups.items()
    )


def geometry_matches(left_geometry, right_geometry):
    """Require exact object/geometry identity and at most 1e-5 absolute UV drift.

    Hash equality is the fast path. Differing appearance hashes require valid
    compressed payloads; only their UV values receive a tolerance. Both missing
    appearance hashes are supported for the lightweight FakeExecutor reports.
    """
    if (
        not isinstance(left_geometry, dict)
        or not isinstance(right_geometry, dict)
        or left_geometry.keys() != right_geometry.keys()
    ):
        return False
    for name, left in left_geometry.items():
        right = right_geometry[name]
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        if any(type(left.get(key)) is not int or left[key] < 0 for key in ("vertices", "faces")):
            return False
        for key in _GEOMETRY_FIELDS:
            left_value, right_value = left.get(key, _MISSING), right.get(key, _MISSING)
            if type(left_value) is not type(right_value) or left_value != right_value:
                return False
            if key.startswith("canonical_") and not isinstance(left_value, str):
                # An evaluated object with no mesh has no canonical signature.
                if left_value is not _MISSING or left["vertices"] or left["faces"]:
                    return False
        left_hash = left.get("material_uv_sha256", _MISSING)
        right_hash = right.get("material_uv_sha256", _MISSING)
        if left_hash is _MISSING and right_hash is _MISSING:
            if "material_uv_payload" in left or "material_uv_payload" in right:
                return False
            continue
        if not isinstance(left_hash, str) or not left_hash:
            return False
        if not isinstance(right_hash, str) or not right_hash:
            return False
        if left_hash != right_hash and not _appearance_matches(
            left.get("material_uv_payload"), right.get("material_uv_payload"), left["faces"]
        ):
            return False
    return True
