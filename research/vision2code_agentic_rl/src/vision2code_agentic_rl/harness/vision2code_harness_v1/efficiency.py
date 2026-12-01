"""Deterministic context projection and lossless image references for actor traces."""

import base64
import binascii
import copy
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

from PIL import Image


def compact_tool_feedback(result):
    """Original v1 projection retained for historical replay comparisons.

    The actor now uses feedback.project_tool_feedback for level 1–4 optimization.

    Only known provenance fields are removed. Keep source, errors, geometry,
    timeline mappings, budgets and candidate indices intact; unknown fields pass
    through. Failed results remain verbatim for diagnosis. The caller must take
    image blobs from the original result, never from this text projection.
    """
    projected = copy.deepcopy(result)
    if result.get('status') != 'ok':
        return projected

    def remove(value, keys):
        for key in keys:
            value.pop(key, None)

    refs = ('artifact_ref', 'result_ref', 'render_ref')
    remove(projected, (*refs, 'params_hash', 'runtime_identity', 'schema_version'))
    if projected.get('output_file'):
        remove(projected, ('output_ref',))
    for key in ('images', 'visible_images', 'rendered_frames'):
        for image in projected.get(key, []):
            remove(image, ('blob',))
    for candidate in projected.get('candidates', []):
        remove(candidate, ('artifact_ref',))
    for pair in projected.get('matched_pairs', []):
        remove(pair, ('target_ref', 'render_ref'))
    if 'comparison_binding' in projected:
        remove(projected['comparison_binding'], refs)
    for container in (projected, projected.get('visual_comparison', {})):
        for panel in container.get('panels', []):
            remove(panel, ('image_ref',))
            if panel.get('render_binding') is not None:
                remove(panel['render_binding'], refs)
    if 'extensions' in projected:
        extensions = projected['extensions']
        remove(extensions, ('execution_ref', 'runtime_metrics', 'runtime_profile'))
        # Preserve unexpected isolation failures even in an otherwise OK result.
        if extensions.get('isolation_probe') == 'passed':
            remove(extensions, ('isolation_probe', 'isolation'))
    return projected


def compact_truncated_arguments(messages):
    """Remove only proven-unexecuted truncated arguments from a context copy."""
    prefix = 'Generation was truncated at the per-response output-token limit.'
    rejected = {m['tool_call_id']: m for m in messages
                if m['role'] == 'tool' and isinstance(m.get('content'), str)
                and m['content'].startswith(prefix)}
    for message in messages:
        for call in message.get('tool_calls', []):
            error = rejected.get(call['id'])
            if error is None:
                continue
            arguments = call['function']['arguments']
            if not isinstance(arguments, str):
                continue
            longest = max(((sum(1 for _ in run), char) for char, run in groupby(arguments)
                           if not char.isspace()), default=(0, ''))
            hint = ''
            if longest[0] >= 32:
                hint = f' The rejected output repeated character {longest[1]!r} {longest[0]} consecutive times.'
            else:
                lines = Counter(line.strip() for line in arguments.replace('\\n', '\n').splitlines()
                                if len(line.strip()) > 20)
                repeated = lines.most_common(1)
                if repeated and repeated[0][1] >= 8:
                    line, count = repeated[0]
                    hint = f' The rejected output repeated the same line {count} times: {line[:160]!r}.'
            call['function']['arguments'] = json.dumps({
                'context_note': 'Unexecuted truncated arguments omitted; source is unchanged. Original response remains in the audit trace.',
                'original_argument_chars': len(arguments)})
            error['content'] += (hint + ' The rejected arguments are omitted from this model context to avoid repeating them. '
                'Create repeated decoration with a short CSS/SVG construct or loop, and write a compact complete draft or focused edit.')


def project_messages(messages, gateway, settings, rounds):
    """Keep complete tool rounds, target pixels, current source, and recent feedback."""
    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not starts:
        return copy.deepcopy(messages)
    first = max(0, len(starts) - rounds)
    projected = copy.deepcopy(messages[:starts[0]])
    if first:
        # Never discard instructions introduced after the original prompt.
        projected.extend(copy.deepcopy(m) for m in messages[starts[0]:starts[first]]
                         if m["role"] == "system")
        snapshot = {"revision": gateway.state["revision"],
                    "candidates": gateway.candidates_summary(),
                    "notice": "Current state AFTER all retained tool actions. Earlier rounds are omitted. "
                              "Use this source as authoritative; do not reapply historical patches. All files and logs remain readable."}
        if settings.compact_tool_feedback:
            for candidate in snapshot['candidates']:
                candidate.pop('artifact_ref', None)
        # A recent partial edit does not imply its base file is still in history.
        # Preserve the authoritative current source even when recent rounds mutate it.
        snapshot["current_source"] = {}
        for name, source in gateway.files().items():
            snapshot["current_source"][name] = source[:settings.source_snapshot_chars]
            if len(source) > settings.source_snapshot_chars:
                snapshot.setdefault("truncated_files_use_read_file", []).append(name)
    visual_rounds = []
    for index in range(first, len(starts)):
        end = starts[index + 1] if index + 1 < len(starts) else len(messages)
        if any(isinstance(m.get('content'), list)
               and any(part.get('type') == 'image_url' for part in m['content'])
               for m in messages[starts[index]:end]):
            visual_rounds.append(index)
    keep_visual = set(visual_rounds[-settings.visual_rounds:])
    for index in range(first, len(starts)):
        end = starts[index + 1] if index + 1 < len(starts) else len(messages)
        for message in messages[starts[index]:end]:
            retained = copy.deepcopy(message)
            if index not in keep_visual and isinstance(retained.get("content"), list):
                had_images = any(part.get("type") == "image_url" for part in retained["content"])
                retained["content"] = [part for part in retained["content"] if part.get("type") != "image_url"]
                if had_images and not retained["content"]:
                    retained["content"] = "Earlier image pixels omitted; use view_image if needed."
            projected.append(retained)
    if first:
        projected.append({"role": "user", "content": json.dumps(snapshot, ensure_ascii=False)})
    if settings.compact_tool_feedback:
        compact_truncated_arguments(projected)
    return projected


@dataclass
class QwenContextBound:
    """Conservative byte-BPE text bound plus Qwen3.5's configured visual grid.

    The served model also enforces 131072 tokens. This preflight keeps requests
    below it without importing another Transformers stack into OpenHands.
    """

    image_tokens: dict[str, int] = field(default_factory=dict)

    def image(self, url):
        if url not in self.image_tokens:
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as im:
                height, width = im.height, im.width
            factor, minimum, maximum = 32, 65536, 16777216
            h = max(factor, round(height / factor) * factor)
            w = max(factor, round(width / factor) * factor)
            if h * w > maximum:
                beta = math.sqrt(height * width / maximum)
                h = math.floor(height / beta / factor) * factor
                w = math.floor(width / beta / factor) * factor
            elif h * w < minimum:
                beta = math.sqrt(minimum / (height * width))
                h = math.ceil(height * beta / factor) * factor
                w = math.ceil(width * beta / factor) * factor
            self.image_tokens[url] = h * w // (factor * factor) + 32
        return self.image_tokens[url]

    def count(self, messages, tools):
        visual = 0

        def replace(value):
            nonlocal visual
            if isinstance(value, str) and value.startswith("data:image/"):
                visual += self.image(value)
                return "<image>"
            if isinstance(value, dict):
                return {k: replace(v) for k, v in value.items()}
            if isinstance(value, list):
                return [replace(v) for v in value]
            return value

        text = json.dumps(replace({"messages": messages, "tools": tools}), ensure_ascii=False)
        return len(text.encode()) + visual + 128 * (len(messages) + len(tools))


@dataclass
class TraceWriter:
    root: Path
    externalize: bool
    images: dict[str, dict] = field(default_factory=dict)

    def project(self, value):
        if self.externalize and isinstance(value, str) and value.startswith("data:image/"):
            if value not in self.images:
                header, separator, encoded = value.partition(",")
                # Agent text can start with this prefix without being an image.
                # Externalize only data URLs we can reconstruct exactly.
                media_type = header[5:].split(";", 1)[0]
                if not separator or header != f"data:{media_type};base64":
                    return value
                try:
                    data = base64.b64decode(encoded, validate=True)
                except (binascii.Error, ValueError):
                    return value
                if base64.b64encode(data).decode() != encoded:
                    return value
                digest = hashlib.sha256(data).hexdigest()
                destination = self.root / "media" / digest
                destination.parent.mkdir(exist_ok=True)
                if not destination.exists():
                    destination.write_bytes(data)
                self.images[value] = {"$image": {"path": f"media/{digest}", "sha256": digest,
                                                  "media_type": media_type}}
            return self.images[value]
        if isinstance(value, dict):
            return {key: self.project(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.project(item) for item in value]
        return value


def restore_images(value, root):
    """Reconstruct exact original requests/events from external_media_v1 records."""
    if isinstance(value, dict) and set(value) == {"$image"}:
        reference = value["$image"]
        path = (root / reference["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Image reference escapes the trace")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError("Trace image digest mismatch")
        return f"data:{reference['media_type']};base64," + base64.b64encode(data).decode()
    if isinstance(value, dict):
        return {key: restore_images(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [restore_images(item, root) for item in value]
    return value
