# SPDX-License-Identifier: Apache-2.0
"""Lossless completion journals with message/token deltas and shared image blobs."""

import base64
import binascii
import copy
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

G_STORAGE_FORMAT = "agentic-completion-delta-v1"
type CompletionKind = Literal["request", "response"]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def _atomic_write(path: Path, data: bytes) -> None:
    if path.exists():
        raise FileExistsError(path)
    pending = path.with_name(path.name + ".pending")
    with pending.open("xb") as stream:
        stream.write(data)
    os.replace(pending, path)


def _prefix_length(previous: list, current: list) -> int:
    count = 0
    for left, right in zip(previous, current):
        if left != right:
            break
        count += 1
    return count


def _checked_prefix(count: Any, previous: list) -> list:
    if type(count) is not int or not 0 <= count <= len(previous):
        raise ValueError("Invalid completion prefix length")
    return previous[:count]


def _blob_path(folder: Path, digest: str) -> Path:
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ValueError("Invalid completion image digest")
    return folder / "images" / digest


class CompletionWriter:
    """Write an episode's calls without changing the objects sent to the model.

    Each record names its parent digest. Requests retain a message prefix;
    responses retain a prefix of the preceding prompt plus generated tokens.
    Canonical base64 images are stored once as their original binary bytes.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir()
        self._messages: list = []
        self._tokens: dict[int, list] = {}
        self._parents: dict[CompletionKind, str | None] = {
            "request": None,
            "response": None,
        }
        self._counts: dict[CompletionKind, int] = {"request": 0, "response": 0}
        self._images: set[str] = set()

    def _externalize_images(
        self, value: Any, *, path: list, references: list[dict]
    ) -> Any:
        if isinstance(value, dict):
            return {
                key: self._externalize_images(
                    item, path=[*path, key], references=references
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                self._externalize_images(
                    item, path=[*path, index], references=references
                )
                for index, item in enumerate(value)
            ]
        if not isinstance(value, str) or not value.startswith("data:image/"):
            return value
        header, separator, encoded = value.partition(",")
        if not separator or not header.endswith(";base64"):
            return value
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            return value
        # Noncanonical URLs remain verbatim, including their original whitespace.
        if base64.b64encode(data).decode() != encoded:
            return value
        digest = hashlib.sha256(data).hexdigest()
        if digest not in self._images:
            target = _blob_path(self.folder, digest)
            target.parent.mkdir(exist_ok=True)
            _atomic_write(target, data)
            self._images.add(digest)
        references.append(dict(path=path, sha256=digest, header=header))
        return None

    def _write(
        self, kind: CompletionKind, index: int, payload: dict, **delta: Any
    ) -> None:
        if type(index) is not int or index != self._counts[kind]:
            raise ValueError("Completion indices must be consecutive from zero")
        references: list[dict] = []
        record = dict(
            storage_format=G_STORAGE_FORMAT,
            kind=kind,
            index=index,
            parent_sha256=self._parents[kind],
            payload=self._externalize_images(payload, path=[], references=references),
            image_blobs=references,
            **delta,
        )
        data = _json_bytes(record)
        _atomic_write(self.folder / f"{index:03d}.{kind}.json", data)
        self._parents[kind] = hashlib.sha256(data).hexdigest()
        self._counts[kind] += 1

    def write_request(self, index: int, request: dict) -> None:
        """Persist just the new suffix, including explicit history replacement."""
        messages = request["messages"]
        prefix = _prefix_length(self._messages, messages)
        payload = {**request, "messages": messages[prefix:]}
        self._write("request", index, payload, message_prefix=prefix)
        self._messages = copy.deepcopy(messages)

    def write_response(self, index: int, response: dict) -> None:
        """Preserve generated token IDs/logprobs exactly; deduplicate prompt IDs."""
        if index >= self._counts["request"]:
            raise ValueError("Completion response has no committed request")
        payload = copy.deepcopy(response)
        prefixes = []
        for position, choice in enumerate(payload.get("choices") or []):
            message = choice.get("message") or {}
            prompt = message.get("prompt_token_ids")
            if isinstance(prompt, list):
                prefix = _prefix_length(self._tokens.get(position, []), prompt)
                prefixes.append(dict(choice=position, prefix=prefix))
                message["prompt_token_ids"] = prompt[prefix:]
        self._write("response", index, payload, token_prefixes=prefixes)
        _update_tokens(self._tokens, response)


def _restore_images(folder: Path, payload: dict, references: list[dict]) -> None:
    for reference in references:
        data = _blob_path(folder, reference["sha256"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError("Completion image blob checksum mismatch")
        header = reference["header"]
        path = reference["path"]
        if (
            not isinstance(header, str)
            or not header.startswith("data:image/")
            or not header.endswith(";base64")
            or not isinstance(path, list)
            or not path
            or any(
                type(key) not in (int, str) or (type(key) is int and key < 0)
                for key in path
            )
        ):
            raise ValueError("Invalid completion image reference")
        target: Any = payload
        try:
            for key in path[:-1]:
                target = target[key]
            if target[path[-1]] is not None:
                raise ValueError("Completion image reference overwrites a value")
            target[path[-1]] = header + "," + base64.b64encode(data).decode()
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Invalid completion image reference path") from error


def _update_tokens(tokens: dict[int, list], response: dict) -> None:
    for position, choice in enumerate(response.get("choices") or []):
        message = choice.get("message") or {}
        prompt = message.get("prompt_token_ids")
        generated = message.get("generation_token_ids")
        if isinstance(prompt, list) and isinstance(generated, list):
            tokens[position] = prompt + generated


def read_completions(folder: Path, kind: CompletionKind) -> Iterator[tuple[Path, dict]]:
    """Reconstruct original calls from either legacy JSON or delta journals.

    Consume in order: missing parents, invalid prefixes and damaged images fail
    before an incomplete trajectory can reach a training or evaluation reader.
    """
    if kind not in ("request", "response"):
        raise ValueError("Unknown completion kind")
    messages: list = []
    tokens: dict[int, list] = {}
    parent = None
    for path in sorted(folder.glob(f"*.{kind}.json")):
        data = path.read_bytes()
        record = json.loads(data)
        if "storage_format" not in record:
            payload = record
        else:
            if (
                record["storage_format"] != G_STORAGE_FORMAT
                or record["kind"] != kind
                or type(record["index"]) is not int
                or path.name != f"{record['index']:03d}.{kind}.json"
                or record["parent_sha256"] != parent
            ):
                raise ValueError("Invalid completion format, identity or parent")
            payload = record["payload"]
            _restore_images(folder, payload, record["image_blobs"])
            if kind == "request":
                payload["messages"] = (
                    _checked_prefix(record["message_prefix"], messages)
                    + payload["messages"]
                )
            else:
                seen = set()
                for prefix in record["token_prefixes"]:
                    position = prefix["choice"]
                    if (
                        type(position) is not int
                        or not 0 <= position < len(payload["choices"])
                        or position in seen
                    ):
                        raise ValueError("Invalid completion token choice")
                    seen.add(position)
                    message = payload["choices"][position]["message"]
                    message["prompt_token_ids"] = (
                        _checked_prefix(prefix["prefix"], tokens.get(position, []))
                        + message["prompt_token_ids"]
                    )
        parent = hashlib.sha256(data).hexdigest()
        if kind == "request":
            messages = copy.deepcopy(payload["messages"])
        else:
            _update_tokens(tokens, payload)
        yield path, payload
