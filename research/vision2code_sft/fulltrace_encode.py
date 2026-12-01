# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Encode complete native traces in both modes, without target truncation."""

import argparse
import hashlib
import io
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROCESSOR = None
POLICY = "complete_native_outputs_and_finish_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def initialize(model):
    global PROCESSOR
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(1)
    PROCESSOR = AutoProcessor.from_pretrained(
        model,
        local_files_only=True,
        trust_remote_code=False,
    )


def encode(record, mode, processor, limit):
    from all_llm_supervision import build_mask
    from codec import encode as native_encode

    saved = native_encode(record, mode, processor, max_length=limit)
    ids = saved["input_ids"].tolist()
    assistants = [m for m in record["messages"] if m["role"] == "assistant"]
    _, audits = build_mask(ids, processor.tokenizer, assistants, mode)
    modified = []
    for message, audit in zip(assistants, audits, strict=True):
        if message.get("sft_response_finish_reason") != "length":
            continue
        end = audit["target_end"] - 1
        saved["token_loss_mask"][end] = 0
        # A tokenizer-added end-of-turn and a closing reasoning delimiter after
        # a reasoning-only truncated response were never generated targets.
        if (
            mode == "think"
            and not message.get("content")
            and not message.get("tool_calls")
        ):
            closing = processor.tokenizer.convert_tokens_to_ids("</think>")
            start = ids.index(closing, audit["target_start"], end)
            saved["token_loss_mask"][start:end] = 0
        modified.append(audit["assistant_index"])
    finish_turns = [
        audit
        for message, audit in zip(assistants, audits, strict=True)
        if any(c["function"]["name"] == "finish" for c in message.get("tool_calls", []))
    ]
    if not finish_turns or any(
        saved["token_loss_mask"][a["target_start"] : a["target_end"]].sum() <= 0
        for a in finish_turns
    ):
        raise ValueError("Actual native finish must be a positive training target")
    saved["statistics"].update(
        supervision_revision=POLICY,
        supervised_tokens=int(saved["token_loss_mask"].sum()),
        length_terminated_turns_without_synthetic_eos=modified,
        native_finish_turns_supervised=len(finish_turns),
    )
    return saved


def encode_one(item):
    import torch

    source, output, identity, limit = item
    output = Path(output)
    raw = Path(source).read_bytes()
    record = json.loads(raw)
    ident = record["id"]
    results = []
    for mode in ("no_think", "think"):
        receipt = output / mode / "encoding" / (ident + ".json")
        common = dict(
            id=ident,
            mode=mode,
            encoder_identity=identity,
            source_record=str(source),
            source_record_sha256=sha(raw),
        )
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if any(prior[k] != v for k, v in common.items()):
                raise ValueError("Frozen encoding identity changed")
            if prior["status"] != "encoding_error":
                results.append(prior)
                continue
        try:
            saved = encode(record, mode, PROCESSOR, limit)
            buffer = io.BytesIO()
            torch.save(saved, buffer)
            payload = buffer.getvalue()
            destination = output / mode / "rows" / ident[:2] / (ident + ".pt")
            destination.parent.mkdir(parents=True, exist_ok=True)
            pending = destination.with_suffix(".pending")
            pending.write_bytes(payload)
            pending.replace(destination)
            result = dict(
                common,
                status="encoded",
                metadata=dict(
                    saved["statistics"],
                    file=str(destination),
                    sha256=sha(payload),
                    task_key=record["task_key"],
                    source_record=str(source),
                    source_record_sha256=sha(raw),
                    template_sha256=saved["template_sha256"],
                ),
            )
        except OverflowError as exc:
            result = dict(
                common,
                status="requires_complete_window_projection",
                statistics=json.loads(str(exc)),
            )
        except Exception as exc:
            result = dict(common, status="encoding_error", error=repr(exc))
        write(receipt, result)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("export-manifest", "output", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.output = args.output.resolve()
    exported = json.loads(args.export_manifest.read_text())
    if not exported["complete"]:
        raise ValueError("Original full trace export has unresolved exceptions")
    paths = sorted(
        r["record"] for r in exported["records"] if r["status"] == "complete"
    )
    if args.limit:
        paths = paths[: args.limit]
    paths = paths[args.rank :: args.world_size]
    from transformers import __version__ as transformers_version

    files = [
        Path(__file__),
        *[
            Path(__file__).with_name(n)
            for n in ("codec.py", "all_llm_supervision.py", "supervision_fix.py")
        ],
    ]
    assets = [
        args.model / n
        for n in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "processor_config.json",
        )
    ]
    contract = dict(
        policy=POLICY,
        model=str(args.model),
        transformers=transformers_version,
        max_length=262144,
        sources={p.name: sha(p.read_bytes()) for p in files},
        model_assets={p.name: sha(p.read_bytes()) for p in assets if p.exists()},
    )
    identity = sha(json.dumps(contract, sort_keys=True).encode())
    write(
        args.output / ("identity_rank_%03d.json" % args.rank),
        dict(identity=identity, **contract),
    )
    items = [(p, str(args.output), identity, 262144) for p in paths]
    started, results = time.time(), []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize, initargs=(str(args.model),)
    ) as pool:
        for index, pair in enumerate(pool.map(encode_one, items), 1):
            results.extend(pair)
            if index % 10 == 0 or index == len(items):
                progress = dict(
                    rank=args.rank,
                    completed=index,
                    trajectories=len(items),
                    counts=dict(Counter(r["status"] for r in results)),
                    elapsed=time.time() - started,
                )
                write(args.output / ("progress_rank_%03d.json" % args.rank), progress)
                print(json.dumps(progress), flush=True)
    write(
        args.output / ("done_rank_%03d.json" % args.rank),
        dict(rank=args.rank, records=results, encoder_identity=identity),
    )


if __name__ == "__main__":
    main()
