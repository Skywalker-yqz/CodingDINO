# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Vision2Code Agentic RL (Harness v1, Score Centering, 160k, v2.1, 4x3 configs)."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from vision2code_agentic_rl.gym.transport import chat_request
from vision2code_agentic_rl.gym.vision2code_harness_v1 import (
    Vision2CodeRequest,
    Vision2CodeV1GymAgent,
    Vision2CodeV1GymConfig,
    with_input_media_snapshot,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.agent import (
    ModelClient,
    Vision2CodeAgent,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.config import (
    Vision2CodeConfig,
    load_config,
)
from vision2code_agentic_rl.harness.vision2code_harness_v1.tools import Vision2CodeTools
from vision2code_agentic_rl.paths import PROJECT_ROOT
from vision2code_agentic_rl.rewards.depth import DepthConfig, depth_agreement
from vision2code_agentic_rl.rewards.dino import DinoServiceConfig
from vision2code_agentic_rl.training.rl_config import (
    RLSettings,
    load_rl_settings,
    prepare_rl,
)
from vision2code_agentic_rl.training.rl_reward import (
    remote_episode_reward,
    validate_reward_config,
)
from vision2code_agentic_rl.training.rl_reward_config import VisionRewardConfig


def _mock_campaign_inputs(tmp_path: Path, *, with_mtp: bool = True) -> dict[str, Path]:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    weight_map = {"model.embed_tokens.weight": "model-00001.safetensors"}
    if with_mtp:
        weight_map["mtp.layers.0.weight"] = "model-00002.safetensors"
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))

    data_dir = tmp_path / "v21_data/release"
    data_dir.mkdir(parents=True)
    train_jsonl = data_dir / "train.jsonl"
    train_jsonl.write_text(
        "\n".join(
            json.dumps({"sample_id": f"train_{i}", "task_group": "img2html"})
            for i in range(4)
        )
        + "\n"
    )
    train_sha = hashlib.sha256(train_jsonl.read_bytes()).hexdigest()
    (data_dir / "manifest.json").write_text(
        json.dumps({"records": 4000, "train_sha256": train_sha})
    )

    val_dir = tmp_path / "v21_data/validation128"
    val_dir.mkdir(parents=True)
    val_jsonl = val_dir / "validation.jsonl"
    val_jsonl.write_text(
        "\n".join(
            json.dumps({"sample_id": f"val_{i}", "task_group": "img2svg"})
            for i in range(128)
        )
        + "\n"
    )
    val_sha = hashlib.sha256(val_jsonl.read_bytes()).hexdigest()
    (val_dir / "manifest.json").write_text(
        json.dumps(
            {
                "records": 128,
                "validation_sha256": val_sha,
                "training_sha256": train_sha,
                "task_counts": {"img2svg": 128},
            }
        )
    )

    dinov2_dir = tmp_path / "dinov2"
    dinov2_dir.mkdir()
    (dinov2_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "dinov2", "hidden_size": 1024, "num_hidden_layers": 24}
        )
    )

    dinov3_dir = tmp_path / "dinov3"
    dinov3_dir.mkdir()
    (dinov3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dinov3_vit",
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "patch_size": 16,
            }
        )
    )

    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    (depth_dir / "config.json").write_text(
        json.dumps({"model_type": "depth_anything"})
    )
    (depth_dir / "preprocessor_config.json").write_text(
        json.dumps({"image_processor_type": "DPTImageProcessor"})
    )
    (depth_dir / "model.safetensors").write_bytes(b"weights")

    return {
        "model": model_dir,
        "data": data_dir,
        "val": val_dir,
        "dinov2": dinov2_dir,
        "dinov3": dinov3_dir,
        "depth": depth_dir,
    }


def test_only_harness_v1_exists_and_defaults_to_160k():
    harness_root = PROJECT_ROOT / "src/vision2code_agentic_rl/harness"
    subdirs = sorted(
        p.name
        for p in harness_root.iterdir()
        if p.is_dir() and not p.name.startswith("__")
    )
    assert subdirs == ["common", "vision2code_harness_v1"]
    assert Vision2CodeAgent.VERSION == "vision2code_harness_v1"
    assert Vision2CodeTools.VERSION == "vision2code_harness_v1"

    cfg = load_config(PROJECT_ROOT / "configs/harness/vision2code_harness_v1.yaml")
    assert cfg.harness_version == "vision2code_harness_v1"
    assert cfg.context_tokens == 163840
    assert cfg.max_output_tokens == 163840
    assert cfg.max_unsubmitted_prose_corrections == 0
    assert not cfg.can_recover_truncation(1, 100)


@pytest.mark.asyncio
async def test_harness_v1_append_only_and_medium_thinking_controls(tmp_path):
    cfg = load_config(PROJECT_ROOT / "configs/harness/vision2code_harness_v1.json")
    cfg = cfg.model_copy(
        update={
            "context_tokenizer": None,
            "thinking": True,
            "qwen_reasoning_effort": "medium",
            "thinking_budget_tokens": 4096,
        }
    )
    gateway = SimpleNamespace(
        state={"actions": 0, "render_count": 0, "revision": 0, "last_render": None},
        task=SimpleNamespace(input_modality="image", task_type="svg"),
        is_video2blender=False,
        complete_render=lambda ref: False,
        verified_current_render=lambda: False,
    )
    captured = []

    async def fake_call(payload):
        captured.append(payload)
        return {
            "id": f"resp_{len(captured)}",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "step-by-step plan",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path":"index.svg"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
        }

    client = ModelClient(fake_call, "qwen27b", cfg, tmp_path, 42, gateway)
    msg_1 = SimpleNamespace(
        model_dump=lambda: {"role": "user", "content": "reconstruct target"}
    )
    await client.model_call([msg_1], [])
    assert len(captured) == 1
    req = captured[0]
    assert req["thinking_token_budget"] == 4096
    assert req["chat_template_kwargs"] == {
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": "medium",
    }
    wire = chat_request(req)
    assert json.loads(wire["metadata"]["extra_body"])["thinking_token_budget"] == 4096
    assert (
        json.loads(wire["metadata"]["chat_template_kwargs"])
        == req["chat_template_kwargs"]
    )


@pytest.mark.parametrize(
    "preset_file",
    sorted((PROJECT_ROOT / "configs/rl").glob("*.yaml")),
    ids=lambda p: p.stem,
)
def test_all_12_rl_presets_pass_single_controller_and_sc_validation(
    preset_file: Path, tmp_path: Path
):
    paths = _mock_campaign_inputs(
        tmp_path, with_mtp="sft" not in preset_file.stem or True
    )
    settings = load_rl_settings(preset_file)
    if settings.best_warm_start_manifest is not None:
        # The continuation preset has a separate audited input on real clusters.
        warm_start = tmp_path / "warm_start.json"
        warm_start.write_text(json.dumps({"source_step": 60, "reset_progress": True}))
        settings = settings.model_copy(update={
            "best_warm_start_manifest": warm_start,
            "harness": PROJECT_ROOT / "configs/harness" / settings.harness.name,
        })
    assert settings.context_tokens == 163840
    assert settings.score_centering is True
    assert "v2.1" in str(settings.data)

    reward_cfg = settings.reward_config
    if reward_cfg.dinov3_model is not None:
        reward_cfg = reward_cfg.model_copy(update={"dinov3_model": paths["dinov3"]})
    if reward_cfg.depth is not None:
        reward_cfg = reward_cfg.model_copy(
            update={"depth": DepthConfig(model=paths["depth"], batch_size=32)}
        )

    patched = settings.model_copy(
        update={
            "model": paths["model"],
            "data": paths["data"],
            "evaluation_data": paths["val"],
            "dino_model": paths["dinov2"],
            "reward_config": reward_cfg,
        }
    )
    campaign = tmp_path / f"campaign_{preset_file.stem}"
    resolved = prepare_rl(patched, campaign)
    assert (campaign / "configs/rl.json").is_file()

    assert resolved["loss_fn"]["score_centering"] is True
    assert resolved["token_capture"]["enabled"] is True
    assert resolved["policy"]["generation"]["top_p"] == 1.0
    assert resolved["policy"]["generation"]["top_logprobs"] == 32
    assert resolved["policy"]["generation"]["vllm_cfg"]["flat_logprobs"] is True
    assert resolved["policy"]["sequence_packing"]["fuse_loss"] is True
    agent_cfg = resolved["env"]["nemo_gym"]["vision2code_agent"][
        "responses_api_agents"
    ]["swe_agents"]
    assert agent_cfg["use_capture_ledger"] is True
    assert agent_cfg["harness"]["harness_version"] == "vision2code_harness_v1"
    assert agent_cfg["harness"]["context_tokens"] == 163840


def test_sft_checkpoint_without_mtp_cleanly_disables_speculative_decoding(
    tmp_path: Path,
):
    paths = _mock_campaign_inputs(tmp_path, with_mtp=False)
    settings = load_rl_settings(
        PROJECT_ROOT / "configs/rl/qwen27b_sft_medium_dinov2.yaml"
    ).model_copy(
        update={
            "model": paths["model"],
            "data": paths["data"],
            "evaluation_data": paths["val"],
            "dino_model": paths["dinov2"],
        }
    )
    resolved = prepare_rl(settings, tmp_path / "campaign_no_mtp")
    assert "speculative_config" not in resolved["policy"]["generation"]["vllm_kwargs"]
    assert resolved["vision2code_rl"]["mtp_available"] is False


def test_four_reward_variants_and_3d_only_depth_fusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _mock_campaign_inputs(tmp_path)
    from vision2code.core.store import Store
    from vision2code.core.types import ImageInput, Observation, Task

    store = Store(tmp_path / "store")
    img_blob = store.put(b"png", "image/png")
    obs = Observation(id="target", width=64, height=64)
    task_3d = store.put(
        Task(
            id="s3d",
            task_type="blender",
            route="B",
            family_id="f3d",
            split_group_id="g3d",
            input_modality="image",
            query="q",
            images=[ImageInput(blob=img_blob, role="target")],
            observations=[obs],
        )
        .model_dump_json()
        .encode(),
        "application/json",
    )
    task_2d = store.put(
        Task(
            id="s2d",
            task_type="svg",
            route="B",
            family_id="f2d",
            split_group_id="g2d",
            input_modality="image",
            query="q",
            images=[ImageInput(blob=img_blob, role="target")],
            observations=[obs],
        )
        .model_dump_json()
        .encode(),
        "application/json",
    )

    def fake_episode_reward(episode, scorer):
        if scorer.metric == "depth":
            val = 0.30
        else:
            rank = scorer.remote.config.dino_ranks[0]
            val = 0.90 if rank == 0 else 0.60
        return {
            "status": "scored",
            "reward": val,
            "dino": val,
            "execution_success": True,
            "frame_scores": [
                {"observation_id": "target", "time_seconds": 0.0, "dino": val}
            ],
        }

    monkeypatch.setattr(
        "vision2code_agentic_rl.training.rl_reward.episode_reward", fake_episode_reward
    )

    base_ep = {
        "failure": None,
        "submission_mode": "agent_finish",
        "submitted_ref": {"sha256": "a" * 64, "size": 1, "media_type": "text/plain"},
        "last_render": {"sha256": "b" * 64, "size": 1, "media_type": "application/json"},
        "store": str(store.root),
    }

    # 1) dinov2 standalone
    cfg_v2 = DinoServiceConfig(
        run_dir=tmp_path,
        dino_model=paths["dinov2"],
        dino_preprocessor=PROJECT_ROOT / "configs/rewards/dino_preprocessor_448.json",
        dino_ranks=(0, 1),
    )
    r1 = remote_episode_reward(
        {**base_ep, "task_ref": task_2d.model_dump()},
        cfg_v2,
        VisionRewardConfig(encoder="dinov2_l"),
    )
    assert pytest.approx(r1["reward"]) == 0.90

    # 2) dinov3 standalone
    cfg_dual = DinoServiceConfig(
        run_dir=tmp_path,
        dino_model=paths["dinov2"],
        dino_preprocessor=PROJECT_ROOT / "configs/rewards/dino_preprocessor_448.json",
        dino_ranks=(0, 1),
        rank_models={0: paths["dinov2"], 1: paths["dinov3"]},
    )
    r2 = remote_episode_reward(
        {**base_ep, "task_ref": task_2d.model_dump()},
        cfg_dual,
        VisionRewardConfig(encoder="dinov3_l", dinov3_model=paths["dinov3"]),
    )
    assert pytest.approx(r2["dino"]) == 0.90
    assert pytest.approx(r2["reward"]) == 0.60

    # 3) dinov2 + dinov3 (1/2 + 1/2)
    r3 = remote_episode_reward(
        {**base_ep, "task_ref": task_2d.model_dump()},
        cfg_dual,
        VisionRewardConfig(encoder="mixed_50_50", dinov3_model=paths["dinov3"]),
    )
    assert pytest.approx(r3["reward"]) == 0.75

    # 4) dinov2 + dinov3 + depth (1/3 each on threejs/blender, 1/2 each on 2D)
    depth_cfg = DepthConfig(model=paths["depth"], batch_size=32)
    cfg_triple = cfg_dual.model_copy(
        update={"depth": depth_cfg, "depth_ranks": (2,)}
    )
    reward_depth = VisionRewardConfig(
        encoder="mixed_depth_3d",
        dinov3_model=paths["dinov3"],
        depth=depth_cfg,
        depth_scope="3d_only",
    )
    validate_reward_config(cfg_triple, reward_depth)

    r4_3d = remote_episode_reward(
        {**base_ep, "task_ref": task_3d.model_dump()}, cfg_triple, reward_depth
    )
    assert r4_3d["depth_applied"] is True
    assert pytest.approx(r4_3d["reward"]) == (0.90 + 0.60 + 0.30) / 3

    r4_2d = remote_episode_reward(
        {**base_ep, "task_ref": task_2d.model_dump()}, cfg_triple, reward_depth
    )
    assert r4_2d["depth_applied"] is False
    assert r4_2d["depth"] is None
    assert pytest.approx(r4_2d["reward"]) == (0.90 + 0.60) / 2


def test_depth_agreement_and_media_snapshot(tmp_path: Path):
    arr = np.linspace(0.0, 10.0, 64, dtype=np.float32).reshape(8, 8)
    assert pytest.approx(depth_agreement(arr, arr, epsilon=1e-6)) == 1.0

    snap = tmp_path / "media_snap"
    digest = "a" * 64
    obj = snap / "objects" / "aa" / f"{digest}.png"
    obj.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), "blue").save(obj)

    req = Vision2CodeRequest(
        responses_create_params={"input": []},
        sample_id="s1",
        task_group="img2svg",
        input_path=Path("/orig/input.png"),
        input_sha256=digest,
        modality="image",
        output="svg",
    )
    bound = with_input_media_snapshot(req, snap)
    assert bound.input_path == obj


def test_standalone_inference_row_and_export(tmp_path: Path):
    import io
    from vision2code_agentic_rl.harness.vision2code_harness_v1.data import read_task_prompts
    from vision2code_agentic_rl.inference.run_inference import (
        _build_single_row,
        _export_submitted_outputs,
        build_parser,
    )
    from vision2code.core.store import Store
    from vision2code.core.types import ImageInput, Result

    img_path = tmp_path / "demo_target.png"
    Image.new("RGB", (64, 64), "green").save(img_path)
    prompts = read_task_prompts(PROJECT_ROOT / "configs/harness/task_prompts.yaml")
    row = _build_single_row(
        input_path=img_path,
        task="svg",
        modality=None,
        instruction="Draw a green square",
        prompts=prompts,
        sample_id="demo_01",
    )
    assert row["sample_id"] == "demo_01"
    assert row["modality"] == "image"
    assert row["output"] == "svg"
    assert "Draw a green square" in row["user_prompt"]

    store = Store(tmp_path / "store")
    svg_code = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"/>'
    art_ref = store.artifact("svg", "result.svg", {"result.svg": svg_code})
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "green").save(buf, format="PNG")
    img_blob = store.put(buf.getvalue(), "image/png")
    ren_ref = store.put_json(
        Result(
            operation="render",
            task_type="svg",
            status="ok",
            artifact_ref=art_ref,
            runtime_identity="test",
            params_hash="test",
            images=[ImageInput(blob=img_blob, role="candidate_render")],
        )
    )
    exported = _export_submitted_outputs(
        {"submitted_ref": art_ref.model_dump(), "last_render": ren_ref.model_dump()},
        store,
        tmp_path / "out",
    )
    assert exported["submitted"] is True
    assert (tmp_path / "out/submitted/result.svg").read_text() == svg_code
    assert (tmp_path / "out/submitted/rendered.png").is_file()
    parsed = build_parser().parse_args(
        ["--input", str(img_path), "--task", "svg", "--output", str(tmp_path / "cli_out")]
    )
    assert parsed.task == "svg"
