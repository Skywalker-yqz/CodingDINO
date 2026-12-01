# Full-parameter supervised fine-tuning

**English** · [简体中文](README.zh-CN.md)

This component trains Qwen3.5-27B on complete, multimodal agent trajectories with native assistant-token supervision. The full-parameter recipe updates the language model, visual bridge and repeated multi-token prediction head (three prediction steps, loss weight 0.1). H800 GPUs and PPU SDK22 have separate launchers and input contracts. Run commands from the repository root.

## H800 inputs and environment

Use a shared local copy of the base model and tokenizer, the exported native trajectories with their referenced media, and a Megatron/NeMo RL learner environment. Set `V2C_LEARNER_RUNTIME` to the directory containing `mcore_fast/bin/python` and `vllm_fast/`. The default is `runtime/learner` under the repository. Set `V2C_LEARNER_PYTHON` to an absolute interpreter path to override the interpreter for both launch and Ray workers.

Set `V2C_RL_DEPENDENCIES` to the shared directory containing `Gym-workspace/Gym` when the dependency checkouts live outside `3rdparty/`. Set `V2C_CUDA_COMPAT` to the CUDA compatibility library directory if your runtime requires it. H800 preparation records absolute model, corpus, runtime and output paths so Ray workers can use a different working directory. Keep paths within existing source manifests accessible on every node.

The encoder reads a complete export manifest and the records it lists. Each training record contains multimodal messages, assistant reasoning/tool calls, tool observations and the native finish call. Local frame references in the messages must resolve on the workers. Token supervision covers native assistant output, including reasoning in thinking mode and tool-call arguments. Prompt and observation tokens have zero loss weight. The encoder writes tensors and receipts for both modes. The corpus step verifies the records and seals a length-bucketed, shuffled order of full trajectories with zero-weight padding to a batch size of 64.

```bash
SFT="$PWD/research/vision2code_sft"
export V2C_LEARNER_RUNTIME=/path/to/learner-runtime
export V2C_MODEL_PATH=/path/to/Qwen3.5-27B
EXPORT=/path/to/export-manifest.json
ENCODED=/path/to/encoded
CORPUS=/path/to/sealed-corpus
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_encode.py" \
  --export-manifest "$EXPORT" --model "$V2C_MODEL_PATH" --output "$ENCODED"
bash "$SFT/gpu_environment.sh" "$SFT/fulltrace_corpus.py" \
  --export-manifest "$EXPORT" --encoded "$ENCODED" --output "$CORPUS"
```

The result includes `think/manifest.json` and `no_think/manifest.json` with per-row tensor paths, SHA256 identities, the training order, padding and steps per epoch. GPU full-trace data uses `complete_native_outputs_and_finish_v1`. Keep all referenced tensors and media available. Supply a sealed corpus whose trajectories fit the chosen context length.

## H800 training

The default recipe uses 163,840 tokens, TP4/PP2/CP2, BF16, a global batch size of 64 and a cosine learning rate from 5e-6 to 1e-6. The fast worker uses 4,096-token loss chunks, FP32 Adam state and a node-local vision cache. For 262,144 tokens select `configs/sft_qwen27b_medium_fullparam_256k_mtp3.yaml` with `--template` and set `--seq-len 262144`.

```bash
CAMPAIGN=/path/to/shared/new-sft-campaign
bash "$SFT/scripts/prepare_sft.sh" --manifest "$CORPUS/think/manifest.json" \
  --model "$V2C_MODEL_PATH" --output "$CAMPAIGN" --nodes 16 --seq-len 163840
```

On each node in the allocation, export the same `MASTER_ADDR` (the head node address), numeric `JOB_ID` and `NNODES=16`. Give each node a distinct `NODE_ID`, zero-based `NODE_RANK` and its eight `CUDA_VISIBLE_DEVICES`. Launch once per node. The driver exports HF safetensors with the trained MTP layers and records the weights path in `sft_completed.json`.

```bash
bash "$SFT/scripts/train_sft_h800.sh" --campaign "$CAMPAIGN"
```

## PPU SDK22 training

Use eight nodes with 16 PPUs each, a compatible SDK22 runtime (learner and gym environments), and the sealed PPU corpus. Copy [deployment_ppu_medium_stream8.json](configs/deployment_ppu_medium_stream8.json) outside the checkout. Set `data_root`, `output_root`, `student`, `model_cache_root`, `pretrained_conversion_cache`, `dataset_helper_cache_root` and `runtime` to absolute paths. Configure `uv`, `cpu_python` and `socket_ifname` for the cluster. The default template takes the model and tokenizer paths from `student`. The stream8 preset uses eight communication channels, stream-scoped activation gathers and paired synchronous CP KV transfers.

The PPU driver admits `data/READY.json` and `data/{think,no_think}/manifest.json`. For the original corpus the deployment specifies 13,577 unique samples, 55 padding slots and 213 steps per epoch. Match `expected_samples` and `manifest_sha256` to the admitted modes. This pipeline uses `all_native_llm_outputs_v1`. To prepare loss-mask overlays, `prepare_dataset.py` takes `--source-root`, `--output-root` and `--data-volume` (the allowed parent for the new destination). Keep outputs separate from the frozen data.

```bash
export V2C_SFT_DEPLOYMENT=/path/to/your-deployment.json
python3 -B research/vision2code_sft/verify_sources.py
# On every PPU node, with MASTER_ADDR and a common numeric JOB_ID set
bash research/vision2code_sft/scripts/train_sft_ppu.sh think
```

The dispatcher `scripts/train_sft.sh --backend h800|ppu` also accepts the respective launcher's arguments. Copy export weights to your vLLM serving environment for agent inference, or prepare an RL campaign with `./v2c rl prepare --settings /path/to/rl-settings.yaml --model /path/to/exported-hf --campaign /path/to/new-campaign`. [Agentic RL and inference](../vision2code_agentic_rl/README.md)

For PPU preparation, `--data-volume` is required. The new output must be a child of this directory. The direct PPU launcher also uses the deployment’s `cpu_python` for validating settings before selecting the learner under `runtime/learner/bin/python`.

The [CPU parameter tests](../../tests/parameter_forwarding/test_sft_paths.py) exercise both launchers with temporary models, data and runtime paths, and capture worker registration before Ray startup. Run `python -B tests/parameter_forwarding/test_sft_paths.py` from the repository root.
