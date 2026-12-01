# Third-party notices

CodingDINO's original source code is available under the [Apache License 2.0](LICENSE). Copyright in the framework, bundled libraries, and adapted portions remains with their respective holders. The source files retain their upstream copyright and license statements. The CodingDINO distribution adapts launch paths, configuration, and documentation.

| Included code or material | Applicable licenses and notices |
| --- | --- |
| NVIDIA NeMo RL framework | [Apache License 2.0](LICENSE) and upstream notices in the source files |
| Matplotlib-derived material | [Matplotlib license and notices](3rdparty/THIRD_PARTY_LICENSE_MATPLOTLIB) |
| NeMo Gym in the SDK22 compatibility tree | [Apache License 2.0](research/vision2code_sft/compat/sdk22/app/third_party/gym/LICENSE) and [dependency attributions](research/vision2code_sft/compat/sdk22/app/third_party/gym/ATTRIBUTIONS.md) |
| TransferQueue in the SDK22 compatibility tree | [Apache License 2.0](research/vision2code_sft/compat/sdk22/app/vendor/sc_transferqueue/LICENSE) |
| FLA Core | [MIT license and copyright notice](research/vision2code_sft/compat/sdk22/app/third_party/sdk22/fla_core/fla_core-0.5.2.dist-info/licenses/LICENSE) |
| NVIDIA Megatron Core 0.20.0 | [Megatron-LM distribution license](licenses/megatron-lm.txt). BSD 3-Clause applies by default. The same file identifies third-party portions with their own terms. |
| NVIDIA NeMo Megatron Bridge | [Apache License 2.0](LICENSE) and notices in the bridge sources. Qwen3-VL text and vision components credit [mbridge](licenses/mbridge.txt). |
| Code credited within the Megatron sources | [PyTorch](licenses/pytorch.txt), [fairseq](licenses/fairseq.txt), [InternVL](licenses/internvl.txt), [DeepEP](licenses/deep-ep.txt), and [Kraken](licenses/kraken.txt). Additional attributions appear in the [Megatron-LM distribution license](licenses/megatron-lm.txt). |
| Vision2Code convolution and rotary-position kernels | causal-conv1d [license](licenses/causal-conv1d.txt) and [authors](licenses/causal-conv1d-authors.txt). FlashAttention [license](licenses/flash-attention.txt) and [authors](licenses/flash-attention-authors.txt). Portions adapted from vLLM retain their Apache 2.0 headers. |
| Benchmark integration patches | [3DHarnessBench](licenses/3dharnessbench.txt), [Code2Video-Compass](licenses/code2video-compass.txt), and [NaturalCC](licenses/naturalcc.txt). The [benchmark notices](research/vision2code_bench/NOTICE.md) and [official source revisions](research/vision2code_bench/locks/official-repos.json) identify the projects used by each adapter. |

## External dependencies and documentation

The additional Gym, Megatron-Bridge, and Automodel checkouts are identified in [.gitmodules](.gitmodules). Separately obtained checkpoints, evaluation media, official benchmark repositories, SDKs, and sandbox images remain subject to their respective licenses and access terms.

## NVIDIA design documents

The [MFSDP Optimizer](research/vision2code_sft/compat/sdk22/app/third_party/sdk22/megatron_source/megatron/core/distributed/fsdp/src/docs/optimizer.md) and [MFSDP Runtime Schedule](research/vision2code_sft/compat/sdk22/app/third_party/sdk22/megatron_source/megatron/core/distributed/fsdp/src/docs/runtime_schedule.md) design documents are included under separate redistribution authorization. NVIDIA retains the intellectual property and proprietary rights identified in the notices at the top of both files. Those notices require an express license agreement from NVIDIA for use, reproduction, disclosure or distribution of the documents. The repository's Apache license does not grant those rights.

上述两篇 NVIDIA 设计文档依单独的再分发授权随本仓库提供。两份文件开头的声明均要求使用、复制、披露或分发者获得 NVIDIA 的明确许可；仓库的 Apache 许可证不授予这些权利。
