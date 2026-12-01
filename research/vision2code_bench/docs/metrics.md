# Metrics and coverage

**English** | [简体中文](metrics.zh-CN.md)

The model submits through a valid explicit `finish`. Scoring uses the submitted source and records tool use, valid submissions, successful executions and metric coverage separately. Native image DINO compares the target and rendered candidate on a white 448-pixel canvas. Video DINO averages sampled times at 2 FPS.

| Benchmark | Official metrics and protocol |
| --- | --- |
| 3DHarnessBench | Single-view input for 100 tasks. Fixed official cameras, rendering and aggregation for Chamfer, Betti, Uni3D, SigLIP2, DINOv2, DINOv3 and usage. See the locked source for multi-view metric aggregation. |
| CC-HARD | LaTCoder/naturalcc TreeBLEU, TreeROUGE, CLIP, MAE and VisualScore with block, text, position, color and visual CLIP. Reference and candidate HTML are rendered in the same browser. Patches cover browser waits, errors and reference dimensions. |
| VFIG | SSIM, LPIPS, DINO, CLIP, SigLIP, VisualSim and Clean. Report sample-weighted all/ID/OOD results and per-metric counts. |
| AnimWeb | Static structure, text, color and CLIP, plus temporal position, size, velocity and CLIP on 30 FPS renders, using official keyframe and temporal processing. |
| Code2Video-Compass v2v | ES, TC, TQ, AQ, MS, L_TVA, G_TVA, SA, AF and MF. Of 693 official records, 525 had evaluation inputs. The 168 missing records stay in coverage. Check the defined domain of each metric. |
| DrawAI | The six-set campaign runs nine deterministic rules. The upstream evaluator additionally supports 30 rubric criteria with an authenticated judge. See [DrawAI](drawai.md). |

A complete coverage audit checks terminal receipts for all cohort records and verifies the source SHA on exported submissions and video renders. Check CC-HARD/VFIG shard unions for gaps and duplicates, all 3D component outputs, and official video component diagnostics. Record candidate execution failures, scorer/infrastructure errors and undefined metric values separately. The collector produces progress reports and sample-weighted aggregates. Publish per-metric denominators with results. See [historical adapter provenance](../locks/adapter-provenance.json) and [upstream patches](../patches).
