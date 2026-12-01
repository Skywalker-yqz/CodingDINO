# Historical data catalog

**English** | [简体中文](data-catalog-history.zh-CN.md)

This catalog documents the original preparation tools and preview protocols. For the six-set evaluation, Code2Video-Compass uses the separate full metadata directory `video2code/compass_official_full` with 693 records and 525 evaluated inputs. Use [the official video manifest workflow](evaluation.md) for this split.

| Dataset or task | Historical release and actor input |
| --- | --- |
| Animation2Code, animation2web | 214 test videos, shared by both task entries. Train/validation (769/86) stay separate. The HTML animation task reuses the same underlying samples. |
| 4DCodeBench | 100 synthetic and 100 real clips. Synthetic worlds use compressed HDF5. Dynamic masks and world geometry are reference data. |
| Code2Video-Compass preview | The historical catalog's `code2video_compass_v2v/full/` holds the 60 public preview records. It preserves official prompts and exact clip intervals. |
| 3DCodeBench | Canonical seed for 212 categories. Default input is `Image_005.png`. |
| 3DHarnessBench | 100 tasks. The single-view actor gets the color `Image_005.png`. Other color/gray views and GLB are private references. |
| CC-HARD | 128 webpage screenshots from the official split named train. Reference HTML remains private. |
| VFIG | 400 ID and 198 OOD diagrams. The ID input is rendered from original SVG on white at native dimensions. OOD uses the released image. |
| DrawAI | 80 images with private element annotations. See [the DrawAI guide](drawai.md). |

The scripts look for `data/` and `receipts/` beside `download.py`. Use shared storage or symlinks for these directories. Each benchmark keeps released files in `raw/`, derived media in `materialized/` and entries in `full/manifest.jsonl`. Each row distinguishes `inputs`, `private_references`, readiness flags and missing reasons. Files in `full/samples/<id>/` link to the corresponding input/private data. `subset32/` selects IDs from the complete sorted list with `random.Random(20261110)` and reuses the same materialized files.

VFIG ID `id_0130` uses a rendering copy with malformed XML comments removed, and `id_0329` uses resvg following a Cairo transform failure. Keep the original SVGs and derivation receipts. For a mixed ID/OOD sample, report the respective sources. The Animation2Code and 4DCodeBench protocols retain their own program, asset and scoring conventions.

The catalog scripts can download source data (`download.py`), acquire reference videos (`media.py`), prepare manifests (`prepare.py`) and verify hashes, subset IDs and decodability (`audit.py`). The audit checks the historical 60-task Compass preview. Official dataset revisions and URLs appear in [catalog.json](../catalog.json), with the full video sources pinned separately. Preserve each dataset's original notices.
