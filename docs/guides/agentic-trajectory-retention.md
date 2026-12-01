# Agentic RL trajectory retention

SVG / image-to-Three.js / video-to-SVG / video-to-Three.js, Robot and Vision2Code training recipes enable this policy by default. It applies to newly launched runs from this source, including initial, periodic and final native validation. Running jobs use their frozen source and do not change automatically.

## Lifecycle

- Gym records a completed physical workspace against the controller's reserved TQ group **after** token/result postprocessing. The manager carries that existing ID in `_ng_trajectory_group_id`; `_ng_group_id` can identify a different logical retry group. Standalone callers without a reserved TQ group retain the logical-ID fallback. Completing a rollout alone never deletes it.
- After the optimizer finishes the step and the controller releases the consumed DataPlane samples and training claims, cleanup of those groups is queued. Unconsumed, in-flight, prefetched and replay groups are not swept by timestamp. Failed training steps do not enqueue cleanup.
- Validation returns its exact fresh cohort after metric persistence, artifact auditing and model export. Background workers compress each trajectory to `tar.gz`, verify every regular file by SHA-256 and the gzip integrity footer, and check the source has not changed. Only then is the archive published and the source removed.
- Compression/deletion uses a bounded background pool (two file workers by default). Training and validation boundaries enqueue a small durable request, without waiting for compression. Compression still uses host CPU and filesystem bandwidth; it is not resource-free. At normal job exit, the controller waits for queued work before exiting. Evaluation-only SVG jobs also drain before teardown.
- A compression or filesystem failure records a failed job and preserves unprocessed sources. A partial batch can have successfully archived some trajectories; their verified archives remain available. Pending requests survive process restart. Failed jobs are not silently retried; inspect the recorded error first.

## Configuration

Defaults are defined in `nemo_rl_runtime.trajectory_retention.TrajectoryRetentionConfig`. The shared research recipe and driver entrypoints install this block; generic non-agentic RL is unaffected.

```yaml
env:
  nemo_gym:
    trajectory_retention:
      workspace_root: /absolute/shared/campaign/run/rollouts
      enabled: true
      delete_consumed_training: true
      archive_evaluation: true
      workers: 2
      gzip_level: 1
```

`workspace_root` must be the canonical `run/rollouts` directory for this run. A workspace can be its direct trajectory child or a nested `episode` directory; the entire direct trajectory child is processed. Paths outside the root, parent traversal and symlinked workspace paths are rejected. Internal symlinks are archived as links, without copying or deleting their external targets. Set `enabled: false` to keep all trajectories, or disable either action independently. `workers` accepts 1–32; `gzip_level` accepts 1–9.

Registration writes an exclusive random ownership marker inside the trajectory and records its token in the external registry. Consumption checks that the marker is still a regular file with the same contents before deleting. Networked filesystems can expose different inode numbers and delayed ctimes for the same directory, so those values are not cross-node ownership checks. This marker is application metadata, not a new Linux UID/GID. Legacy inode-based records require explicit migration; the new implementation does not silently weaken verification for them.

The Gym field is removed from the forwarded Gym server configuration and is shared by every Gym shard. The common SingleController training path uses the same reserved group ID for registration and consumption, so segmented sequences and multiple generations per prompt release the correct physical workspaces only after consumption. This does not allocate a new Linux UID or GID.

## Storage and inspection

```text
run/
  rollouts/
    <unconsumed trajectory>/
    episode_metrics.<host>.<pid>.jsonl
  trajectory_retention/
    groups/<group hash>/<workspace hash>.json
    deleted_groups/<group hash>.json
    jobs/<request id>.json
    locks/
    evaluation_archives/
      <workspace hash>.tar.gz
      <workspace hash>.tar.json
```

Job receipts contain `pending`, `done` or `failed` status and errors. An unknown consumed group is recorded as a failure, rather than reporting a successful empty deletion. A deleted-group receipt allows idempotent retries. Archive receipts contain the original workspace path, archive path and verified member inventory. `tar -tzf <archive>` lists an archive; extract into a separate directory when reviewing it. Symlink targets (for example shared GT inputs) remain external references.

Compact episode journals, validation reports and reward summaries remain uncompressed in their original locations. Vision2Code now reads its persistent episode journals instead of relying on transient `episode/reward.json` files. Training checkpoints, optimizer states, DataPlane/replay/recovery storage, token-capture ledgers and source datasets are outside this policy and are retained.

No retrospective deletion of historical runs is performed. On a native resume into a different run directory, old parent-run trajectories are not swept. Runs frozen before persistent Vision2Code journals must continue to use their frozen validation code or explicitly migrate their receipts; do not hot-patch live jobs.

## Verification

Unit tests exercise actual filesystem deletion, archive round trips, symlink isolation, replaced directories, corruption/mutation refusal, parallel asynchronous execution, callback failures and pending-job recovery.
