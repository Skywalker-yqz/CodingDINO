# Paired CP K/V completion for SFT

The first V3 run completed step1 but failed at step2. Its watchdog records show
context-parallel reduce-scatter alongside tensor-parallel recomputation and
activation gathers on one node. This identifies a CP/TP progress problem; it is
not evidence of corrupt training records, OOM, or a need to lengthen the timeout.

`context_kv_transport: paired_synchronous` binds one autograd operation for K and
V in the existing full-KV attention adapter. It preserves rank order, mirrored Q
partitions, FA3 and native SUM gradients. Each at-most64MiB communication chunk
completes before the next phase. Qualification is limited to CP2 and first-order
SFT gradients; other CP sizes fail at admission. Old deployments keep the
`functional` default. No dataset, loss mask, learning rate, MTP or parallel degree
is changed by this selector.

The8-GPU qualification compares actual forward tensors and nonconstant gradients
with the original functional gather on FP32/BF16, lengths16 through102400,
including the failing-size boundary and multi-chunk messages. It also exercises
12 TP4/CP2 interleavings. The full training run must still pass the same real
second batch; primitive tests alone do not prove that its deadlock is resolved.

`progress_observations: true` writes CPU-only Python stacks and collective start
counts by rank and training-call ID every15seconds. It invokes no CUDA operation
from the observation thread and cannot change an optimizer result. This is
worker telemetry; external monitoring remains in the active chat without cron.

Use `configs/deployment_v3_nothink_200k_cp_safe.json` only with the newly frozen
source receipt. Preserve the original failed release and diagnostics; never
hot-patch a running worker. Source and data fingerprints and all original SFT
admission gates continue to apply.
