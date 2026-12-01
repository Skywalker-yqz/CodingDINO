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

# Explicit, per-task transport selection; never change the shared runtime.
case "${V2C_TRANSPORT_PROFILE:-socket}" in
 rdma)
  export NCCL_IB_DISABLE=0 NCCL_IB_HCA="" NCCL_NET=IB NCCL_NTHREADS=64
  ;;
 socket)
  export NCCL_IB_DISABLE=1 NCCL_IB_HCA="" NCCL_NET=Socket NCCL_NTHREADS=64
  ;;
 *) echo "Unknown transport profile" >&2; exit 2 ;;
esac
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export NCCL_DEBUG_FILE="$BLENDER_RUN_ROOT/%h.%p.nccl.log"
export V2C_PARAM_GATHER_MAX_OUTPUT_BYTES=67108864

# Per-release explicit network device, after the shared runtime defaults.
export NCCL_SOCKET_IFNAME="${V2C_SOCKET_IFNAME:-eth0}"

export V2C_MTP_LOGIT_CHUNK=1024

# Preserve old deployments at one channel. Wider settings are explicit and
# must be qualified on their real topology; they do not enable async gathers.
case "${V2C_COLLECTIVE_CHANNELS:?Load SFT deployment settings before transport setup}" in
 1|2|4|8)
  export NCCL_MIN_NCHANNELS="$V2C_COLLECTIVE_CHANNELS"
  export NCCL_MAX_NCHANNELS="$V2C_COLLECTIVE_CHANNELS"
  ;;
 *) echo "Unsupported collective channel count" >&2; exit 2 ;;
esac
