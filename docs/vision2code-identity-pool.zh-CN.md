# 沙箱 UID/GID 池

[English](vision2code-identity-pool.md) · **简体中文**

渲染和 Shell 沙箱通过共享租约为各节点的 worker 分配 Linux 身份。请在所有节点启动 worker 前，将 `NEMO_RL_UID_GID_POOL_CONFIG` 指向同一份部署配置。

1. 将[配置模板](../nemo_rl_runtime/fixed_uid_gid_pool.json)复制到部署目录。
2. 将 `manifest_path` 设置为本站已有沙箱身份清单的绝对路径。清单 JSON 对象的 `pairs` 数组中，每项含整数 `uid`、整数 `gid` 和字符串 `source`。每对身份均应有历史记录，UID 与 GID 相等、非零且不重复。
3. 将 `manifest_sha256` 设置为清单文件的 SHA-256，并按清单核对 `minimum_uid` 和 `allowed_sources`。运行时会排除本机已有账户和用户组。
4. 将 `lease_root` 设置为共享文件系统上的绝对路径。受信任的 root 进程需要能够创建并持有该目录及其同级的 `audit` 目录，权限为 0700。

```bash
export NEMO_RL_UID_GID_POOL_CONFIG=/absolute/path/to/pool.json
```
