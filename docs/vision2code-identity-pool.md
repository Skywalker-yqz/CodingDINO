# Sandbox UID/GID pool

**English** · [简体中文](vision2code-identity-pool.zh-CN.md)

The render and shell sandboxes lease Linux identities across workers. On all nodes, point `NEMO_RL_UID_GID_POOL_CONFIG` to the same site configuration before launching workers.

1. Copy the [configuration template](../nemo_rl_runtime/fixed_uid_gid_pool.json) to your deployment directory.
2. Set `manifest_path` to the absolute path to your site's existing sandbox identity inventory. Its JSON object contains a `pairs` array with integer `uid`, integer `gid` and string `source` fields. Use distinct, previously recorded, non-root pairs with equal UID and GID.
3. Set `manifest_sha256` to the SHA-256 of that inventory file. Review `minimum_uid` and `allowed_sources` against the inventory. The runtime filters out local accounts and groups.
4. Set `lease_root` to an absolute directory on the shared filesystem. The trusted root process needs to create and own this directory and its sibling `audit` directory with mode 0700.

```bash
export NEMO_RL_UID_GID_POOL_CONFIG=/absolute/path/to/pool.json
```
