# HiSparse P/D 共池

`main` 固定两份完整的框架源码，方便分别评审 vLLM 和 vLLM-Ascend 的改动。两个分支都从同一版基线出发，联调时需要同时使用两边的改动。

| 目录 | 基线 | 评审内容 |
| --- | --- | --- |
| [vllm/](vllm/) | [Au21ke-1/vllm · R2 · 298d36b4](https://github.com/Au21ke-1/vllm/commit/298d36b494ea1830531886963c1069a906f87cd0) | [vLLM 差异](https://github.com/linjinghan0/hisparse-pd-pool/compare/main...feat/hisparse-vllm) · 多 Worker 接入、V2 预热、实例 ID |
| [vllm-ascend/](vllm-ascend/) | [wangxh-07/vllm-ascend · 43f03c5](https://gitcode.com/wangxh-07/vllm-ascend/commit/43f03c5590665414bfdd03d90f61047566cecea5) | [Ascend PR #1](https://github.com/linjinghan0/hisparse-pd-pool/pull/1) · Main 和 Indexer 共池、前缀复用、尾块隔离、Decode 入图、MTP3 |

## 在独立目录里合并联调

在本仓库根目录执行以下命令。合并只发生在新工作目录中，保留两个评审分支各自的提交。

```bash
git fetch origin
git worktree add --detach ../hisparse-pd-test origin/codex/hisparse-1a-memcache
git -C ../hisparse-pd-test merge --no-edit origin/feat/hisparse-vllm
git -C ../hisparse-pd-test submodule update --init --recursive -- vllm-ascend/csrc/third_party/catlass
```

在新工作目录的 `vllm/` 和 `vllm-ascend/` 下分别构建。框架修改都已纳入源码，无需再应用旧版的 Multi-worker、R2 兼容、整页保存、尾块或 MTP 补丁。Ascend 的 CATLASS 子模块沿用原始版本 `41bf90d`。

## 共池依赖

- **MemCache** 使用 [wlwen/memcache_pdpool · pd_pool · d3d8664b](https://gitcode.com/wlwen/memcache_pdpool/commit/d3d8664be4e1d01deec870a9ceae5faa8f7a0c9a)。此版本已提供 `get_dram_pool_gva()` 和 `batch_publish()`。本次 Ascend 代码仍按整页复制发布，尚未调用 `batch_publish()`。
- **MemFabric Hybrid** 使用 [wangxh-07/memfabric_hybrid · 35b4be2](https://gitcode.com/wangxh-07/memfabric_hybrid/commit/35b4be22ace0d3017cd5916280d2ee6af272422a)，保持原版。
- 本仓库的 [mmc-auto-rank.patch](patches/mmc-auto-rank.patch) 只修改 MemCache。自动分配 BM rank 时，全局查询可能返回 `UINT32_MAX`。补丁在创建 BM 实例后通过句柄查询实际 rank，并检查它是否在共池范围内。

在全新的 MemCache 工作目录中应用这一个补丁，然后重新构建 MemCache 及 Python 绑定。以下命令从本仓库根目录执行。

```bash
patch_file="$PWD/patches/mmc-auto-rank.patch"
git clone --branch pd_pool https://gitcode.com/wlwen/memcache_pdpool.git ../memcache_pdpool
git -C ../memcache_pdpool switch --detach d3d8664be4e1d01deec870a9ceae5faa8f7a0c9a
git -C ../memcache_pdpool apply --check "$patch_file"
git -C ../memcache_pdpool apply "$patch_file"
```

此前双机联调用的是 MemCache `a667c73` 加池基址查询和自动 rank 修复。已检查自动 rank 补丁可应用到 `d3d8664b`，这套新依赖组合仍需编译和双机回归。
