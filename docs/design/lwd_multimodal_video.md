# LWD 边云视频输入

范围：Qwen3.6 / Qwen3.8（`Qwen3_5ForConditionalGeneration`）与 GLM-5.3-Flash
（`Glm5NextForConditionalGeneration`）。Qwen3.8-Flash-Next
（`Qwen4ExpForConditionalGeneration`）不在范围。

## 链路改了什么

| 位置 | 改动 |
| --- | --- |
| `lwd_comm/lwd_prefix.py` | 媒体哈希链 `_MODALITY_IDS` 增加 `video: 2`（`image: 1` 不变，wire 向后兼容） |
| `control_edge_scheduler/lwd_edge_probe.py` | probe 的媒体项收录 image + video（排除 `prompt_embeds`） |
| `control_edge_scheduler/lwd_edge_scheduler.py` | 白名单放行 `video`；EVS 仅对 Qwen3.5 V1 放行，含视频请求绕开前缀读缓存 |
| `lwd_comm/lwd_mm_identity.py` | 指纹覆盖视频处理器类/配置与解码库；`MM_ABI_VERSION` 升为 `mm2` |
| `worker/lwd_edge/lwd_edge_mm_cache.py` | 视频逐条编码；图片按 vision token 预算分批（预算 = `scheduler_config.max_num_encoder_input_tokens`）；编码缓存按字节预算（1 GiB） |
| `worker/lwd_edge/lwd_edge_execution.py` | EVS 逐请求调用原生位置重算，剥离 5 列并随 UP aux 帧发送位置 |
| `control_edge_scheduler/lwd_edge_scheduler.py` | 云侧预留前缀上报为 `prefill_stats`，客户端 `cached_tokens` 反映真实命中 |

## 部署须知

### 启动参数

- `--limit-mm-per-prompt`：video 是**视频个数**，不是帧数。
- `--media-io-kwargs '{"video": {"fps": 2, "max_frames": 8}}'`：建议配兜底。不配时
  裸 `video_url` 客户端会用 loader 默认（Qwen3-VL 是 `fps=2`、`max_frames=768`），
  容易撞解码预算。
- `--trust-request-mm-kwargs`：请求级 `media_io_kwargs` / `mm_processor_kwargs`
  默认被拒，要用请求级覆盖必须开。
- `--video-pruning-rate`：仅 Qwen3.6/3.8 的 V1 LWD runner 支持 EVS，位置随每个
  UP chunk 的 aux 帧发送；GLM-5.3-Flash、VidCom2 和 MRV2 会被拒绝。设计与限制见
  `docs/design/lwd_evs_positions.md`。

### loader 语义（最容易踩）

Qwen3.6/3.8 走 `Qwen3VLVideoBackend`，GLM-5.3-Flash 走 `Glm5NextVideoBackend`：

- **`num_frames` 无效**。帧数 = `clamp(时长 × fps, min_frames, max_frames)`，且不超过
  视频总帧数；采样是全片均匀 linspace，不是取前 N 帧。
- **`max_pixels` 是整段视频的预算**，每帧像素 ≈ `max_pixels / 帧数`。所以帧数翻倍而
  `max_pixels` 不变时，token 数基本不变。
- GLM 额外约束：视觉 token 硬上限 `_MAX_VIDEO_TOKENS = 30000`；fps 元数据必须有效，
  否则 `raise ValueError`；帧间会插入 `"{t} seconds"` 文本 token。

### 预算

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | 683 MiB | 按**解码后帧字节**计，同请求多视频**累加** |
| `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB` | 256 | http 下载体积 |
| `VLLM_VIDEO_FETCH_TIMEOUT` | 30 | 视频拉取超时（秒） |

### ABI 一致性（破坏性）

- `MM_ABI_VERSION = mm2`：**边云必须同版本**，混版本会在握手被拒。
- `LWD_LINK_PROTOCOL_VERSION = 2`：EVS 的每个 UP chunk 携带位置 aux 帧，边云必须
  同版本；旧云侧不会消费 aux 行，不能降级运行。
- `limit_per_prompt` / `media_io_kwargs` / `mm_processor_kwargs` /
  `video_pruning_rate` 都在指纹里，**两边必须完全一致**，否则所有多模态请求被拒。

### 前缀命中与 cached 口径

- 命中数是 LWD 哈希块大小的整数倍（本部署 `hash_block_size=896`）；
  **prompt 短于一个块不可能命中**（例如 774 token 的请求恒为 0）。
- 视频的媒体覆盖块可以命中并复用；命中后边侧只 embed 尾部窗口，continued prefill
  仍用权威 embedding。**EVS 开启时含视频请求绕开前缀读缓存**，因此其
  `cached_tokens` 预期为 0；图片和纯文本不受影响。
- 客户端 `prompt_tokens_details.cached_tokens` 由边侧在 prefix READY 时记录的
  `hit_tokens` 上报（`prefill_stats`，只报一次）。

## 已知限制

- **EVS 范围有限**：仅 Qwen3.6/3.8 的 V1 runner + `evs` 方法支持；GLM-5.3-Flash
  没有剪枝实现，VidCom2 与 MRV2 也未适配。含视频请求不使用前缀读缓存。
- **边侧 encoder budget 只有算力侧**：每次 forward 的 vision token 有上限（`max_num_encoder_input_tokens`），超预算的单条目单独编码并告警；**跨 chunk 窗口的准入/背压仍然没有**——预算超了不会推迟，直接编，多视频并发时峰值仍靠逐条编码兜底。
- **audio / audio-in-video 不支持**：三个模型都没有 audio 分支。
- **`gather_chunk` 长度守卫是存量静默返回**：`prompt_offsets` 与 `req_ids` 不齐时会返回
  空的多模态行（占位符被当文本 embedding），现在只打 ERROR 日志，未改行为。

## 可观测性

探针是 DEBUG（`VLLM_LWD_LOG_LEVEL=debug` 打开），守卫告警是 ERROR：

```
[Lwd][perf] mm-gather-enter reqs=1 new_reqs=1 registered_feats=1
[Lwd][perf] mm-gather       reqs=1 offsets=1 registered_reqs=1
[Lwd][perf] mm-encoder      reqs=1 items=1 dur=928.47ms
[Lwd][perf] mm-encoder      reqs=1 items=0 (all cached)
[Lwd][perf] mm-merge        items=1 is_mm_rows=8095
[LWD] embed batch prompt_offsets=0 != req_ids=1 (reqs=[...]); multimodal
      placeholders would be embedded as text
```

判读：

- `items=N` 未命中、编码了 N 个；`items=0 (all cached)` 命中边侧编码缓存。
- `is_mm_rows=N` 是**当前 chunk 窗口**内的多模态行（窗口与 mm span 不相交时合法为 0）。
- `offsets != reqs` 伴随 ERROR，说明长度守卫触发。

## 验证记录（Qwen3.6-27B，边云 LWD）

| 项 | 结果 |
| --- | --- |
| token 基线（同 8 帧、同每帧 20 万像素） | 抽帧成图 1550 vs 原生视频 774 |
| 视频媒体块前缀命中 | `hit_tokens=2688`（3 × 896），重复请求 `cached=2688` |
| 跨 chunk 长视频 | 14246 token，两段 `is_mm_rows=8095 + 5985`；编码只做一次 |
| 双 clip 多视频 | `registered_feats=2`，一条新编码 + 一条命中缓存，`mm-merge items=2` |
| 缓存按参数隔离 | 换 `max_pixels`、换 `max_frames` 均重新编码且不命中 |
| 占位符未被当文本 | 全程 `is_mm_rows>0`，无守卫 ERROR |
