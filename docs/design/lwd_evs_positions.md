# LWD EVS 动态 M-RoPE 位置

范围：仅 `Qwen3_5ForConditionalGeneration`（Qwen3.6 / Qwen3.8）在 V1 边云 runner 上
支持 `--video-pruning-rate` + `--video-pruning-method evs`。GLM-5.3-Flash、VidCom2
和 MRV2 仍在 admission 显式拒绝。

## 为什么需要逐 chunk 位置

Qwen3-VL 的 EVS 在视觉编码后按相邻帧相似度保留 token。`embed_multimodal` 返回的
embedding 末尾带 5 列 `[t, h, w, is_vision_start, is_video]`，原生 runner 在每个
prefill chunk 调用 `recompute_mrope_positions`：

1. 剥掉 5 列，得到可合并的 embedding；
2. 按本 chunk 的保留结果修正全 prompt M-RoPE；
3. 更新 decode 使用的 `mrope_position_delta`。

LWD admission 只能计算未剪枝的全 prompt 位置；实际保留结果在 worker 编码后才存在。
因此静态 `RequestNotify.mrope_positions` 不能作为 EVS 请求的唯一位置来源。

## 方案

每个 UP chunk 发送两帧，二者共用一个 seqno：

- 主帧：当前 chunk 的最终 embedding，布局不变；
- aux 帧：`int64 [chunk_rows, 3]`，当前 chunk 的权威 M-RoPE 行。

EVS 开启时 aux 固定覆盖 chunk 的**每一行**，包括纯文本 chunk 和视频之后的文本。
这样无需在 `RangeNotify` 中声明数据相关的行数，位置行序与主帧行序一一对应。

### 边侧

- 首次调度请求时，从 `NewRequestData` 保存完整 prompt token ids 和原始
  `[3, prompt_len]` 位置；文本请求使用顺序位置。
- `LwdEdgeMmCache.gather_chunk_by_request` 保留请求边界。
- 含多模态行的普通 chunk 调用模型原生 `recompute_mrope_positions`，保存返回的
  权威位置，并复制 modality 元数据到剥离后的 embedding。
- 同一 prompt offset 重放或 refill 不再次平移位置，只剥离 5 列。
- 位置状态保留到请求结束；abort/finish 与 MM feature 一起释放。

### 云侧

- `RangeNotify` 的 hint 声明 `aux_rows = chunk_rows`。
- host stager 为每个请求保存全 prompt 的 pinned int64 位置 buffer。
- 主帧和 aux 帧在同一个 D2H completion event 下完成；只有两者都 host-visible 后才
  推进 W1。
- runner 在原生 `_prepare_inputs` 前覆盖本次 prompt window，并从完整位置更新
  `mrope_position_delta`；TP rank 通过同一连接广播位置窗口。

## 前缀缓存策略

含视频的 EVS 请求在 probe 前设置 `skip_reading_prefix_cache=True`。

原因：命中区域如果覆盖视频，edge 不会得到该视频的 encoder 输出，无法重建被跳过
行的保留掩码和后续位置。首版不尝试“只允许第一个视频之前命中”或缓存剪枝位置。
图片和纯文本请求仍可使用前缀缓存。

## 预算与协议

- encoder token 预算按 `video_grid_thw` 的原始视觉 token 计算，不使用 EVS 剪枝后的
  prompt 行数；EVS 只减少 LLM prefill、KV 和 UP embedding，不减少视觉塔输入。
- host UP block 自动容量加入每 token 24 字节的 aux 开销。
- `LWD_LINK_PROTOCOL_VERSION = 2`。旧云侧不会消费 aux 行，会继续使用未剪枝位置，
  因此边云混版本必须在握手失败，不能降级运行。
- MM ABI 仍为 `mm2`；`video_pruning_rate` 和处理器配置已在现有指纹中。

## 失败边界

- 位置状态缺失、payload 长度不符、模型没有 `recompute_mrope_positions`、aux 行数与
  chunk 不符均 fail-fast。
- 主帧或 aux 任一 staging 未完成都不会推进 arrival watermark。
- 视频请求绕开前缀读缓存后，客户端 `cached_tokens` 应为 0；这是预期行为。

## 验证要求

- 单测：位置重算只执行一次、refill 不二次平移、encoder budget 使用原始网格、
  aux staging 几何与释放、hint 行数、模型/runner/method gate。
- 真机：与集中式同配置的 greedy 输出和位置张量对照；覆盖跨 chunk、零保留帧、
  图片+视频、多视频、并发、abort、MTP、TP 广播和 UCX/HCCL 数据面。
