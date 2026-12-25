# imageai-plugin 规划（P0 / P1 / P2）

本文是 `imageai-plugin` 仓库的建设方案，同时记录它对 `image-plugin-sdk` 与
`ImageViewer` 的改动要求。结论先行：**AI 能力作为第三个进程外插件接入，不并入
`imagegl-plugin`，也不让 `ImageViewLib` / `ImageViewApp` 引入任何推理依赖。**

## 1. 定位与边界

| 项 | 结论 |
|---|---|
| 形态 | 独立插件仓库，产物 `imageai_plugin.dll` / `libimageai_plugin.so`，由 `ivplugin-host` 沙箱承载 |
| 通信 | 现有 wire protocol v1 + `wire_ext.h`（共享 arena、streamed outputs），不新增帧类型 |
| 依赖 | ONNX Runtime（CPU / DirectML / CoreML）；ARM64 另备 ncnn Vulkan 路径 |
| 权重 | 不进本仓库源码树，随本仓库 release 包分发到 `<app>/plugins/imageai/models/` |
| 许可 | 本仓库与 `imagegl-plugin` 保持一致（GPL-3.0 + 独立签发）；**权重许可逐模型核对** |
| 与 ImageViewer 的关系 | ImageViewer 只加 job / 面板 / 门控；绿色包不含本插件，`cmake/package.cmake` 不得回填插件拷贝 |

## 2. 能力范围

| 阶段 | 能力 | 模型候选 | 权重许可 | 说明 |
|---|---|---|---|---|
| P0 | AI 超分 2× / 4× | Real-ESRGAN、Real-CUGAN | BSD-3-Clause、MIT | 与 Anime4K 超分并列，由用户选后端 |
| P0 | AI 去噪 / 轻量修复 | SCUNet、NAFNet | 逐个核对 | 输入输出同尺寸，最适合验证链路 |
| P1 | 抠图（alpha / 去背） | BiRefNet、RMBG 系列 | MIT、**RMBG-1.4 为 CC BY-NC，禁止商用** | 输出 RGBA，alpha 单独一路 |
| P1 | 物体擦除 / 去路人（inpaint） | LaMa | Apache-2.0 | 需要 mask 输入 |
| P2 | 语义分割 / 主体框选 | SAM ViT-B | Apache-2.0 | 权重较大，会话常驻 |
| P2 | 打标 / OCR | Florence-2、PaddleOCR | MIT、Apache-2.0 | 文本结果走 `IVP_FORMAT_BYTES` |

首版**不做** VLM/LLM 描述类能力：权重与显存需求和"图像工具"形态不匹配，收益难以量化。

## 3. SDK 契约扩展（append-only，不改现有语义）

不能复用 `IVP_OP_SCALE` / `IVP_OP_DENOISE`：`imageplugin_client` 按 opcode 选插件取
`plugins.conf` 中 priority 最高的那个，复用会让 `imagegl-plugin` 抢走调度，用户无法在
UI 上真正选择"AI 后端"。

### 3.1 新增 opcode（`include/imageplugin/types.h`）

```c
IVP_OP_AI_SUPERRES   = 11
IVP_OP_AI_RESTORE    = 12
IVP_OP_AI_DENOISE    = 13
IVP_OP_AI_MATTING    = 14   /* P1 */
IVP_OP_AI_INPAINT    = 15   /* P1 */
IVP_OP_AI_SEGMENT    = 16   /* P2 */
IVP_OP_AI_CAPTION    = 17   /* P2 */
IVP_OP_QUERY_MODELS  = 18   /* query-class，照 IVP_OP_QUERY_PERF 的做法 */
```

对应 `IVP_CAP_*` 位；`IVP_CAP_BIT(op) = 1 << (op - 1)`，18 以内不越界。

### 3.2 新增 config（`include/imageplugin/configs.h`）

```c
#define IVP_AI_MODEL_ID_MAX 64

enum
{
    IVP_BACKEND_AI_AUTO = 0,   /* 插件自选 */
    IVP_BACKEND_AI_CPU  = 1,   /* ORT CPU EP */
    IVP_BACKEND_AI_DML  = 2,   /* ORT DirectML EP（Windows） */
    IVP_BACKEND_AI_CORE_ML = 3,/* ORT CoreML EP（macOS） */
    IVP_BACKEND_AI_VULKAN  = 4 /* ncnn Vulkan（ARM64 / Glenfly） */
};

enum { IVP_AI_PRECISION_AUTO = 0, IVP_AI_PRECISION_FP32 = 1, IVP_AI_PRECISION_FP16 = 2 };

typedef struct IvpAiConfig
{
    uint32_t struct_size;
    int32_t  enabled;
    int32_t  backend;       /* IVP_BACKEND_AI_* */
    int32_t  scale;         /* 超分倍数，0 = 由模型决定 */
    int32_t  tile_size;     /* 0 = 插件按显存预算自选 */
    int32_t  overlap;       /* 分块 padding 像素，0 = 用模型默认 */
    int32_t  max_vram_mb;   /* 会话与显存预算，0 = 不限 */
    int32_t  precision;     /* IVP_AI_PRECISION_* */
    int32_t  warmup;        /* 首次调用前预热 */
    char     model_id[IVP_AI_MODEL_ID_MAX]; /* 空 = 默认模型 */
} IvpAiConfig;              /* IVP_CONFIG_AI = 11 */
```

### 3.3 模型清单查询

`IVP_OP_QUERY_MODELS` 沿用 query-class 模式：一个 `IVP_ROLE_OUTPUT` +
`IVP_FORMAT_BYTES`，插件序列化 `IvpModelHeader` + `IvpModelInfo[]`，字段至少包含
`id / 显示名 / 支持的 opcode 位 / scale / 最小与最大输入边长 / 权重字节数 / 显存估算 /
sha256 / license 标识`。App 用它填模型下拉、算好目标尺寸、提前置灰，不必逐个试错。

### 3.4 版本策略

仅新增枚举与结构体，**不动 `IVP_PROTOCOL_VERSION` / `IVP_PLUGIN_ABI_VERSION`**；
SDK 发次版本（当前各仓库 pin `sdk-v1.4.0`，本方案落到 `sdk-v1.5.0`），并同步
`imagegl-plugin` / `ivplugin-client` / `ivplugin-host` / `imageloader` 的 pin。

## 4. 大图、零拷贝与取消

默认策略：**宿主逐 tile 发起一次 INVOKE，插件保持无状态**。

- 进度与取消天然成立：`CancelCurrent()` 之后宿主不再发下一块，不依赖协议里
  best-effort 的 `CANCEL`；单块失败只丢一块。
- 零拷贝沿用 `AllocateArenaFor(opcode, bytes)`，输入输出都落在共享 arena，不过管道。
- 插件内部按 `model_id` **LRU 缓存推理会话**（含显存），`max_vram_mb` 触发驱逐；
  每 tile 重新加载权重会慢一个数量级，这是必须项。
- 边界处理优先 **padding + 裁边**（超分感受野通常 16~32 px），比 alpha blend 更接近
  整图推理质量；确需混合时在 float 域做线性 ramp。
- 目标尺寸先问不传像素：复用 `IVP_BUFFER_FLAG_QUERY_SIZE`。
- 输出尺寸上限保护：4× 超分下 8000×6000 → 32000×24000 ≈ 3 GB RGBA8，必须提前拒绝或
  改走分块写盘。
- 十亿像素级输入走 `imageloader` 的 `IVP_LOAD_READ_VIEW` 语义按需取 tile，整图不驻留。

需要插件内部整图上下文的算子（分割、打标）例外：由插件自己分块，宿主只发一次调用。

## 5. 推理后端

| 后端 | 覆盖 | 备注 |
|---|---|---|
| ORT + CPU EP | 全平台 | 必备兜底，六种绿色包都能跑 |
| ORT + DirectML EP | Windows x64（D3D12 → Glenfly） | P0 主力 GPU 路径 |
| ORT + CoreML EP | macOS arm64 / x64 | 与 mac 打包一起做 |
| ncnn Vulkan | Windows ARM64、Linux ARM64 | ORT 在 Win ARM64 EP 支持弱，Glenfly 目标机走这条 |
| TensorRT | 可选 | 有 NVIDIA 客户再加，不进主线 |

模型格式以 **ONNX 为单一真源**，ncnn 由脚本离线转换，避免两套权重漂移。ORT 运行库
与模型一并由本仓库 release 分发，ImageViewer 绿色包体积不受影响。

## 6. 权重分发与许可

- 权重不进 ImageViewer 仓库、不进 ImageViewer 绿色包；本仓库 release 产出
  `imageai-plugin-<arch>-<version>.zip`，内含 `imageai_plugin`、ORT 运行库、`models/`。
- 每个模型目录一份 `manifest.json`：`id`、模型版本、scale、输入约束、字节数、
  `sha256`、`license`、来源 URL。
- 完整性校验用 sha256；需要签名时复用 licchk 机制（公钥开源侧、私钥在私有签发仓库）。
- 体积过百 MB 的模型支持按需下载，下载器放 App 侧（沙箱不碰网络），落到
  `<app>/plugins/imageai/models/` 后再交给插件。
- 许可红线：本插件对外买断制商用，**禁止引入 CC BY-NC 或 research-only 权重**；这类
  模型只作为"用户自行放入 models/ 目录"的可选外挂，文档写明责任边界。
- 引入任何 AGPL 实现代码视为不可接受。

## 7. ImageViewer 侧改动清单

| 文件 | 改动 |
|---|---|
| `ImageViewApp/plugins/ivplugin-client/include/imageplugin_client.h` | 新增 `AiSuperres()` / `AiDenoise()` / `QueryModels()` 包装与 `AiParams` |
| `ImageViewApp/app/ai_job.h` / `ai_job.cpp`（新） | 照 `superres_job.cpp`、`denoise_job.cpp` 的 job 模式：工作线程分块、进度、取消、arena 分配 |
| `ImageViewApp/app/superres.cpp`、`denoise_window.cpp` | 后端选择加入 AI 项，门控改为 `HasOp(IVP_OP_AI_SUPERRES)` 且模型清单非空 |
| `ImageViewApp/app/main_menu_bar.cpp` | `Operation > AI ...` 子菜单，缺失时置灰并显示 `LastError()` |
| `ImageViewApp/app/plugin_menu.cpp` | 展示 imageai 状态、版本、模型清单 |
| `ImageViewApp/res/i18n_zh_CN.lang` | 同步全部新增中文文案 |
| `ImageViewApp/plugins/plugins.conf` | 增加 `imageai` 条目（独立 opcode，与 imagegl 不冲突） |

## 8. 质量与一致性约束

1. P0 只支持 **sRGB 8-bit**。16-bit / HDR（PQ、HLG）输入要么先 tone-map 并明确提示
   "AI 精度为 8bit"，要么直接禁用，禁止静默降位深。
2. alpha 单独处理：超分、去噪只跑 RGB，alpha 最近邻放大后回贴。
3. EXIF orientation 先归一化再推理，否则分块坐标全错。
4. **绝不覆盖原文件**，AI 结果一律另存或写入 job 输出目录。
5. 结果对比用现有 `COMPARE` 模式做 A/B，比任何主观描述都更有说服力。
6. 首次调用含会话初始化与管线编译开销，UI 需提示"首次较慢"并支持预热。
7. 推理永远在 job 线程，UI 线程只 pump 结果，沿用 `job_base` 约定。
8. fp16/fp32、CPU/GPU 结果存在细微差异，不承诺 bit-exact。

## 9. 阶段计划与验收

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| P0 | 超分 + 去噪；ORT CPU/DML；宿主分块；模型清单查询；插件菜单展示 | 链路通、可取消、百万像素图不爆内存、App 侧无推理依赖 |
| P1 | 抠图 + inpaint；共享 arena 全通；FP16；显存自适应 tile；批量 AI 模式（`batch_ai.cpp`）；复用 `perf_registry` 出性能 | 千兆像素输入按 tile 处理成功、显存预算生效、性能可观测 |
| P2 | 分割 / 打标 / OCR；ncnn Vulkan 补 ARM64；模型按需下载 | Win/Linux ARM64 可用、模型下载与校验闭环 |

## 10. 主要风险

- **显存与超大输出**：靠 tile 上限 + 显存预算驱逐 + 输出尺寸拒绝策略兜底。
- **Win ARM64 后端缺失**：先在目标机（Glenfly Arise2050 ARM64）实测 ORT EP，不可用
  立即切 ncnn Vulkan，避免把 ARM64 拖到 P2 才发现。
- **模型许可与商用冲突**：选型前先过许可表，NC 权重一律外挂。
- **主观质量争议**：所有算子都必须能在 `COMPARE` 里 A/B，否则不进入 P0。

## 11. 实现现状

已完成（本仓库 + `image-plugin-sdk`）：

| 位置 | 内容 |
|---|---|
| `image-plugin-sdk` 的 `types.h` / `configs.h` / `ai.h` | SDK 1.5.0：`IVP_OP_AI_*`(11..17)、`IVP_OP_QUERY_MODELS`(18)、对应 `IVP_CAP_*`、`IvpAiConfig`(100 B)、`IvpQueryModelsConfig`(16 B)、模型清单 blob（header 48 B + record 440 B）；协议版本与插件 ABI 版本均未变 |
| `src/imageai_plugin_entry.cpp` | `ivPluginGetApiV1`、AI 与查询分发、perf 计时；保留位 opcode 显式回 `IVP_STATUS_UNSUPPORTED` |
| `src/ai_ops.cpp` | 配置校验、`ResolveScale`、`ResolveOverlap` 夹取、边缘复制 padding + 裁边 |
| `src/model_registry.cpp` | `models.conf` 解析、可用性判定、清单序列化（超容量按整条记录丢弃） |
| `src/perf_registry.cpp` | `IVP_OP_QUERY_PERF` 聚合快照 |
| `src/backend_null.cpp` | P0 后端占位：无引擎时回 `IVP_STATUS_NOT_AVAILABLE`，能力位为 0 |
| `tests/ai_core_test.cpp` | 清单解析/序列化、padding 与裁边几何、perf 聚合、配置校验 |

与原计划的两处偏差，均为实现时定下的简化，后续不再回改：

1. 模型清单用 `models/models.conf`（INI）而不是每模型一份 `manifest.json`：沙箱进程不引入
   JSON 依赖，且键值格式可忽略未知键、向前兼容。若确需 JSON 清单，P1 再作为附加文件出现，
   `models.conf` 始终是唯一入口。
2. `IvpAiConfig` 不带独立 `op` 字段：算子由 opcode 表达，配置里再写一份会产生两处真源。

P0 剩余：ONNX Runtime 后端（`AiBackend` 的唯一实现）、宿主侧分块与 job、ImageViewer 侧
`imageplugin_client` 的 AI 包装与 `plugins.conf` 的 AI 名称表。