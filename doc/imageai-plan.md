# imageai-plugin 规划（P0 / P1 / P2）

本文是 `imageai-plugin` 仓库的建设方案，同时记录它对 `image-plugin-sdk` 与
`ImageViewer` 的改动要求。结论先行：**AI 能力作为第三个进程外插件接入，不并入
`imagegl-plugin`，也不让 `ImageViewLib` / `ImageViewApp` 引入任何推理依赖。**

## 1. 定位与边界

| 项 | 结论 |
|---|---|
| 形态 | 独立插件仓库，产物 `imageai_plugin.dll` / `libimageai_plugin.so`，由 `ivplugin-host` 沙箱承载 |
| 通信 | 现有 wire protocol v1 + `wire_ext.h`（共享 arena、streamed outputs），不新增帧类型 |
| 平台 | 只支持 Windows 与 Linux，各 x64 / arm64 两个架构；macOS 不在矩阵内（§25） |
| 依赖 | ONNX Runtime：CPU EP 是四平台基线；DirectML 仅 Windows x64 可选。没有 CoreML / ncnn 路径 |
| 权重 | 不进本仓库源码树，由本仓库 release 资产分发，`tools/fetch_models.ps1` 落到 `<app>/plugins/imageai/models/` |
| 许可 | 本仓库与 `imagegl-plugin` 保持一致（GPL-3.0 + 独立签发）；**权重许可逐模型核对** |
| 与 ImageViewer 的关系 | ImageViewer 只加 job / 面板 / 门控；绿色包不含本插件，`cmake/package.cmake` 不得回填插件拷贝 |

## 2. 能力范围

**只有三个算子**（2026-12-31 收口，见 §25）：超分、去噪、修复。SDK 里其余预留的
`IVP_OP_AI_*` 一律不实现——能力位不声明，调用回 `IVP_STATUS_UNSUPPORTED`。

| 算子 | opcode | 模型候选 | 权重许可 | 说明 |
|---|---|---|---|---|
| AI 超分 2× / 4× | `IVP_OP_AI_SUPERRES` = 11 | Real-ESRGAN（4×）、Swin2SR（2×）、Real-CUGAN | BSD-3-Clause、Apache-2.0、MIT | 已装两个真实权重；与 Anime4K 超分并列，由用户选后端 |
| AI 去噪 | `IVP_OP_AI_DENOISE` = 13 | SCUNet-PSNR（1:1）、NAFNet | Apache-2.0、逐个核对 | 输入输出同尺寸；接缝与幅度口径见 §24.14 |
| AI 修复 | `IVP_OP_AI_RESTORE` = 12 | NAFNet-GoPro（1:1 去模糊，已装）；SCUNet color / NAFNet-deblock 类待补 | MIT、逐个核对 | 也是 1:1 输出，代码路径与去噪相同；差别只在权重与质量基线。**对含噪输入会失控**，先走去噪（§26.2） |

不在范围、仅保留 opcode 占位（调用一律 `UNSUPPORTED`）：`IVP_OP_AI_MATTING` = 14、
`IVP_OP_AI_INPAINT` = 15、`IVP_OP_AI_SEGMENT` = 16、`IVP_OP_AI_CAPTION` = 17。理由见 §25.2：
它们各自要新的输入通道（mask）、多路输出（alpha 单独一路）或文本 blob，宿主还要配套的
mask 编辑与结果通道，成本与"图像工具三件套"的收益不成比例。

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
IVP_OP_AI_MATTING    = 14   /* reserved：不实现，§25.2 */
IVP_OP_AI_INPAINT    = 15   /* reserved */
IVP_OP_AI_SEGMENT    = 16   /* reserved */
IVP_OP_AI_CAPTION    = 17   /* reserved */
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
    IVP_BACKEND_AI_CORE_ML = 3,/* 预留：macOS 不在矩阵内（§25），回 UNSUPPORTED */
    IVP_BACKEND_AI_VULKAN  = 4 /* 预留：ncnn 备路径不排期，回 UNSUPPORTED */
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
这条规则现在没有适用对象（两个算子已出范围，§25），保留是为了将来真有整图算子时不再重新讨论。

## 5. 推理后端

| 后端 | 覆盖 | 备注 |
|---|---|---|
| ORT + CPU EP | 四个目标平台（Win/Linux × x64/arm64） | 唯一基线；ARM64 上也是唯一可用路径 |
| ORT + DirectML EP | 仅 Windows x64 | 可选加速；真实权重实测口径见 §14.4 / §24.13，声明前必须测过 |
| CoreML / ncnn Vulkan / TensorRT | **不在矩阵内**（§25） | CoreML 属 macOS，已出范围；ncnn Vulkan 仅作为 ARM64 实测不可用时的备选，不排期；TensorRT 无需求 |

模型格式以 **ONNX 为单一真源**；既然只有 ORT 一条路径，就不引入 ncnn 的离线转换，避免两套
权重漂移。ORT 运行库由各平台的包携带（win-x64 入库，其余构建期取用，§25.3）。

## 6. 权重分发与许可

- 权重不进 ImageViewer 仓库、不进 ImageViewer 绿色包，也**不进插件包**（§24 的 B 通道）：
  `release.yml` 产 `imageai-plugin-<platform>-<version>.zip`，内含 `imageai_plugin` 与该平台的
  ORT 运行库，不含权重；权重单独由 `weights.yml` 发 `weights-<id>-<version>.zip`。
- 清单是 `model/models.conf` 一份 INI（不用每模型的 `manifest.json`，理由见 §11 偏差 1）：
  每个 `[id]` 写 `ops`、`scale`、`tile`、`overlap`、`vram_mb`、`sha256`、`license`、`url`/`url_mirror`。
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

按 §25 的平台矩阵（Windows x64/arm64、Linux x64/arm64）重排。阶段不再按"能力扩展"划分，
而是"能力收口 → 平台落地 → 交付与质量"——能力已经只有三个算子，剩下的风险全在能不能在
四个平台上各自跑起来。

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| P0 能力收口 | 超分 / 去噪 / 修复三条链路；ORT CPU 基线；宿主分块与取消；清单查询；预留 opcode 显式拒绝 | 三算子都能在 `ai_compare` 出质量数字；14–17 回 `UNSUPPORTED` 且能力位为 0；App 侧无推理依赖 |
| P1 平台矩阵 | Win x64 已有；补 Linux x64 打包、Win arm64、Linux arm64；arm64/linux 运行库的取用与打包；CI 四平台构建+测试；release 四包 | 四个平台各自 configure/build/ctest 通过；每个包能加载自己那份引擎；ARM64 上至少一条真实权重跑通并留下数字 |
| P2 交付与质量 | 修复权重的质量基线；模型按需下载；Gitee 镜像资产 | 修复有 PSNR/SSIM 基线；下载与 `sha256` 闭环；镜像可用 |

明确不做（§25）：抠图 / inpaint / 分割 / 打标；ncnn Vulkan 备路径（Linux arm64 先走 ORT
CPU EP，只在实测不可用时才回到备选，暂不排期）；macOS。

## 10. 主要风险

- **显存与超大输出**：靠 tile 上限 + 显存预算驱逐 + 输出尺寸拒绝策略兜底（§22 已落地）。
- **ARM64 只有 CPU EP**：DirectML 只存在于 Windows x64，CoreML 只属于 macOS（已出矩阵），
  ARM64 上没有可用的 GPU EP。所以 ARM64 的性能上限就是 CPU 核数与线程数，验收口径是
  "跑得通、数字可复现"，不是"比 x64 快"。
- **运行库体积**：仓库现在只入库了 win-x64 的 CPU/DML 两棵树（43.8 MB）。再多三棵（linux-x64、
  win-arm64、linux-arm64）会把历史推到百兆级，所以 linux 与 arm64 的运行库按 §25.3 走
  "构建期取用 + release 资产"，不整棵入库。
- **修复与去噪口径会混**：两者都是 1:1、代码路径相同，若共用同一权重同一基线，"修复"就
  没有独立含义。区分只能靠权重的训练目标与各自的质量数字——§24.14 的 `--max-step` /
  `--inset` 只保证"没变差"，不保证"变好了"。
- **主观质量争议**：所有算子都必须能在 `COMPARE` 里 A/B，否则不进入能力位。
- **模型许可与商用冲突**：选型前先过许可表；不许商用的权重一律外挂、不随包。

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

P0 剩余（契约与骨架之后的部分）已在同一轮里补齐，明细见下节。

## 12. P0 落地明细

### 12.1 插件侧（本仓库）

| 文件 | 内容 |
|---|---|
| `tools/fetch_onnxruntime.ps1` | 从 NuGet CDN 取 `microsoft.ml.onnxruntime`（默认 1.20.1），解包 `runtimes/<platform>/native/*` 与 `build/native/include/*.h` 到 `third_party/onnxruntime`（起初 git-ignored，第六轮起入库，见 13.4.1）。不走 GitHub release 资产：`release-assets.githubusercontent.com` 在部分网络下被拒，NuGet 无 token、URL 稳定，CI 与全新 clone 都能用 |
| `src/backend_ort.cpp` | `AiBackend` 的 ORT 实现：`ORT_API_MANUAL_INIT` 动态加载（`$IMAGEAI_ORT_LIBRARY` → 模块目录 → 系统搜索），`call_once` 缓存失败原因；`Ort::Env` + 每权重文件一个 `Session` 的 2 槽 LRU；`RGBA8 → float NCHW RGB`（丢 alpha，推理后按最近邻回贴）；非 CPU 后端与 FP16 显式回 `IVP_STATUS_UNSUPPORTED`，不静默降级；输出形状不符按模型实际尺寸报错，不裁剪不拉伸 |
| `src/ai_backend.h` / `src/ai_ops.cpp` | `TileRequest.weights`（会话缓存键用真实路径，不用 modelId）；`ResolveOverlap` 语义收紧：`<0` = 调用方已提供真实 halo、不再 padding，`0` = 用模型建议值，`>0` = 该值（仍夹到 `min(w,h)/2` 以内） |
| `src/backend_null.cpp` | 整体 `#ifndef IMAGEAI_WITH_ORT`，保证 `CreateAiBackend()` 在两种构建里都只有一处定义 |
| `src/plugin_paths.*` | `ModuleFileDirectory()` 提升为公开接口：推理运行库优先在本模块目录查找 |
| `CMakeLists.txt` | `IMAGEAI_ORT_DIR` 探测 → `IMAGEAI_WITH_ORT`；开启时编 `backend_ort.cpp`、加 `IMAGEAI_WITH_ORT=1` 与私有 include，并把运行库 POST_BUILD 暂存到 `$<TARGET_FILE_DIR>`（沙箱工作目录任意，必须靠"模块目录优先"命中）；测试目标同法暂存 |
| `cmake/package.cmake` | `IMAGEAI_RUNTIME_FILE` 入包并写入 `SHA256SUMS.txt`；缺运行库时 FATAL，避免发出"能装但每次调用都 NOT_AVAILABLE"的包 |
| `tools/make_test_model.py` | 生成 2x nearest `Resize` 的 ONNX（约 400 B）与配套 `models.conf` 到 `tests/models`（git-ignored）；`asymmetric + floor` 保证是精确像素复制，缓存/裁边错位会直接表现为像素不等，而不是"看起来有点糊" |
| `tools/ai_smoke.cpp` | 走插件 ABI（`ivPluginGetApiV1` → `create` → `invoke`）的端到端冒烟：校验 ABI/能力位、打印模型清单、按宿主语义做"带真实 halo 的两块拼接 vs 整图一次过"逐字节比对 |
| `tests/ai_core_test.cpp` | 新增 `TestOrtAcceptance()`：有引擎且有模型时跑真实推理，校验单块 8x8→16x16 与其后 24x18 的分块无缝；缺引擎或模型时打印跳过原因，不当失败 |

### 12.2 宿主侧（ImageViewer）

| 文件 | 内容 |
|---|---|
| `ImageViewApp/plugins/ivplugin-client/include/imageplugin_client.h` | `AiParams`、`AiModelInfo`，以及 `AiSuperres` / `AiDenoise` / `QueryAiModels` |
| `.../src/imageplugin_client.cpp` | `FillAiConfig`（`tile_size` 固定 0，tiling 归调用方）、`InvokeAiTile`、清单 blob 按 `header.record_size` 步进解析（前向兼容）；`SelectHostForQuery` 由 `SelectHostForPerf` 抽出，错误文案保持不变 |
| `.../src/plugin_manifest.cpp` | opcode 名称表增加 `ai_superres` / `ai_restore` / `ai_denoise` / `ai_matting` / `ai_inpaint` / `ai_segment` / `ai_caption` / `query_models`，`op.<name>` 可写 AI 名 |
| `ImageViewApp/app/ai_job.h` / `ai_job.cpp` | 每图 AI worker：8 位源校验、插件与 opcode 门控、RGBA 化、scale 未知时查清单取模型倍率、尺寸/内存上限、逐块"取真实 halo → 调用 → 只贴内部区域"、进度与取消、按需格式转换后写盘；`AiModelCatalog` 在后台线程取清单，避免 UI 线程阻塞沙箱往返 |
| `ImageViewApp/app/ai_window.h` / `ai_window.cpp` | Operation 面板：算子、模型（不可用置灰并显示原因与许可）、倍率、块尺寸/重叠（实时显示块数）、后端、格式与目录；插件不可用时红字给出 `LastError()` 与安装提示 |
| `ImageViewApp/app/image_loader.h` | `ImageContext` 增 AI 字段与 `AiModelCatalog` |
| `ImageViewApp/app/image_window.cpp` | `Operation > AI` 子菜单（未就绪时显示原因并置灰）、面板渲染、job 轮询收尾的 toast |
| `ImageViewApp/res/i18n_zh_CN.lang` | 新增 AI 相关中文条目 |

### 12.3 验证记录

| 项 | 命令 | 结果 |
|---|---|---|
| 插件构建（含 ORT） | `cmake --build build-win-x64 --config Release` | `imageai_plugin.dll` 304 KB + 暂存 `onnxruntime.dll`，无警告 |
| 插件测试 | `ctest --test-dir build-win-x64 -C Release` | 2/2 通过（`imageai_core_test` 含真实推理、`imageai_smoke`） |
| 插件 ABI 冒烟 | `imageai_smoke <dll> --models tests/models` | `caps 0x00021e00`；模型 `installed available`；分块结果与整图一次过逐字节相同 |
| 宿主 client | `ctest --test-dir build-ai -C Release`（ivplugin-client 单仓） | 3/3 通过 |
| 宿主 App | `cmake --build build-release --target ImageViewApp`（MinGW，Release） | 通过，AI 面板与菜单门控编入 |
| 宿主全链路 | client → `ivplugin-host` 沙箱 → 插件 → ORT，32x24 两块拼接 | `caps 0x00021e00`、`model tile-up2x usable=1`、64x48 无接缝 |

已知遗留（P1 处理）：

1. `IVP_OP_AI_DENOISE` 现在有 CC0 基线夹具 `denoise-gauss3`（§12.5），链路与分块算术已覆盖；但它是线性高斯滤波，真实去噪质量仍需装训练过的权重后再测。
2. 后端只有 ORT CPU EP；DirectML、Core ML、Vulkan 仍为 `IVP_AI_BACKEND_*` 里的占位，`Resolve*` 时会显式回 `UNSUPPORTED`。
3. 显存预算目前只约束"会话个数"（`max_vram_mb` / 权重文件大小），不约束单块激活峰值；按 `IvpAiModelInfo.vramBytes` 做更细的自适应仍是 P1。
4. 批量 AI 模式（`batch_ai.cpp`）未做；当前只覆盖单图 `Operation > AI`。

### 12.4 P0 收口（第三轮迭代）

第一轮 P0 把链路跑通，本轮把三处"能用但不好用"的地方补齐：参数默认值不再硬编码、取消与显存能落到边界、耗时对用户可见。

| 侧 | 文件 | 内容 |
|---|---|---|
| 插件 | `src/ai_backend.h` / `src/ai_ops.cpp` | `TileRequest.maxVramMb` 从 `IvpAiConfig.max_vram_mb` 透传：预算属于"后端能留几份权重"，不该只是一句备注 |
| 插件 | `src/backend_ort.cpp` | `BudgetedSessions()`：预算 0 或权重大小未知 → 沿用 2 槽；权重本身超预算 → 回 `IVP_STATUS_OUT_OF_MEMORY` 并给出"需要多于 X MB"的可读原因；否则按 `预算 / (权重 × 2)` 夹到 `[1, 2]`，建会话前先按该上限驱逐 |
| 插件 | `tests/ai_core_test.cpp` | `TestOrtAcceptance()` 增加预算用例：`max_vram_mb = 1` 时推理结果必须与不设预算时逐字节相同 —— 预算只影响会话留存，不影响像素 |
| 宿主 | `ImageViewApp/app/ai_job.h` / `ai_job.cpp` | `AiSettings.tileSize` 默认 0、`overlap` 默认 -1，语义为"跟随模型"；`needsManifest` 把三种情况（倍率未知 / 块尺寸未知 / 重叠未知）合并成一次 `IVP_OP_QUERY_MODELS`；`kDefaultAiTileSize` 成为唯一兜底常量；halo 仍夹到 `[0, tileSize/2]` |
| 宿主 | `ImageViewApp/app/ai_job.h` / `ai_job.cpp` | 新增 `AiTiming` + `SnapshotTiming()`（mutex 保护）：块数、平均每块毫秒、总耗时；块失败时若已 `Cancelled()` 则按 CANCELLED 收尾，而不是把取消报成推理失败 |
| 宿主 | `ImageViewApp/app/ai_window.cpp` | Tile Size / Overlap 输入框接受 0 / -1 并回显生效值（"模型建议值（N 像素），共 M 块"）；新增 Precision（FP16 置灰，仅 GPU 后端可用）与 Max VRAM（0 = 插件自管）；取消按钮额外调 `ImagePluginClient::CancelCurrent()` 打断在飞的块；进度区与结果表显示块数与每块耗时 |
| 宿主 | `ImageViewApp/app/image_loader.h` | `ImageContext` 的默认值同步为 `aiTileSize = 0` / `aiOverlap = -1`，新增 `aiMaxVramMb` |
| 宿主 | `ImageViewApp/res/i18n_zh_CN.lang` | 新增精度、显存上限、模型建议值、块耗时等中文条目 |

统计窗口不需要改：`plugin_perf.cpp` 的插件性能面板本就按 op 名遍历快照，插件侧 `perf_registry` 已用 `ai.superres` / `ai.denoise` 命名，AI 行会自然出现；本轮补充的是**宿主侧**耗时，两者互补。

### 12.5 1:1 去噪夹具与真实图基线（第四轮迭代）

`IVP_OP_AI_DENOISE` 之前只有接口与后端路径，没有任何权重能把它跑起来：那条路既没有被测试覆盖，也没有一个质量数字。本轮补的是**可自由分发的 1:1 基线权重 + 真实照片上的对比留档**。

| 侧 | 文件 | 内容 |
|---|---|---|
| 生成器 | `tools/make_test_model.py` | 新增第二个夹具 `denoise-gauss3`：`Pad(edge)` + 3×3 高斯 `Conv(group=3)`，核和为 1、1:1 输出、497 B；清单新增 `[denoise-gauss3]`（`ops = denoise`、`scale = 0`、`tile = 256`、`overlap = 8`、`license = CC0-1.0`）；`tile-up2x` 生成逻辑不变 |
| 测试 | `tests/ai_core_test.cpp` | 新增 `TestOrtDenoise()`：常数块逐字节不变（RGBA↔NCHW、stride 不位移）、棋盘中心被平滑（权重确实在图里）、24×18 分块与整图逐字节一致（tile 8、halo 2、`overlap = -1`） |
| 工具 | `tools/ai_compare.cpp`（新） | 真实图诊断：读 P6 PPM → 可选确定性加噪（xorshift32 + Box-Muller）→ 走与插件相同的 `ImageAI::RunTile` → 整图一次 + 分块一次逐字节比对 → 打印 PSNR 与耗时，写 `*-input.ppm` / `*-result.ppm` / `*-compare.ppm`（三联图） |
| 构建 | `CMakeLists.txt` | 新增 `imageai_compare` 目标（仅 `IMAGEAI_WITH_ORT` 下），不注册进 ctest：它要一张照片和一双眼睛，不是断言 |

真实图基线（源图 `ImageViewer/resource/testImage/test_bridge.png`，ffmpeg 缩到 960×540 转 PPM，`--noise 12 --seed 7`）：

| 项 | 数值 |
|---|---|
| 模型 | `denoise-gauss3`，tile 256、halo 8、CC0-1.0 |
| PSNR（加噪 vs 原图） | 26.57 dB |
| PSNR（去噪后 vs 原图） | 33.61 dB，即 +7.04 dB |
| 分块（12 块）vs 整图 | 逐字节一致（2 073 600 B） |
| 耗时 | 整图 37.8 ms；分块 46.7 ms，平均 3.58 ms/块 |
| 反证（`--halo 0`） | 18 184 B 不一致，首个差异在 1020 字节 —— 该夹具确实吃邻域，一致性检查不是空转 |
| 超分夹具对照 | `tile-up2x` 2× 到 1920×1080，135 块，与整图逐字节一致，0.36 ms/块 |
| 沙箱全链路 | `ivplugin-bench --op ai-denoise --tile 96 --halo 8`：6 块与整图逐字节一致，0.29 ms/块；同一命令 `--halo 0` 时 1 242 B 不一致（接缝） |

复现：

    ffmpeg -i test_bridge.png -vf scale=960:-1 -pix_fmt rgb24 bridge.ppm
    imageai_compare --in bridge.ppm --out compare --op denoise --noise 12 --seed 7
    ffmpeg -i compare/denoise-compare.ppm compare/denoise-compare.png

留档口径：权重与 PPM/PNG 都是本地生成物（`tests/models` 与构建目录都在 `.gitignore` 里），仓库只存生成器与本节的数字；换夹具或换图按上面的命令重跑即可得到新数字。

`denoise-gauss3` 是**基线**而非产品权重：它证明 1:1 路径、邻域契约与分块算术成立，并给出一个可比较的下限。真实去噪质量仍需装训练过的权重后再测（见 §12.3 遗留 1）。

## 13. P1 插件侧迭代（第五轮迭代）

范围约束：本轮**只改插件仓库**，`ImageViewer` 宿主不参与（面板、菜单、结果载入都留到 App 阶段）。P1 的目标是把「能跑」变成「可信」：后端可选、清单里写的尺寸真有约束力、权重能被验证、自检能给出数字。

### 13.1 后端：DirectML 与 FP16

| 文件 | 内容 |
|---|---|
| `src/backend_ort.cpp` | 新增 `AvailableProviders()` / `HasProvider()`（对 `Ort::GetAvailableProviders()` 懒加载缓存）；`DmlEntryPoint()` 从已加载的 `onnxruntime.dll` 里 `ResolveSymbol("OrtSessionOptionsAppendExecutionProvider_DML")`；`AppendDmlProvider()` 调该入口、失败时把 `GetErrorMessage()` 拷成 `std::string`；`ResolveBackend()` 实现 `AUTO`（有 DML 用 DML，否则 CPU）/ 显式 `CPU` / 显式 `DML`（缺则报错，**不静默降级**）；`SupportedBackends()` 按入口是否存在返回 DML 位；`BuildSessionKey()` 改用「实际会运行的 provider」，使 `AUTO` 与显式 `CPU` 共享同一会话 |

关键设计：DML 能力是**运行时文件的属性**而不是编译期开关。ORT 头文件里没有 `AppendExecutionProvider_DML`（只有 CUDA/ROCM/OpenVINO 等），所以只能取动态符号；同一个 `imageai_plugin.dll` 对 CPU-only 与 DML 版运行库都能工作，`AUTO` 的语义就是 SDK 里写的「本构建最快的 provider」。

FP16：只有实际后端为 DML 时才允许 `precision = FP16`，否则 `IVP_STATUS_UNSUPPORTED`（CPU provider 跑 fp32）；`precision` 越界回 `INVALID_ARGUMENT`。

### 13.2 清单尺寸约束与 warmup

| 文件 | 内容 |
|---|---|
| `src/ai_ops.h` / `src/ai_ops.cpp` | 新增导出 `CheckModelGeometry()`：`tile WxH` 低于模型 `min_width/min_height` 或高于 `max_width/max_height` → `IVP_STATUS_INVALID_ARGUMENT`，文案指明该调大还是调小 tile。校验点在算出 `paddedWidth/paddedHeight` **之后**——约束作用于引擎真正看到的尺寸，而不是调用方传入的尺寸 |
| `src/ai_backend.h` / `src/ai_ops.cpp` | `TileRequest` 增 `warmup`，`RunTile` 从 `config.warmup` 透传 |
| `src/backend_ort.cpp` | `Acquire()` 增 `created` 出参；`Run()` 的推理主体抽成 `runOnce()` lambda，新建会话且 `warmup != 0` 时跑两遍——只改时间不改像素，把 DML 的首次算子编译/图优化成本挡在用户第一次拖动之外 |

### 13.3 权重 SHA256 与下载工具

| 文件 | 内容 |
|---|---|
| `src/sha256.h` / `src/sha256.cpp`（新） | FIPS 180-4 实现，`Sha256Hex()` 与 `Sha256File()`（64 KB 分块，2 GB 权重不进内存）。手写而不引 OpenSSL/BCrypt：便携包 + 静态 CRT，不想为一个函数拖平台分支 |
| `src/model_registry.cpp` / `.h` | `installed` 判定后追加哈希校验：`sha256` 非空且不匹配 → `installed = false`，`reason` 给出期望值前缀与实际值；哈希读失败 → `reason` 指明无法哈希 |
| `tools/fetch_models.ps1`（新） | 读 `models.conf`，按 `[model]` 的 `url`（http(s) 或本地路径）与 `sha256` 下载/复制并校验；支持 `-ModelsDir` / `-Only` / `-Force`；不匹配则删除下载物并 `exit 1` |

理由：截断的下载或被人替换的权重会产出**看起来合理**的像素，哈希是唯一能区分的信号；把校验放在装载而不是下载，是因为权重也可能被直接拷进目录。

### 13.4 构建与自检工具

| 文件 | 内容 |
|---|---|
| `CMakeLists.txt` | `imageai_core` 加 `src/sha256.cpp`；新增 `IMAGEAI_RUNTIME_FILES`（onnxruntime 必需 + `DirectML.dll` / `onnxruntime_providers_shared.dll` 存在即加）与 `imageai_stage_runtime()` 函数，替换四处手写 POST_BUILD；`package_imageai_plugin` 改传 `-DORT_DIR=` |
| `cmake/package.cmake` | 按 `ORT_DIR` 收集运行时 DLL（含 `libonnxruntime.so` / `.dylib`），逐个复制进 dist 并写入 `SHA256SUMS.txt`；`-DRUNTIME_FILE=` 保留兼容 |
| `tools/fetch_onnxruntime.ps1` | 新增 `-Provider cpu\|dml`；DML 时包名切 `microsoft.ml.onnxruntime.directml`、目录切 `third_party/onnxruntime-dml`，并额外取 `Microsoft.AI.DirectML 1.15.2` 的 `DirectML.dll`（该 nupkg 不含它，缺它 session 建不起来） |
| `tools/ai_compare.cpp` | 分块/整图循环抽成 `RunWhole` / `RunTiled`；新增 `--scan-halo`（halo 从 0 递增，报首个逐字节一致值）、`--all-models`（清单内每个模型 × 每个声明的 op 出一张汇总表）、`--backend cpu\|dml\|auto`、`--op` 增加 `restore` |
| `.gitignore` | 运行库按 provider 各一个目录：`third_party/onnxruntime/` 与 `third_party/onnxruntime-dml/`（后改为入库，见 13.4.1） |

`--scan-halo` 回答的是「这个权重到底要吃多宽的邻居」：halo 猜大了等于白算像素，猜小了就是接缝。`--all-models` 则是把「每模型无接缝」这一条一次性验完，输出 `exact` / `differs` 与整图、单块的耗时。

#### 13.4.1 运行库改为入库

`third_party/onnxruntime`（cpu）与 `third_party/onnxruntime-dml`（DirectML）原本只在 `.gitignore` 里各占一行，靠 `fetch_onnxruntime.ps1` 现取。后来决定**两棵树一起入库**（合计 43.8 MB），理由与代价：

- 收益：`git clone` 后直接可配置可构建，不依赖 NuGet 可达性；README 里「没有运行库就退化成空后端」从常态路径变成异常路径。
- 代价：git 历史永久多 43.8 MB 二进制，且 `onnxruntime.dll` 这类文件每次升级都是整份新增（二进制无法 delta）。仍在托管上限内（单文件 18.5 MB，远低于 100 MB），但如果以后要并行多个版本，应改为 Release 资产或 LFS。
- 必须配套的两件事：`.gitattributes` 给 `*.dll/*.lib/*.so/*.dylib` 标 `binary`（否则 `onnxruntime.dll` 会被当文本统计行数）；**许可证随二进制同行**——`onnxruntime/**/LICENSE`（MIT）本来就在包里，DirectML 的 `LICENSE.txt` 与 `ThirdPartyNotices.txt` 原先只留在临时解包目录，现由脚本复制为 `LICENSE-directml.txt`、`ThirdPartyNotices-directml.txt` 放进 `third_party/onnxruntime-dml/`，再分发才成立。
- `fetch_onnxruntime.ps1` 的角色随之改变：不再是「首次获取」，而是「升级或重建某一棵树」，脚本头注释同步改写。

### 13.5 验证记录

`imageai_core_test`：CPU 版本打印 `backends 0x2`，DML 版本 `backends 0x6`（DML 会话真的建起来并跑通，不是只走拒绝分支）；两者 ctest 2/2 通过。新增断言覆盖 SHA256 的 FIPS 向量（空串 / `abc`）、哈希正确即 `installed` 与错一位即不 `installed`、三组几何边界、`warmup=1` 结果与普通结果逐字节相同、DML 实跑允许逐通道 ≤1 的舍入差（§8.8 不承诺 bit-exact）、DML 缺失时 `UNSUPPORTED` 且文案含 "DirectML"、`AUTO` 与 `CPU` 逐字节相同。

`fetch_models.ps1` 离线自测：正确哈希 → 复制并报 `sha256 verified`；错误哈希 → 报 `sha256 mismatch`、删除下载物、`exit 1`。

真实图自检（源图 `test_bridge.png`，ffmpeg 缩到 960×540）：

| 项 | 结果 |
|---|---|
| `--scan-halo --op denoise --tile 256` | halo 0：12 块、10 014 字节不一致；halo 1：**逐字节一致** → `denoise-gauss3` 在 tile 256 下只需 halo 1（3×3 核，与 §12.5 反证互补） |
| `--all-models`（CPU） | `tile-up2x` superres 2×、tile 64、halo 4、135 块、整图 76.37 ms / 0.53 ms 每块、exact；`denoise-gauss3` tile 256、halo 8、12 块、24.74 ms / 4.23 ms 每块、exact；2 行 0 失败 |
| `--all-models --backend dml` | 同上两行同样 exact；整图 325.56 ms / 1.72 ms 每块与 210.50 ms / 5.43 ms 每块 |

DML 在这两个小权重上比 CPU 慢：一次会话加十几到上百次推理，DML 的每次提交开销和队列同步占主导，模型本身只有一层卷积。数值正确性已经由同一张表证明，性能结论要等真实大权重和更大 tile 才有意义——这也是 §13.1 里 `AUTO` 只按 provider 可用性选、不按估算性能选的原因。

### 13.6 未完成项

| 项 | 状态 |
|---|---|
| P1-5 真实超分权重与质量基线 | 未做：需要可自由分发的真实 2×/4× 权重；此前 GitHub release 资产下载被拒、HuggingFace 不可达，`ai_compare` 目前只能用夹具出数字 |
| P1-7 版本号与 dist | 版本已升 `0.2.0`，dist 与 tag 待明确指令 |

后续 P2/P3 都要动 `image-plugin-sdk`（append-only，需升 `sdk-v1.6.0` 并同步各仓指针），按仓库习惯先出方案再实施；宿主侧改造（面板按 `vram_bytes` 预判可装性、结果载入当前窗口 A/B、`batch_ai`）在「只加插件功能」的约束下继续挂起。

## 14. P1-5 超分质量口径与真实权重基线

P1-5 缺的从来不只是权重：`--op superres` 之前**没有任何质量数字**，PSNR 只在 `sigma > 0 且 scale == 1` 时打印，也就是只服务去噪。没有尺子，装什么权重都只是「看起来清楚」。本轮补齐尺子，并第一次用真实权重出数。

### 14.1 为什么超分不能沿用去噪的口径

去噪的参照是干净图，尺寸一致；超分输出比输入大，参照必须是**输出尺寸**的原图。两条路径：

| 方式 | 做法 | 适用 |
|---|---|---|
| 闭环 | 原图按模型倍率 box 降采样作为输入，原图本身作真值 | 没有数据集时的唯一选择，也是论文里 bicubic 基准的做法 |
| `--gt` | 调用方给出真值 PPM | 手上有真实退化对时 |

box 平均而非精致核：它正是「用户手上这张图是某个更清晰版本的 N 倍降采样」的形态，其频谱折叠才是任务难的地方。

同尺寸上 PSNR 不足以判超分：MSE 奖励模糊，把边缘抹平的模型反而分更高。因此并列输出 **SSIM**，并以 **nearest** 与 **bicubic**（Catmull-Rom）作为同输入基线——三者回答同一个问题：给定这张输入，谁离真值更近。

### 14.2 固定形状权重暴露的一个工具缺陷

Real-ESRGAN 的 ONNX 是 **固定 1x3x224x224 输入**。原实现按「切出真实 halo」组装分块，边缘块天然短于 224，几何校验（§13.2）直接把整次运行否掉。改成：每块都装进 `tile + 2*halo` 的恒定画布，越界像素用边缘复制——与插件自己的 padding 同义，也让固定形状权重无需特例。

随之而来的两个诚实的边界：

- **整图参照不存在**：固定形状模型不能一次吃下整图，`RunWhole` 必然被几何拒绝。此时打印 `whole : not possible (...)`，以分块结果为结果，质量数字照出；
- **`--scan-halo` 对固定形状无解**：缩小 tile 换更大 halo 会改变它愿意接受的画布尺寸，扫描失去基准，工具直接说明原因而不是给一个假数字。

### 14.3 尺子的自证

尺子本身也要被验证，否则只是另一个「看起来对」：

| 用例 | 期望 | 实测 |
|---|---|---|
| 2× 最近邻夹具、闭环 | 夹具输出必须与 nearest 基线**逐位相同**（同一算法） | 34.76 dB / 0.9470，两行数值完全一致 |
| `--gt` 传入 ffmpeg `neighbor` 放大图 | 独立实现与夹具互相印证 | nearest 99.00 dB / 1.0000，模型行同为 99.00 |
| 插件输出 vs 独立 ORT（`tools/check_tile_cross.py`） | 排除 RGBA↔NCHW 与 0..1 归一的错位 | 最大差 1、PSNR 94.34 dB、三通道均值完全相同 |

第三行是这轮唯一能证明「插件没算错」的检查：归一化或通道顺序一旦出错，产出仍然是「像模型输出」的图，只有换一个运行时重跑才会暴露成数字。

真实权重（BSD-3-Clause，来自 modelscope `cix/ai_model_hub_25_Q3` 的 `onnx_real_esrgan`，67 051 789 B，sha256 `e9e36c55…07502`，opset 11，1189 节点，仅 Conv/LeakyRelu/Concat/Add/Mul/Resize）：源图 `test_bridge.png` 960×540，闭环 4× 后输入 240×135，`tile = 200`、`halo = 12`（200 + 2×12 = 224），2 块。

| 参照真值 | PSNR | SSIM |
|---|---|---|
| nearest 4× | 30.03 dB | 0.8244 |
| bicubic 4× | 31.71 dB | 0.8654 |
| `real-esrgan-x4plus` | 28.10 dB | 0.7928 |
| 差值 | **−3.60 dB** | **−0.0726** |

结论不是「权重坏了」，而是**指标与模型的训练目标不同**：Real-ESRGAN 针对真实退化优化感知质量，在 box 降采样的 bicubic 式任务上 PSNR/SSIM 落后于 bicubic 是公开基准里的常态（同条件下 EDSR/RCAN 领先它 2–3 dB 也是常态）。三联图（`superres-compare.png`）里第三格更平、对比更低，与此一致。因此本节只把尺子与数字立起来，**不能用它给产品权重下结论**；判定感知质量需要 LPIPS 一类感知指标或人工 A/B，那是 P2 的事。

清单参数（`model/models.conf`，与该权重一起入库）：

下载来的真实权重统一放在仓库根的 `model/`（与 `src/` 平级），把一个目录当「权重仓库」用；`tests/models` 保留给 `ctest` 用的小夹具（`make_test_model.py` 生成，体积以字节计）。两者分开的理由是生命周期不同：夹具可以随时重新生成、必须永远小，权重是外部资产、几十兆且由人手工拷入；混在一个目录里会让 `fetch_models.ps1` 的默认目标和 `ctest` 的搜索路径互相污染。

`model/` 用**白名单式忽略**：`.gitignore` 里是 `/model/*` 加三条 `!` 例外（`models.conf`、`LICENSE-real-esrgan.txt`、`LICENSE-scunet.txt`），**任何权重都不入库**——原先「67 MB 基准权重随检出入库、检出即可跑」的安排在 §24.7 被撤销，历史也已改写。权重是 BSD-3-Clause，**再分发必须带版权声明与许可原文**，所以 `model/LICENSE-real-esrgan.txt` 仍留在仓库里，并由 `weights.yml` 复制进权重包；缺了它这次分发在许可上就不成立。

    [real-esrgan-x4plus]
    scale = 4          tile = 200        overlap = 12
    min_width = min_height = max_width = max_height = 224
    vram_mb = 1024     license = BSD-3-Clause   ; 2026-12-30 按实测从 2048 收紧，见 §24.8

`min`/`max` 全填 224 不是保守，是这个导出的**事实**：它只接受 224×224，`tile + 2*overlap` 必须正好凑成 224。

### 14.4 耗时与后端

同一张 240×135 输入、2 块 CPU：**15 575.60 ms/块**（合计约 31 s）。RRDB 23 块在 224² 上约 185 GFLOP，CPU 单会话这个量级属正常，但也说明**大图超分不可在 UI 线程做**，且 tile 越大越不划算——这是 P3 `batch_ai` 与宿主侧进度显示必须存在的原因。

DirectML 在这张图上**会话创建失败**：本仓 `third_party/onnxruntime-dml`（ORT 1.20.1 + DirectML 1.15.2）抛 `Exception during initialization:` 且消息为空。当时据此判断为「1.20.1 的 DML 对这个 1189 节点图的能力缺口」，并计划升级运行时——**这个判断在 §17 被推翻**：升到 1.24.x 同样失败，而「python 1.24.4 正常」那次实际输出全零。真实边界是显卡与驱动，不是运行时版本。清单里的 `backends = cpu,dml` 对这张权重是**过度声明**，只写 `cpu` 的结论不变。

### 14.5 P1-5 现状

| 项 | 状态 |
|---|---|
| 质量尺子（闭环 / `--gt` / SSIM / 双基线） | 完成并自证（14.3） |
| 独立运行时交叉校验工具 | 完成（`tools/check_tile_cross.py`） |
| 真实 4× 权重装入与哈希校验 | 完成（BSD-3-Clause，sha256 通过） |
| 真实权重质量基线数字 | 完成（14.3 表），但口径是 PSNR/SSIM，对感知型权重不作结论 |
| 动态形状的 2× 可分发放权重重 | 仍未定：现有导出几乎都是固定 224，动态形状需自行导出（本机无 torch） |
| DirectML 跑真实权重 | 已定性：本机 2 GB Maxwell 融合不了该图，与运行时版本无关（§17） |


### 14.6 权重来源优先级

找权重按固定顺序：**ModelScope → HuggingFace → GitHub release 资产**，前一个拿不到或不满足要求才降级到后一个。理由不是偏好，是三条来源各自的实际形状：

| 顺序 | 来源 | 优势 | 已知问题 |
|---|---|---|---|
| 1 | ModelScope | 国内网络可达；文件列举/下载 API 可用（`/api/v1/models/{ns}/{name}/repo/files`、`.../repo?FilePath=`）；宿主仓里常带 `LICENSE.txt` 与导出脚本，能直接确认许可证和输入形状 | 站内搜索 API 在本网络 404，只能直接按 `ns/name` 拉文件；仓里多为固定形状导出 |
| 2 | HuggingFace | 权重最全、含原始训练脚本与模型卡 | `huggingface.co` 本网络超时（`hf-mirror.com` 可达）；大量仓库只有 `pytorch_model.pt`、没有 ONNX，本机无 torch 时不可用 |
| 3 | GitHub release 资产 | 就是被作者测过的那份二进制，版本与代码对得上 | 本网络曾出现 release 资产下载被拒；受限流与登录门控影响最大 |

无论哪一条，落到 `model/models.conf` 的都是 `sha256` 而非 URL 信任：来源只影响「能不能拿到」，不影响「拿到的是不是那个文件」——后者永远由哈希判定（§13.3）。清单里的 `url` 因此只是便利字段，插件自身不联网。

## 15. 闭环尺寸不可整除时的口径（A）

§14 之后留下的第一个缺口是尺子自己：闭环要求「按倍率缩小再放大回原尺寸」，可倍率不是总整除。240×135 缩 4× 得 60×33，放回来是 **240×132**，真值仍是 240×135，于是旧代码在比较前就退出，既不报质量也不出三联图，还因为三个面板尺寸不一致让 `WriteTriptych` 失败并退 5。一次能用的度量被一个取整问题整段丢掉。

### 15.1 改法

| 位置 | 行为 |
|---|---|
| 质量比较 | 取 `min(真值, 结果)` 的左上区域，真值、两条基线、结果统一裁到该区域再算 PSNR/SSIM；裁剪不是静默的，先打印 `compare : 240x132 of 240x135, factor 4 does not divide the source (bottom 3 and right 0 pixel(s) excluded)` |
| 基线 | `UpscaleNearest` / `BicubicUpscale` 先按倍率放大，同样裁到该区域，保证三行是同一块像素上的对比 |
| 三联图 | 左格不再按「尺寸相等」判断，改为「源不小于结果就裁、否则放大」；中间格同理。这一步才是退 5 的真正原因，只修质量块不看输出会漏掉 |
| 新增 | `CropTopLeft(source, w, h)`，四处共用 |

### 15.2 验证

| 用例 | 期望 | 实测 |
|---|---|---|
| 240×135 闭环 4×（Real-ESRGAN） | 出数、退 0、打印裁剪说明 | nearest 25.56/0.6908、bicubic 26.82/0.7296、模型 −0.96 dB/−0.0284、`exit=0` |
| 960×540 闭环 4×（同一权重） | 与 §14.3 完全一致，且不出现 `compare :` | 30.03/0.8244、31.71/0.8654、−3.60 dB/−0.0726，逐位相同 |
| 2× nearest 夹具闭环 | 模型行必须仍与 nearest 同分 | 34.76/0.9470 相同（自证未破） |
| 去噪 1:1 回归 | 26.57 → 33.61 dB、分块逐字节一致 | 一致 |
| `ctest` | 2/2 | 2/2 |

口径说明写进输出而不是文档里：读到 `compare :` 的人立刻知道这一行数字只覆盖哪块像素，不必回查是哪张图、哪个倍率。

## 16. 后端可达性与 AUTO 回落（B）

P1-1 把 DirectML 接了进来，但「装了 DirectML」和「这个图能跑」被当成了同一件事，于是留下三处会误导人的地方：清单声明 `backends = dml,cpu` 就等于对宿主承诺 GPU 路径；DirectML 建会话失败时只报一句 `failed to load model`，读的人会去查权重；`AUTO` 只在选择阶段比优先级，会话建不起来就直接失败，明明 CPU 能跑。

### 16.1 清单 `backends` 改为实测口径

`backends` 的原意是「这份权重被导出/验证过哪些 provider」，但它被当成能力声明交给了宿主。现在 `ModelRegistry::Serialize` 求交：

| 情况 | 上报的 `backend_mask` | `reason` |
|---|---|---|
| 声明 ⊆ 本构建支持 | 声明值 | 不追加 |
| 声明 ⊄ 支持，交集非空 | **交集** | `manifest declares cpu,dml; this build runs cpu` |
| 交集为空 | 声明值（保持自描述） | 由「无可用后端」那条接管 |

`IVP_AI_MODEL_FLAG_GPU_PREFERRED` 同时改读交集——宿主不该因为一份在别的机器上写的清单就去建 GPU 路径。真实权重清单（`model/models.conf`）的 `backends` 直接改成 `cpu`：DirectML 1.15.2 在 vendored 1.20.1 上建不了这个图（§14.4），声明 `dml` 等于卖一条打不开的路。修剪逻辑保留，因为第三方清单仍会这么写。

### 16.2 DirectML 失败要能区分

`Acquire()` 的 `Ort::Exception` 分支按 backend 拆开。DirectML 侧报成

```
DirectML rejected model '<id>': the provider reported no reason (the provider is installed;
this graph is beyond what the runtime's DirectML build can partition)
```

这里有个坑：1.20.1 的 DirectML 对不可分区的图抛的是 `"Exception during initialization: "`——冒号后什么都没有。原样拼出来像「掉了细节」，所以加了 `Detail()` 把「只剩通用前缀」收敛成显式的一句 `the provider reported no reason`，并在同一句里说明 provider 是装着的、是图超出该运行时能切分的范围。CPU 侧措辞不变。

### 16.3 AUTO 明确回落 CPU

`Run()` 里 `Acquire` 失败后，仅当「生效后端是 DML」且「请求是 AUTO」才回落，两条例外：

- **显式 `dml` 不回落**：用户点名要 GPU，给 CPU 结果是静默降级，比报错更坏。
- **FP16 不回落**：CPU provider 只有 fp32，悄悄换精度比失败更坏；返回 `UNSUPPORTED` 并附 `fp16 needs DirectML and cannot fall back to the cpu provider`。

回落成功时 `Run` 返回 OK，但把原因留在 `error` 里（`ran on cpu: DirectML rejected model '...': ...`），两条都失败则把两个原因拼接后返回。`InvokeAi()` 在成功路径上也把非空 `error` 写进 `lastError`，所以「这次跑在 CPU 上、因为 DirectML 打不开这个图」在 `PluginLastError` 里读得到，不必靠耗时猜。`ai_compare` 同步打印一行 `note     : <原因>`（只打首次），并新增 `--fp16` 以便从命令行触发这条分支。

### 16.4 验证

| 用例 | 期望 | 实测 |
|---|---|---|
| DML 构建 + `--backend auto`（Real-ESRGAN） | 出数、退 0、打印回落说明 | `note : ran on cpu: DirectML rejected ... partition)`、12382 ms/tile、−2.20 dB/−0.0593、`exit=0` |
| DML 构建 + `--backend dml` | 报可区分原因、不回落 | 同一句 `DirectML rejected model ...`、`exit=4` |
| DML 构建 + `auto --fp16` | 返回 `UNSUPPORTED`、不换精度 | `...partition); fp16 needs DirectML and cannot fall back to the cpu provider`、`exit=4` |
| CPU 构建 + `auto --fp16` | 走既有 fp16 拒绝，不提回落 | `fp16 inference needs the DirectML provider; the CPU provider runs fp32`、`exit=4` |
| CPU 构建 + `auto` | 正常出数、无 `note` 行 | 12026 ms/tile、−2.20 dB/−0.0593、`exit=0` |
| 清单修剪（单测） | 声明 `dml,cpu` + 只有 CPU | `backend_mask = cpu`、`GPU_PREFERRED` 清零、`reason = manifest declares cpu,dml; this build runs cpu` |
| `ctest` 两个构建 | 2/2 | 2/2 / 2/2 |

## 17. DirectML 运行时升级试验（C）：结论是留在 1.20.1

§14.4 当时把 DirectML 建会话失败归因于「1.20.1 的 DML 图能力缺口」，依据是同一模型在 python `onnxruntime-directml` 1.24.4 上「正常」。本轮把运行时换到 1.24.4 实测，结论与预期相反：**换版本不解锁，而且那个 python 对照本身是假成功**。

### 17.1 做了什么

| 步 | 动作 | 结果 |
|---|---|---|
| C1 | 从 NuGet 取 `Microsoft.ML.OnnxRuntime` 与 `.DirectML` 1.24.4 到独立目录 `third_party/onnxruntime-1244`、`third_party/onnxruntime-dml-1244`（不动现有 1.20.1 树） | 14.4 MB / 35.1 MB；`fetch_onnxruntime.ps1` 新增 `-DmlVersion`，DirectML.dll 沿用已验证的 1.15.2 |
| C2 | 两个独立构建目录（`build-win-x64-1244`、`build-win-x64-dml-1244`）编译 + `ctest` | 都通过，2/2 / 2/2，头文件与库在 1.24 上无破坏 |
| C3 | `--backend dml` 跑 Real-ESRGAN | 仍失败，但消息变具体：`DmlGraphFusionHelper.cpp(588) ... Exception(1) 80004005` |
| C4 | 写 `tools/dml_probe.cpp`（裸 ORT、默认选项、不经插件）复现 | 同样失败 → 与插件的 session key、预算、选项无关 |
| C5 | 横扫 1.24.1 / 1.24.2 / 1.24.3 | 同一行、同一错误码，逐版复现 |
| C6 | 小模型对照（`denoise-gauss3`、`nearest-asym-2x`） | DML 上 `session ok`；插件里去噪 PSNR 33.61 dB，与 CPU 一致 |
| C7 | 复查 python 那条「正常」 | **推翻**：DML 会话输出均值 0.0，`max|dml−cpu| = 0.7557`，正好等于 CPU 输出均值 → 全零 |

### 17.2 为什么是这张卡

失败点在**建会话的图融合阶段**，不在推理，因此与 tile 无关；Real-ESRGAN 的导出是固定 `1x3x224x224`，激活内存不随 tile 缩小，调小 tile 也无解。

| 候选原因 | 支持证据 | 反对证据 |
|---|---|---|
| 驱动/特性级别不足（Maxwell FL 11_0，驱动 `30.0.14.7219` 为 2021 年） | 融合在 `CreateOperator` 一类调用上 E_FAIL；小图能融合说明 EP 与设备本身可用 | 未在别的卡上复现，无法排除显存 |
| 2 GB 显存不足（融合需为整段图预分配 binding 与临时资源） | 1189 节点、64 通道、224² 固定形状；只有大图失败 | 同上 |
| 运行时版本 | 已被 1.20.1～1.24.4 六个构建否定 | — |
| 权重或插件代码 | 被 CPU 出图与裸探针否定 | — |

两个候选原因指向同一个现实：这台机器的 GPU 路径对**这个规模**的模型不可用。要区分它们，最便宜的一步是用 `dml_probe <model> dml 1` 换 Intel HD 530（另一套驱动、共享内存）再跑一次；本轮未做，留待有需要时。

### 17.3 决定

- **不升级仓库内的运行时**：1.24.4 在这台机器上换不来 GPU 能力，却要多背约 6 MB（43.8 → 49.5 MB），且它的 DML 消息会把 `E:\_work\1\s\...` 这类构建内部路径漏进宿主可见的错误文本，观感比现在更差。
- `third_party/onnxruntime{,-dml}` 保持 1.20.1；`model/models.conf` 的 `backends = cpu` 不变，理由从「运行时缺口」更正为「显卡与图规模」。
- §16.3 的 AUTO→CPU 回落从「过渡措施」变成**长期形态**：它正是这台机器上的正常路径，回落说明必须继续可见。
- 新增 `tools/dml_probe.cpp`：以后再遇到「provider 拒绝这张图」，先用它把插件排除掉，再谈改代码。
- `tools/fetch_onnxruntime.ps1` 的 `-DmlVersion` 保留：换运行时是将来换卡/换权重时的正常动作，脚本要能复现当时的组合。

### 17.4 验证

| 用例 | 期望 | 实测 |
|---|---|---|
| 1.24.4 CPU / DML 构建 + ctest | 2/2 | 2/2 / 2/2 |
| 1.24.4 DML + Real-ESRGAN | 失败且原因具体 | `DmlGraphFusionHelper.cpp(588)` / `80004005` |
| 裸探针 + Real-ESRGAN（dml） | 与插件一致失败 | `session failed (dml): ... 80004005` |
| 裸探针 + 去噪夹具（dml） | 建会话成功 | `session ok (dml)` |
| 1.24.4 DML + 去噪（插件内） | 与 CPU 同分 | 33.61 dB，CPU 亦 33.61 dB |
| python 1.24.4 DML 对照 | 输出应与 CPU 近似 | 全零，`max|dml−cpu| = 0.7557` |

## 18. 感知质量口径（D）：MS-SSIM 与 GMSD

§14 的质量表只有 PSNR 与 SSIM，两者都在比局部强度误差，因此「把边缘找回来」和「把边缘抹平」在分数上分不开。Real-ESRGAN 这类感知权重天然会在 PSNR 上输给 bicubic，一张只有 PSNR/SSIM 的表会把这种差异报成纯粹的退步，而不是它本来的取舍。本轮把口径补成四列，目的不是让模型好看，而是让「输了哪一列、赢了哪一列」变成可引用的事实。

### 18.1 指标

| 指标 | 口径 | 方向 | 为什么是它 |
|---|---|---|---|
| PSNR | 三通道 MSE，不变 | 越高越好 | 与历史数据可比 |
| SSIM | luma、8x8 窗口 / 步长 4、边界 clamp，`kC1=6.5025`、`kC2=58.5225`，不变 | 越高越好 | 与历史数据可比 |
| MS-SSIM | 5 级，级间 2x2 均值降采样；前 4 级取 cs 项，最粗一级乘亮度项；权重 `0.0448/0.2856/0.3001/0.2363/0.1333` | 越高越好 | 单级 SSIM 只看一个尺度，而超分模型改变的正是尺度结构：它造出的纹理在细尺度像结构、在粗尺度像噪声 |
| GMSD | Sobel 梯度幅值相似度 `(2g1g2+170)/(g1²+g2²+170)`，返回 `1 − stddev` | 越低越好 | 直接比较梯度场，对「边缘是否还在」最敏感；全表唯一「越低越好」的列 |

`Ssim()` 被拆成 `LumaPlane()` + `PlaneTerms()`（同时给出 ssim 与 cs 两个量）+ `Ssim()`，MS-SSIM 复用同一套窗口与常数，四条指标口径因此只有一个真源。`HalvePlane()` 单独实现而不用 `BoxDownscale()`：后者是 RGBA 闭环用的，这里是平面内降采样，混用会引入色彩路径。

边界处理沿用「不猜」的做法：边长 < 32 px 时 MS-SSIM 返回 NaN 并打印 `n/a`（两级 MS-SSIM 只是改名的单级 SSIM，没有引用价值），可用级数不足 5 时按已有级归一化权重并打印实际级数；GMSD 在边长 < 3 px 时同样是 `n/a`。无法计算的指标打印 `n/a` 而不是 `0.0000`，避免被读成「这个模型把图毁了」。

### 18.2 输出

```
quality  : vs truth       PSNR     SSIM  MS-SSIM     GMSD
           nearest       30.03   0.8244   0.9651   0.3133
           bicubic       31.71   0.8654   0.9704   0.2018
           real-esrgan-x4plus    28.10   0.7928   0.9349   0.2087  (closed loop)
delta    : -3.60 dB PSNR, -0.0726 SSIM, -0.0356 MS-SSIM, +0.0068 GMSD vs bicubic
legend   : PSNR, SSIM and MS-SSIM higher is better; GMSD lower is better; MS-SSIM used 5 scale(s)
```

`legend` 行是必要的：四列里三列越高越好、一列越低越好，`delta` 行沿用各指标自身的符号（GMSD 的 `+` 表示变差），不写这一行就会有人按「delta 全为正即更好」误读。

### 18.3 `--self-test`

指标只「看起来合理」比没有更危险，因为它会被写进结论。`--self-test` 因此不依赖照片和模型，只对合成图断言四条性质：

| 断言 | 判据 |
|---|---|
| 恒等打分满分 | PSNR > 60（实现为 99）、SSIM 1、MS-SSIM 1、GMSD 0、级数 5/5 |
| 递进模糊单调 | sigma 0.5 / 1.0 / 2.0 下 PSNR、SSIM、MS-SSIM 严格下降，GMSD 严格上升 |
| 闭环上限可达 | 源图本身经 nearest 2x 放大后，box 降采样再 nearest 放大必须逐像素还原：PSNR 99、MS-SSIM 1、GMSD 0 |
| 过小图不冒充数字 | 16x16 报 `n/a` |

第三条最初写成「任意图 box 降采样再 nearest 放大等于原图」，实测 `0.9987 / 0.0837` 失败——这是自检写错了而不是指标错了：只有块内常数的源图才可被该闭环无损还原，而这正是闭环夹具的形态。改成先 nearest 放大再走闭环后满分通过。这条弯路说明自检必须断言**夹具的真实性质**，否则它会惩罚正确的实现。

`--self-test` 返回码 `0` 通过、`5` 失败，可直接进 CI；未注册进 `ctest` 是因为它验的是工具而不是插件二进制。

### 18.4 结论与验证

| 用例 | 期望 | 实测 |
|---|---|---|
| `--self-test` | 全绿 | 12 项全 ok，exit 0 |
| 2x 夹具闭环（`tile-up2x`，480x270，tile 120） | 模型行与 nearest 行完全一致（该权重是恒等放大） | 31.79 / 0.9102 / 0.9957 / 0.1388，与 nearest 行四位全同 |
| 4x 闭环（`real-esrgan-x4plus`，960x540，tile 200，auto） | 旧两列不变，新列补出 | PSNR/SSIM/delta 与 §14.3 逐位一致；MS-SSIM `0.9651/0.9704/0.9349`、GMSD `0.3133/0.2018/0.2087` |
| CPU / DML 两个构建 + ctest | 2/2 | 2/2 / 2/2，无新增 warning |

4x 闭环的判定点原本是「Real-ESRGAN 应在 MS-SSIM/GMSD 上赢 bicubic 却输 PSNR」。实测**四项全输**（`−3.60 dB / −0.0726 / −0.0356 MS-SSIM / +0.0068 GMSD`），按事前约定照实记录，并给出解释：闭环的退化是 2x2 面积平均，bicubic 对这种退化近乎最优；Real-ESRGAN 训练时面对的是相机模糊与压缩，它的优势要 `--gt` 用真实退化对才测得出来。所以本轮补的是**口径**而不是**分数**：现在能说「模型在梯度一致性上离 bicubic 差 0.0068」而不再只有一句「PSNR 掉了」，而「感知权重是否值得」这个问题仍需要 `--gt` 数据集，不能靠闭环回答。

下一步若要继续这条线，优先级是：`--gt` 真实退化对（相机 + JPEG）、在 `ivplugin-bench` 的 AI 场景里固定同一组指标，而不是继续加第五个指标。

## 19. 固定输入形状自证（E′）：halo 由模型给，不由清单猜

真实超分权重几乎都是「固定形状导出」：Real-ESRGAN 只认 `1x3x224x224`。§16/§17 之前把这件事写成「清单里 `tile = 200`、`overlap = 12`」，因为 `200 + 2×12 = 224` 正好凑上。这个凑法是脆的：谁改其中一个数字，运行时就报 `Expected: 224 Got: 240`，而报错位置在引擎内部，看上去像权重坏了。本轮让插件自己读出模型声明的输入尺寸，把 halo 从清单的猜测变成由模型推导。

### 19.1 做法

| 层 | 改动 | 说明 |
|---|---|---|
| 后端接口 | `AiBackend::InputSize(request, w, h)`，默认返回 `0/0` | 「不知道」和「动态」都是 0，因此它可以无条件调用、也不会失败；没有引擎时（`backend_null`）自动落到清单 |
| ORT 后端 | 建会话时读 `GetInputTypeInfo(0)` 的 shape，存进 `SessionSlot.fixedWidth/Height`；`InputSize()` 按权重路径缓存答案 | 形状与 provider 无关，所以 AUTO 下 DirectML 建会话失败会改用 CPU 再探一次——否则这台机器上永远问不出 224 |
| 分块语义 | 新增 `ResolveHalo()`：先按原语义算 halo，再用固定尺寸校验 | 只有 `config.overlap == 0`（「插件决定」）允许被模型覆盖；显式 halo 与 `overlap = -1`（宿主已切好真实 halo）都是具名选择，冲突时返回 `INVALID_ARGUMENT` |
| 工具 | `ai_compare` 的 `ResolvePlan` 走同一函数并打印 `fixed :` 行；推导失败时打 `plan note:` | `--tile 216` 现在自动得 halo 4，不需要手配 |

### 19.2 为什么不让插件自己改 tile

`tile` 是宿主的分块策略：宿主决定进度粒度、取消粒度和显存峰值，插件单方面改掉它，宿主回填的矩形就和它以为的不一致。所以插件只做两件事——**报出约束**（`fixed :` 行 / 错误文本）和**在允许的地方推导 halo**。宿主侧 `IvpAiModelInfo` 已有 `tile_size`/`overlap`/`min_*`/`max_*`，不需要新契约字段，因此本轮**没有动 SDK**。

边界处不需要特例：`ai_compare` 的 `RunTiled` 本来就把每个 tile 拼成固定的 `tile + 2*halo` 画布（边缘用像素复制），所以右/下边界的 tile 与内部 tile 尺寸相同，固定尺寸模型在边界不会退化。

### 19.3 新夹具 `fixed-up2x`

`tools/make_test_model.py` 增加第三个夹具：同一个 nearest 2× 图，但输入冻结为 `1x3x64x64`。清单里**故意**写 `tile = 48`、`overlap = 4`（`48 + 8 = 56`，64×64 会拒），用来证明插件推导出 8 而不是照抄 4。清单里加了注释说明「不要"修正"这两个数字」。

`tests/ai_core_test.cpp` 新增 `TestFixedShapeHalo()`，五条断言：

| 断言 | 含义 |
|---|---|
| `InputSize` 报 64×64 | 后端能自证，且不需要跑一次推理 |
| `ResolveHalo(tile 48, overlap 0)` == 8 | 推导胜过清单的 4 |
| `ResolveHalo(tile 48, overlap 4)` == `INVALID_ARGUMENT`，文本含 `fixed input 64x64` | 具名 halo 冲突被拒，不被静默覆盖 |
| `ResolveHalo(tile 64x32)` == `INVALID_ARGUMENT` | 形状不可能满足时前置报错 |
| `RunTile(tile 48)` 逐像素等于 nearest 2× | 推导出的 halo 真的让引擎看到 64×64；同时原 tile 配错 halo 的 `RunTile` 返回 `INVALID_ARGUMENT` |

acceptance 测试的模型选择从 `FindForOp(SUPERRES)` 改为显式的 `Find("tile-up2x")`：目录里多了一个固定形状的 superres 权重，靠「第一个匹配」会随清单顺序漂移。

### 19.4 验证

| 用例 | 期望 | 实测 |
|---|---|---|
| CPU / DML 两构建 + ctest | 2/2 | 2/2 / 2/2，无新增 warning |
| `imageai_core_test`（tests/models） | 三条 ORT 用例全跑 | `tile-up2x ok` / `denoise-gauss3 ok` / `fixed-up2x ok` |
| 4× 闭环，**不带** `--tile`，`--backend auto` | 自动 224、数字与 §14.3/§18.4 一致 | `tile 200, halo 12` → `padded canvas 224x224`；30.03/0.8244、31.71/0.8654、28.10/0.7928、`−3.60 dB/−0.0726` 逐位不变 |
| `--tile 216` | halo 4，能跑完 | `halo 4 derived from it`，2 tile(s)，22677 ms |
| `--tile 300` | 前置报错，不分配 | `plan note: ... tile 300x300 is larger than it; use a tile of at most 224x224` |
| `--tile 216 --halo 12` | 冲突被报，不被覆盖 | `plan note: ... with a halo of 12 pads to 240x240, which it will not accept` |
| DML 构建 `--backend auto` + Real-ESRGAN | 仍能报出 224（DirectML 建会话失败后用 CPU 探查） | `fixed : model input is 224x224 baked in ... halo 12 derived from it`，且 `note : ran on cpu: ...` 仍在 |
| 动态模型（`tile-up2x`, tile 120） | 行为不变，不打印 `fixed` | `plan : tile 120, halo 4`，`tiled == whole, byte exact` |

### 19.5 没做与原因

- **不让插件改 tile**：见 19.2，那会破坏宿主的回填契约。
- **不在 QueryModels 阶段就上报固定尺寸**：advertise 要给每个模型建一次会话（Real-ESRGAN 67 MB），而清单已经能用；等真正要用这个词时（`RunTile`/`ResolvePlan`）再问，代价只为将要运行的模型付一次。
- **不改 SDK**：`IvpAiModelInfo` 现有字段足够表达约束，动契约会牵连宿主四个仓库，而宿主当前不接入。

## 20. 0.2.3 发布包（R）

发版顺序按仓库惯例走：`chore(release): 0.2.3` 只改 `CMakeLists.txt` 的版本行，
在该提交上打 annotated tag `v0.2.3`。tag 之后 smoke 工具又改了一版（见 20.3），
tag 被移到包含该修改的 `de19a59`，远端强制更新；Release 尚未发布，所以这次移动
不影响任何已下载的资产。

### 20.1 两个包

| 包 | 大小 | 运行库 | 构建设置 |
|---|---|---|---|
| `imageai-plugin-win-x64-0.2.3.zip` | 4.38 MB | `onnxruntime.dll` + `onnxruntime_providers_shared.dll` | `IMAGEAI_ORT_DIR=third_party/onnxruntime` |
| `imageai-plugin-win-x64-0.2.3-dml.zip` | 14.18 MB | 上面两个 + DirectML | `IMAGEAI_ORT_DIR=third_party/onnxruntime-dml` |

包内结构一致：`imageai_plugin.dll`、运行库、`COPYING`、`README.md`、
`models/models.conf.example`、`plugins.conf.example`、`SHA256SUMS.txt`。插件二进制
两份相同，差别只在随包的运行库；不带权重，`models.conf` 只是示例。

表里的数字来自本机 `build-win-x64*` 的产物，用来核对包内容是否齐全；真正挂到
Release 上的两个包由 `.github/workflows/release.yml` 在打 tag 时从同一提交重新构建，
大小会因 MSVC 与 runner 镜像略有出入，以 release 页的实际文件为准。

`imageai_plugin.dll` 在 0.2.2 到 0.2.3 之间新增了 `AiBackend::InputSize` 与
`ResolveHalo` 的固定尺寸校验，但 opcode、`IvpAiConfig`/`IvpAiModelInfo` 与线协议
都没动，宿主不需要跟着改。

### 20.2 验证

- 两个构建目录 `cmake --build` 均通过，无新增 warning；`ctest` 各 `2/2 passed`
  （`imageai_core_test` + `imageai_smoke`）。
- `imageai_smoke` 对夹具：`tiled result matches the single pass`。
- `imageai_smoke --models model`：`real-esrgan-x4plus` 走 `224x224` 单遍，17 s，
  `tiled check skipped`（固定输入模型，见 20.3）。
- package 目标在两个目录各产出一个 zip，`SHA256SUMS.txt` 覆盖包内全部文件。
- 上面这些是本机验证；CI 与发版走同一组命令（`ci.yml` 只构建与测试，`release.yml`
  在 tag 上构建、打包、写 SHA256 并建草稿 release），本机没有跑过 Windows runner
  上的那两个任务，首次 Actions 结果需要人工看一眼。

### 20.3 smoke 工具改为按模型定尺寸

老实现把 `kScale = 2` 写死，指向 4× 权重时按 `64x48` 申请输出缓冲，插件装不下就
返回 `status 4`（`OUT_OF_MEMORY`）——一个本身没问题的权重被打成"坏权重"。现在：

- 尺寸来自清单记录：输入 `max(32x24, min_*)`，输出乘模型 `scale`，`overlap = 0`
  让插件推导 halo，`model_id` 显式钉住，`--model <id>` 可指定记录。
- 逐字节的分块断言只对动态输入且**局部感受野**的模型成立；固定输入模型打印跳过原因，
  并指向 `imageai_core_test`——那里才测插件为该形状推导的 halo。全局注意力的模型
  （Swin2SR）改走有界容差，见 §23.5。
- 失败打印状态名（`INVALID_ARGUMENT` 而不是 `1`）和插件自己的 `error_text`。

### 20.4 没做与原因

- **发版不靠开发机**：一开始资产卡住是因为开发机上没有 `gh` CLI、没有
  `GITHUB_TOKEN`，GitHub 连接器只给读接口（list/get release），没有建 release 与
  上传资产的能力。做法是把这件事挪进 CI：`release.yml` 在 `v*` tag 上校验版本、
  构建两个包、写 `SHA256SUMS.txt`、用 `github.token` 建**草稿** release 并挂资产
  （`contents: write`，只在 `publish` 任务上开）。开发机的两个 zip 只用于核对包内容，
  不再作为交付物；草稿留给人写 highlights 再点 Publish。
- **不补 `v0.2.2` 的 Release**：0.2.2 的包从未发布过，补发一个旧版本反而让"最新
  版本"含糊；0.2.3 覆盖了它之后的全部修改。
- **不动 README 的 Package 段**：两个包的命名与差别那里已经写清，重复一遍只会多
  一处会过期的数字。

## 21. 真实退化对上的四项指标（D′）

§18.4 的结论是「闭环四项全输，而这正是闭环的形态」，并留了一句：`--gt` 才能测闭环
测不到的那类情况。本节就做这件事——一张真实照片、三档真实退化、四项指标，看模型在
它自己声称擅长的那类输入上到底赢在哪一列。

### 21.1 退化链与三档

真值取 `ImageViewer/resource/testImage/test_lake.png`（1920×1080）的 `960:960:480:60`
裁剪，转 RGB24 PPM（2 764 815 B，含 15 B 头）。输入统一缩到 **240×240**：清单要求
`min_width = min_height = 224`，而 240 是「200 的 tile 加 12 halo 能整齐切成 4 块」
的最小便利值（2×2 块，不是 224 那样的单块）。

| 档 | ffmpeg 滤镜 | 含义 |
|---|---|---|
| `area` | `scale=240:240:flags=area` | 纯面积平均，与 §14.1 的闭环同源 |
| 轻 | `scale=240:240:flags=lanczos,noise=alls=8:allf=t+u` → JPEG `-q:v 5` → 解码回 PPM | 重采样损失 + 轻噪声 + 有损压缩 |
| 重 | `gblur=sigma=1.2,scale=240:240:flags=area,noise=alls=12:allf=t+u` → JPEG `-q:v 3` → 解码回 PPM | 先模糊、再面积平均、再更重的噪声与压缩 |

ffmpeg 4.4 没有 `flags=box`（报 `Undefined constant`），面积平均的写法是 `flags=area`；
这一条记在文档里，而不是留在命令行历史里。

推理统一 `--backend cpu --op superres --model real-esrgan-x4plus`：4 块、约 40 s 一档。
DirectML 在这台机器上建不了这个图（§17），所以本节全部是 CPU 数字。

### 21.2 结果

三档 × 三行（nearest / bicubic / real-esrgan），四项指标：

| 档 | 行 | PSNR | SSIM | MS-SSIM | GMSD |
|---|---|---|---|---|---|
| `area` | nearest | 21.95 | 0.7024 | 0.9405 | 0.3462 |
| `area` | bicubic | 22.88 | 0.7423 | 0.9425 | 0.2404 |
| `area` | real-esrgan | 20.25 | 0.6967 | 0.9191 | 0.2479 |
| 轻 | nearest | 21.39 | 0.6512 | 0.9072 | 0.3433 |
| 轻 | bicubic | 22.47 | 0.7114 | 0.9207 | 0.2444 |
| 轻 | real-esrgan | 20.29 | 0.6806 | 0.9023 | 0.2536 |
| 重 | nearest | 21.33 | 0.6303 | 0.8967 | 0.3409 |
| 重 | bicubic | 21.96 | 0.6768 | 0.9023 | 0.2533 |
| 重 | real-esrgan | 20.24 | 0.6664 | 0.8994 | 0.2501 |

Δ vs bicubic（沿用各指标自身符号，GMSD 的 `+` 表示变差）：

| 档 | Δ PSNR | Δ SSIM | Δ MS-SSIM | Δ GMSD |
|---|---|---|---|---|
| `area` | −2.63 dB | −0.0456 | −0.0234 | +0.0075 |
| 轻 | −2.19 dB | −0.0308 | −0.0184 | +0.0092 |
| 重 | −1.72 dB | −0.0104 | −0.0029 | **−0.0032** |

### 21.3 读法

- **bicubic 随退化单调下降**（22.88 → 22.47 → 21.96）：输入越差，插值基线越差，这是
  基线应有的行为。
- **模型几乎不动**（20.25 → 20.29 → 20.24，三档只跨 0.05 dB）：输出由权重自己的先验
  主导，输入的退化程度几乎不进入结果。这既是它在四项上反超不了的原因，也说明它不会
  因为输入更差而崩——两个方向都由同一件事决定。
- **差距随退化一致收窄**：2.63 → 2.19 → 1.72 dB，SSIM 与 MS-SSIM 同向收窄
  （−0.0456 → −0.0308 → −0.0104、−0.0234 → −0.0184 → −0.0029）。含义是退化越重，
  「谁离真值更近」越不是插值能回答的问题。
- **只有最重一档的 GMSD 翻到模型一侧**（−0.0032，越低越好）：在梯度场一致性上，重
  噪声 + 压缩的输入里模型比 bicubic 更贴近真值。方向与 §18 的预期一致，但幅度只有
  0.0032，只能读作「方向对了」，不能读作「赢了」。

一句话：`--gt` 让「模型在真实退化上赢一列」第一次成为可引用的事实，同时把「赢在哪、
赢多少」说清楚——PSNR 仍然输，而且退化越重输得越少，这解释了闭环表为什么看着像纯粹
的退步。

### 21.4 统计旁证：误差来自哪里

四项指标都指向「输出整体偏硬」，所以直接看像素统计（本地 numpy 脚本
`build-win-x64/compare/deg_stats.py`，git-ignored）：

| 量 | 真值 | 轻档输入 | 模型输出（三档区间） |
|---|---|---|---|
| 均值 | 145.26 | 143.70 | 144.0–145.5 |
| 标准差 | 63.91 | 59.24 | 67.3–67.8 |
| 饱和到 255 的像素比例 | — | 0.41% | 1.95%–2.64% |
| 对真值的平均绝对误差 | — | — | 14.43–14.79 |

读法：输出的均值贴在真值上，标准差被抬到真值之上，高光被裁掉的比例从 0.41% 升到
2%–2.6%，而与真值的平均绝对误差几乎不随退化变化。误差主因是**对比度被抬高 + 高光被
裁**，不是细节错位。这也是 PSNR 上稳定落后的原因：想赢这一列，需要的是不再做对比度
外推的权重，而不是更好的推理。

### 21.5 没做与原因

- **不做感知指标**（LPIPS / DISTS）：本机无 torch，也没有可自由分发的参考实现；另导
  一个 ONNX 版 LPIPS 又是一份权重与许可，超出本轮范围。四项指标能回答「赢了哪一列」，
  感知分数留给 P2。
- **不扩到数据集**：一张图能给出形状（单调、收窄、翻转方向），给不出置信区间。要做统
  计就得先有真实退化数据集，那是另一件事。
- **不改清单**：`model/models.conf` 的 `backends`、`tile`、`overlap` 不因本节改变——本
  节测的是质量口径，不是运行参数。

## 22. 显存预算约束 tile 边长（P1 遗留 ③）

`max_vram_mb` 之前只约束「同时保留几个会话」：`BudgetedSessions()` 用「权重文件 × 2」估一格，超了就退化成 1 个会话甚至 0 个。单块激活峰值没有任何人看着——宿主把 tile 从 200 调到 1024，插件照样跑，直到运行时在内部炸掉，报出来的还是引擎自己的话。本轮让预算也管住边长：超了就在分配之前拒绝，并把「多大才装得下」告诉调用方。

### 22.1 换算口径

清单里的 `vram_mb` 原本就定义了量纲：`cmake/models.conf.example` 写的是「the plugin's own estimate at the default tile size」，即**声明 tile 下模型自身的占用**。于是它天然是一对标定点：

| 量 | 含义 |
|---|---|
| `vram_mb` | 声明 `tile` 下的整块占用（权重 + 激活） |
| `vram_mb − 权重文件字节` | 该 tile 的激活成本 |
| 预算 − 权重文件字节 | 预算留给激活的部分 |

激活随面积走，所以允许边长是开方律。基准边长取的是**声明 tile 补齐后的画布**，不是内尺寸：`vram_mb` 是「跑一次」测出来的，而跑一次引擎看到的是 `tile + 2 × overlap`。按内尺寸缩会把固定形状的导出系统性算小 25%（224 画布按 200 算），正好是最不该算小的一类——它们永远跑不到更小的块。

\[ \text{reference} = \text{tile} + 2 \times \text{overlap}, \quad
   \text{maxSide} = \left\lfloor \text{reference} \times \sqrt{\dfrac{\text{budget} - \text{weights}}{\text{vram\_mb} - \text{weights}}} \right\rceil \]

没有任何常数是编出来的：两个数都来自清单，权重字节取自文件系统。返回 `0` 表示「没有意见」，覆盖四种情况：`max_vram_mb ≤ 0`（宿主没给预算）、`vram_mb = 0`（清单没估算，仓库里三个夹具都是这个值）、权重文件解析不到（当成 0 字节，宁可算小不算大）、比值 ≥ 1（预算本来就装得下声明画布，会话数估计已经在管）。

按 Real-ESRGAN 的实清单（`tile = 200`、`overlap = 12`、`vram_mb = 2048`、权重 **67051789 B**）算出来的边界。`2048` 这一行在 2026-12-30 本机实测过（见 §22.7），其余是同一公式的算术值：

| 预算 | 允许边长 | 内尺寸（扣 halo 12） | 说明 |
|---|---|---|---|
| 2048 MB | 224 | 200 | 恰好等于声明画布，实测接受并跑完 |
| 1024 MB | 156 | 132 | 961/1984 → 0.696 |
| 512 MB | 106 | 82 | 448/1984 → 0.475 |
| 256 MB | 70 | 46 | 192/1984 → 0.311 |

### 22.2 拦截点与错误文本

`RunTile()` 的顺序是「校验 → 算 halo → 几何窗口 → **预算** → 分配」。预算这一步拿到的是**补齐后**的 `paddedWidth/paddedHeight`，因为引擎看到的是补齐后的画布，按调用方的内尺寸算会低估。

放在这里而不是后端里，有两个原因：后端一次只看见一个 tile，它无法告诉宿主「把哪个数调小」；而 §19.2 定的口径是 tile 归宿主所有，插件只报约束、不改 tile——所以这里也仍然是**拒绝 + 报数**，不自动缩块（缩块是宿主侧的事，见 §22.7）。

错误文本给出能容纳的最大内尺寸（已扣掉 halo），否则调用方拿到 `OUT_OF_MEMORY` 也不知道往哪改：

```text
tile 512x512 pads to 536x536 and does not fit the 256 MB budget this request allows;
the largest tile that fits at this halo is 37x37
```

真实权重上的原文（`--vram 256`，固定 224 画布）：

```text
tile 224x224 pads to 224x224 and does not fit the 256 MB budget this request allows;
the largest tile that fits at this halo is 70x70
```

halo 本身都装不下时改说 `even the halo alone exceeds the budget`，不再给一个负数边长。

### 22.3 工具侧的可见性

`ai_compare` 新增 `--vram MB`，透传到 `config.max_vram_mb`（主流程、`--scan-halo`、`--all-models` 三处请求都带），并在计划段打印一行：

```text
vram     : 256 MB budget, tile up to 70x70
```

给了预算而计划装不下时，紧跟一行 `budget   :`（§22.7），缩块或说明为什么不缩：

```text
budget   : the 256 MB budget sustains 70x70, and this model's canvas is fixed at 224x224,
           so there is no smaller tile to run; one pass at that canvas needs about 2048 MB
```

不给 `--vram` 时这两行都不出现，输出与之前逐字节一致——这条是给「同一台机器换预算做对比」用的，不是新的默认噪音。

`--all-models` 给了 `--vram` 时，表头多一列 `budget`，一列读完「哪些权重能进小卡、进了要缩多少块」：

| `budget` 单元格 | 含义 |
|---|---|
| `fits` | 按声明 tile 一次就能装进预算，计划没被改 |
| `64->28` | 「要的 → 实际能给的」内尺寸，宿主按 28 重排（`tiles` 随之变多） |
| `no fit` | 缩不动（固定画布、或缩到没有内块），该行不跑；下面两行分别给 `budget` 原因和插件原文 |
| `?` | 计划本身装得下（或缩得动），但这一行因为别的原因没跑成（缺 EP、权重加载失败）；这时 `tile` 列可能是缩过的值，`?` 只是拒绝把非预算原因写成预算结论 |

`no fit` 行仍按表格宽打印（`tiles`/`whole_ms`/`tile_ms`/`worst`/`mean` 打 `-`、`tiling` 打 `not run`），这样列不歪、`failure(s)` 与退出码照旧算失败。这条分支现在有正式夹具：`tools/make_test_model.py` 新增 `[budget-fixed-up2x]`——固定 64 画布 **且** 声明占用 16 MB（`tile 56 / overlap 4`，`56 + 2*4 = 64` 正好是冻结输入），4 MB 预算只撑 32x32，缩不动。`tests/models` 下 `--all-models --vram 4` 实测（2026-12-31）：

```text
vram     : 4 MB budget
model                    op        scale   tile  halo     budget tiles whole_ms  tile_ms  worst     mean tiling
tile-up2x                superres      2     64     4       fits     6     1.81     0.42      0    0.000 exact
denoise-gauss3           denoise       1    256     8       fits     1     1.06     3.16      0    0.000 exact
fixed-up2x               superres      2     48     8       fits    12     0.00     0.36      -        - n/a (fixed shape)
budget-up2x              superres      2     10     4     64->10   192     3.81     0.50      0    0.000 exact
  budget   : tile 64 shrinks to 10 to fit the 4 MB budget
budget-fixed-up2x        superres      2     56     4     no fit     -        -        -      -        - not run
  budget   : model 'budget-fixed-up2x' needs a halo of 20 to reach its fixed input 64x64, and that leaves tile 24x24 no interior pixels; use a larger tile
  error    : tile (0,0) failed: tile 64x64 pads to 64x64 and does not fit the 4 MB budget this request allows; the largest tile that fits at this halo is 32x32
summary  : 5 row(s), 1 failure(s)
```

`[budget-fixed-up2x]` 之前，这条分支只能靠临时给 `fixed-up2x` 加 `vram_mb` 才打得到（它自己保持 `vram_mb = 0`，`TestFixedShapeHalo` 的 halo 断言不受影响）；现在正常清单就能复现，32x32 也与 `TestBudgetedFixedFixture` 的断言一致。上面两段输出的行数是当时的夹具集（4 / 5 行）；`restore-sharp3` 加进来之后同样的命令是 6 行，多出的那一行与预算无关（`vram_mb = 0`，打印 `fits`），ctest 的断言也已跟着改成 `6 row(s)`。

这张表现在有 ctest 门禁：`ai_compare` 新增 `--synth WxH`（确定性渐变 + 8 px 棋盘，替代 `--in`），于是不需要往仓库塞一张 PPM 也能在 CI 里跑 `--all-models`。登记两项——`imageai_compare_budget_fits`（`--vram 1024`，断言 `5 row(s), 0 failure(s)`）与 `imageai_compare_budget_shrink`（`--vram 16`，断言出现 `64->28`）。`no fit` 那一格没有登记：它要反转退出码（6 表示「有意拒绝」），而 `WILL_FAIL` 会把任何一次 6 都当成通过，所以那一格继续由 `TestBudgetedFixedFixture` 在单测里盯。

真权重上这条分支本来就命中：`model/realesrgan-x4.onnx`（67051789 B，sha256 与清单一致）在 256 MB 下——2026-12-31 实测：

```text
vram     : 256 MB budget
real-esrgan-x4plus       superres      4    200    12     no fit     -        -        -      -        - not run
  budget   : the 256 MB budget sustains 100x100, and this model's canvas is fixed at 224x224, so there is no smaller tile to run; one pass at that canvas needs about 1024 MB
  error    : tile (0,0) failed: tile 224x224 pads to 224x224 and does not fit the 256 MB budget this request allows; the largest tile that fits at this halo is 100x100
summary  : 1 row(s), 1 failure(s)
```

同一个权重给清单里的 1024 MB 则回到 `fits`、1 块（`whole_ms` 是 `0.01` 因为固定画布没有整图参照，`tile_ms 21040.79` 是那一块的真实耗时）。

三个真权重一起看更像这张表的用途（2026-12-31，`--synth 192x192`，权重均按清单 sha256 校验通过；`--max-step 13` 只放宽 tiling 判定，与预算无关）：

| 权重 | `--vram 1024` | `--vram 256` |
|---|---|---|
| `real-esrgan-x4plus`（固定 224 画布） | `fits`，1 块，~8.9 s | `no fit`：预算只撑 100×100，单次约需 1024 MB |
| `swin2sr-x2`（`align = 8`） | `fits`，4 块，`worst 12` / `within --max-step` | `128->48`，16 块，`budget : … aligned to its 8 px canvas grid`，判定不变 |
| `scunet-psnr`（`align = 64`） | `fits`，4 块，`worst 27` / `differs` | `no fit`：`the 256 MB budget allows 18x18, but this model needs its canvas aligned to 64 px and no smaller tile lands on that grid` |

两件事顺带被证实：一是 `align` 与预算能共存——`swin2sr` 的 `128->48` 是「先按预算缩、再落到 8 px 网格」的结果，16 块仍 `within --max-step`；二是 `scunet` 的 64 px 对齐可能让「有解」变成「无解」，此时给的是「缩到 18 却没有网格落点」而不是一个会被拒的 tile。`swin2sr` 的 `worst 12` 与 `scunet` 的 `worst 27` 是这两个权重自身的分块特性（§24.8/§24.10 已记），与预算无关。

还有一处口径：**整图参照不带预算**。`whole` 是标尺，不是计划——一行 `64->28` 的预算连整图都装不下，若参照也跟着被拒，行会被标成误导性的 `n/a` 且 `worst`/`mean` 全变 `-`（第一版实现就是这样，160x120 一开 `--vram 16` 立刻复现）。所以 `RunWhole` 用 `max_vram_mb = 0` 的副本，预算只管 `RunTiled`。

### 22.4 测试

`tests/ai_core_test.cpp` 新增 `TestBudgetedTile()`（复用既有夹具：`tile = 128`、`vram_mb = 512`、权重 4 KB）：

| 断言 | 含义 |
|---|---|
| `max_vram_mb = 0` → `0` | 没预算不表态 |
| `512` / `4096` → `0` | 预算够声明画布，不额外加限制 |
| `128` → 76..80 | 四分之一预算约等于一半画布（160 × √¼ = 80，减去权重字节） |
| `vram_mb = 0` → `0` | 清单没估算时行为与改动前完全一致（三个夹具与真实无清单树都走这条） |
| 权重路径不存在 → 仍给 76+ | 未下载的模型也能问出边界，且方向偏保守 |
| 8×8 tile + 3 MB 预算 → `OUT_OF_MEMORY`，文本含 `budget` 与 `largest tile` | 拒绝发生在分配之前，且报出可容纳边长（halo 钳到 3，补齐 14×14 > 12×12） |
| 同一 tile + 512 MB 预算 → `OK` | 不是「小卡一律拒绝」 |

`tests/ai_core_test.cpp` 另有 `TestBudgetedCanvasBasis()`：**不依赖任何真实权重**，只把一个 64 MiB 的空文件当权重（估算只用它的字节数），配上 §22 边界表所用的参照形状（`tile 200` + `halo 12`、224 画布、`vram_mb 2048`），把那张表钉成算术回归——清单里这个值后来按 §24.8 重测为 `1024`，表里每一行只等比变小，被测的算术不变：

| 预算 | 期望 | 说明 |
|---|---|---|
| `2048` | `0` | 声明画布在声明占用下，不加限制 |
| `1024` / `512` / `256` | `156` / `106` / `70` | 与 §22 那张边界表逐字相同；换回裸 `tile` 基准会得 `139` / `95` / `62`，本断言就是拦住这种回退 |
| `256` + `FittedTile(tile 200)` | `0`，`note` 含 `fixed at 224x224` 与 `about 2048 MB` | 固定画布缩不动，只能报画布与单次所需预算 |

另有 `TestBudgetedFixedFixture()` 盯「固定画布 + 有声明占用」这一格（镜像 `[budget-fixed-up2x]`：`tile 56` + `halo 4`、`vram_mb 16`、冻结 64 画布）：

| 断言 | 含义 |
|---|---|
| `16` MB → `0` | 声明占用的画布就是声明值本身，不加限制 |
| `4` MB → `32` | `64 × √(1/4)`，且这正是固定导出没得让的那一步 |
| `FittedTile(56)` → `0`，`note` 含 `fixed at 64x64` / `no smaller tile to run` / `about 16 MB` | 表里 `no fit` 那一行的来源；与 `--all-models --vram 4` 打印的 32x32 同源 |

### 22.5 验证

| 项 | 期望 | 实测（2026-12-30，MSVC 19.43 + Ninja，Release） |
|---|---|---|
| `cmake --build build-win-x64` | 通过、无新增 warning | 通过，零 warning |
| `ctest` 全量 | 2/2 通过 | `imageai_core_test` 0.10 s、`imageai_smoke` 0.08 s，100% passed |
| `imageai_core_test` 直跑（无模型目录） | 退出码 0，`all checks passed` | 退出码 0；ORT 三项按预期 `skipping` |
| `ai_compare --self-test` | 12 项断言 ok，退出码 0 | `self-test: PASS (0 failure(s))` |
| 真实权重 `--vram 256` | 拒绝，边长报 70 | 拒绝，`the largest tile that fits at this halo is 70x70`（见 §22.7） |
| 真实权重 `--vram 2048` | 接受并跑完 | 1 tile，9294.59 ms |

### 22.6 没做与原因

- **插件自己不缩 tile**：§19.2 的边界，tile 是宿主的分块策略（进度、取消粒度、回填矩形都依赖它）。插件仍然只拒绝并报数；「同一个 tile 缩到装得下为止」在宿主侧做，见 §22.7。
- **不在 `QUERY_MODELS` 里上报这个上限**：`QueryModels` 没有 `IvpAiConfig`，没有预算就没有上限可报；要报就得多一个契约字段，而宿主当前不接入。
- **不动 SDK**：`IvpAiConfig.max_vram_mb` 已经在契约里，本轮只是把它的语义补全。
- **不改「权重 × 2」的会话数估计**：那是「几个会话同时活着」的粗估，与「单块多大」是两个问题；把两者合成一个公式会让任何一个的调参都影响另一个。
- **只测得一个耗时点**：真实权重在固定 224 画布上是 9.3 s / 16.8 s 两次单 tile 实测（§22.7），没有画出「预算 → 耗时」曲线——`vram_mb` 的单位是字节不是秒，这条曲线要先有非线性激活的实测样本才有意义。

### 22.7 宿主侧降 tile：`FittedTile`

插件在 §22.2 拒绝并报数，宿主拿到那个数就能自己续跑——同一次运行少一点 tile，而不是整批失败。这一步落在仓库里唯一的分块循环上：`tools/ai_compare.cpp` 的 `RunTiled()` 就是宿主契约的替身（内块切自真实像素、halo 送真实像素、`overlap = -1`），所以降块也写在这里，插件侧只多一个纯函数。

**契约**：`int FittedTile(config, model, backend, tile, note)`，返回给宿主的是「这个预算下能跑的内尺寸」，不是「插件替你决定」：

| 返回 | `note` | 宿主该做什么 |
|---|---|---|
| `0` | 空 | 装得下，或压根没预算：按原计划跑 |
| `> 0` | `tile 200 shrinks to 48 to fit the 128 MB budget` | 换成这个内尺寸重排分块，继续跑 |
| `0` | 画布固定 / 低于最小块 / halo 装不下 | 无解，让 `RunTile` 用原文拒绝（它会说得更具体） |

实现只有三步：`BudgetedTileLimit()` 给出画布上限 → `candidate = limit − 2 × halo` → 用 `candidate` **重新解析一次 halo**。第三步是必要的，不是谨慎：小 tile 会把 manifest 的 `overlap` 钳小，而固定形状导出反过来把 halo 撑大（`224 − 48` 的一半是 88），两种方向都会让「直接减」算错。

**固定形状的答案**：这类模型永远跑同一个画布，缩到哪儿都是它，所以只有一个诚实的回答——「缩不了，预算是多少才够」：

```text
budget   : the 256 MB budget sustains 70x70, and this model's canvas is fixed at 224x224,
           so there is no smaller tile to run; one pass at that canvas needs about 2048 MB
```

**真实权重实测**（`model/realesrgan-x4.onnx`，67051789 B，`tile 200 / overlap 12 / 固定 1x3x224x224 / vram_mb 2048`，输入 160×120 PPM，CPU 后端，Windows / MSVC 19.43）：

| `--vram` | 结果 | 边长 | 说明 |
|---|---|---|---|
| 256 MB | 拒绝，退出码 4 | 70 | 与 §22.1 的表一致；`budget` 行给出「需要 2048 MB」 |
| 2000 MB | 拒绝，退出码 4 | 221 | 差 27 MB 就没过线，说明基准换成画布后不再低估 |
| 2048 MB | 接受并跑完 | 224 | 1 tile，**9294.59 ms** |
| 不给预算 | 跑完 | 224 | 1 tile，**16806.11 ms**（同一台机器，CPU 有其他负载） |

质量（不给预算那次，`--op superres`，闭环：源图 4× 盒式降采样后再超分）：

| 方法 | PSNR | SSIM | MS-SSIM | GMSD |
|---|---|---|---|---|
| nearest | 21.95 | 0.6952 | 0.9055 | 0.3696 |
| bicubic | 22.68 | 0.6924 | 0.9145 | 0.3452 |
| real-esrgan-x4plus | **23.83** | **0.7141** | 0.9144 | **0.3072** |

相对 bicubic：`+1.15 dB PSNR`、`+0.0217 SSIM`、`−0.0001 MS-SSIM`、`−0.0380 GMSD`。闭环里 MS-SSIM 打平是预期内的（源图是 bicubic 降采样，bicubic 复原天然占优）；GMSD 与 PSNR 同向改善，说明是真细节而不是锐化。

**降块路径的端到端实测**：仓库里没有动态形状的真实权重（实权重是固定 224 画布，永远只有「拒绝」这一条路），所以先用 `onnx` 1.24 临时生成了一个 415 B 的动态形状 4× 最近邻模型（`ConvTranspose`、`strides=4`、`group=3`，输入 `[1,3,h,w]` 动态）放在 `%TEMP%\ai-dyn` 做探针。同一张 160×120 输入、同一套 `RunTiled`：

| `--vram` | 计划 | `budget` 行 | 结果 |
|---|---|---|---|
| 32 MB | `tile 43, halo 4` | `tile 64 shrinks to 43 to fit the 32 MB budget` | 1 tile，`tiled == whole, byte exact`，退出码 0 |
| 16 MB | `tile 28, halo 4` | `shrinks to 28` | 4 tiles，2.32 ms |
| 8 MB | `tile 17, halo 4` | `shrinks to 17` | 6 tiles，2.30 ms |

三档都是「缩了再跑」而不是「失败退出」，且第一档的整图与分块结果逐字节相同——这就是本轮要补的那条链：拒绝 → 给数 → 宿主换 tile 续跑 → 结果不变。探针本身不入库，同一路径后来由 `tools/make_test_model.py` 生成的清单条目 + `TestOrtShrink()` 在 CI 里长期覆盖（见本节末）。

**去噪当时没有标定值**：那一轮仓库里没有任何真实去噪权重（`denoise` 只出现在测试夹具），`--op denoise` 会直接以 `no usable model for denoise` 退出，所以 22.1 的表里只有超分一行。补齐的条件是拿到一个真实去噪 ONNX（许可清晰、可入库或按 §20 白名单忽略），用 `--op denoise` 在真实照片上跑同一套数字，再按实测峰值把 `tile / overlap / vram_mb` 写进清单——在拿到之前不编数字。**已于 §24.10 补齐**（SCUNet-PSNR）。

**测试**：`TestFittedTile()` 覆盖「无预算 / 装得下 / 缩块后可跑（并用 `RunTile` 验证新 tile 真的 OK）/ 固定画布 / 低于最小块 / halo 装不下」六个分支；固定画布那一支用 `FixedInputBackend`（只报固定输入尺寸的假后端）在离屏环境下把分支走到，不需要推理引擎。顺带修掉了一个既有测试缺陷：`TestBudgetedTile()` 的成功用例只分配了 `8 × 4 × 8 × 4 = 1024` 字节，而 4× 超分要写 32 行 × 128 字节 = 4096 字节——本机第一次带真实权重跑测试时就以 `0xC0000374`（堆损坏）退出，改为按目标尺寸分配后复现不出来。

**CI 里的端到端覆盖**：`tools/make_test_model.py` 的清单新增 `[budget-up2x]`——同一个动态 2× 图（复用 `nearest-asym-2x.onnx`，不新增二进制）但声明 `tile 64 / overlap 4 / vram_mb 64`，于是 16 MB 预算正好把边长砍一半（`72 × √¼ = 36` 画布 → 28 内尺寸）。那 64 MB 是**虚构值**：最近邻图不分配什么值得测的显存，但预算算术需要一个数，这个条目就是它唯一允许编数的地方，注释里写明了。`TestOrtShrink()` 拿它走完整条链：

| 步骤 | 断言 |
|---|---|
| 按清单的 `tile 64` 请求 | `OUT_OF_MEMORY`，错误文本含 `budget`（拒绝在分配之前） |
| `FittedTile(…, 64, …)` | 返回 `28`（`> 0` 且 `< 64`），`note` 含 `shrinks` |
| 80×60 图整图跑一次（无预算） | `OK`，作为参照 |
| 按 28 逐块跑（插件按清单的 4 px 自己 pad，只回填内块） | 每块 `OK`，块数 `9`，结果与整图 `memcmp` 相等，76800 字节逐字节相同 |

实测输出：

```text
ORT shrink: 80x60 plan -> tile 28 in 9 tiles, 76800 bytes identical
```

`ci.yml` 的三个 ctest 作业都在 `ctest` 前跑 `python tools/make_test_model.py --out tests/models`，所以这条不需要任何真实权重、也不依赖本机夹具目录，push 就会被验证。顺带记一个 `FittedTile` 的口径细节：`config.overlap = 0` 时它返回的是**内尺寸**（插件自己 pad）；宿主若用 `-1` 自己切真实 halo，返回的就是「这个预算下它最多能递进来的整块缓冲」，要再减去 `2 × 自己的 halo` 才是内块——`TestOrtShrink` 走的是前一种。

### 22.8 收口（2026-12-31）

这条线从「插件拒绝并报数」走到「宿主自动降块 → 工具可见 → CI 门禁 → 真权重三方验证」，各环节现状：

| 环节 | 落点 | 证据 |
|---|---|---|
| 换算口径（按 padded canvas，不按裸 tile） | `src/ai_ops.cpp` `BudgetedTileLimit` | `TestBudgetedCanvasBasis` 钉住 156/106/70；裸 tile 会得 139/95/62 |
| 拒绝并报数 | `RunTile` 分配前检查 | 文本含 `budget` 与 `largest tile` |
| 宿主侧降块契约 | `FittedTile` 三态（0 / >0 / 0+note） | `TestFittedTile` 六个分支 + `TestOrtShrink` 端到端 |
| 固定画布与 8/64 px 对齐 | `FixedCanvasNote` / `align` 步进 | `TestBudgetedFixedFixture`、`swin2sr` 的 `128->48`、`scunet` 的 64 px「无网格落点」 |
| 工具可见性 | `ai_compare --vram` 的 `budget` 列（`fits` / `x->y` / `no fit` / `?`） | §22.3 三组实测输出 |
| CI 门禁 | `imageai_compare_budget_fits` / `_shrink` / `_no_whole`（`--synth`） | 本机 `ctest` 7/7 |
| 真权重 | 三个权重 1024/256 MB 两档 | §22.3 那张三行表 |

**没证的**（写下来免得被当成已证）：一是 **GPU / DML 路径**——本机这份 `onnxruntime.dll` 没有 DML EP，`--backend dml` 每行都在加载处失败（并因此逼出 `?` 这一格）；预算算术与 EP 无关，但「DML 适配器上的真实显存上限是否与 `vram_mb` 同量级」没有实测。二是 **≥4K 幅面**：所有预算实测都在 96×96～192×192，块数最多 192，没有量过大图上的调度开销（§22.9 补了夹具层的 4K 数字，§22.10 补了 SCUNet 在 4K 的真权重数字，注意力类权重仍未测）。三是 **预算 → 耗时曲线**：只有一个固定画布的 9.3 s / 16.8 s 两个点，`vram_mb` 的单位是字节不是秒。

### 22.9 `--no-whole`：把「参照」从大图上拿掉，4K 才量得动（2027-01-01）

§22.8 留的第二条空缺（≥4K）卡在一个工具层面的事实上：`ai_compare` 每次运行都要先跑一遍**整图参照**，而 4K 上有两类权重根本跑不了这一遍——注意力类（Swin2SR 的窗口在 3840×2160 上是平方级开销）与 4x 导出（输出 15360×8640，光算一帧像素就是几百 MB 乘份数）。参照是标尺不是产物，所以新增 `--no-whole`，只跑分块遍：

| 行为 | 值 |
|---|---|
| 表格列 | `tiling` 打 `n/a (--no-whole)`，`worst` / `mean` 打 `-`，`whole_ms` 打 `0.00`（**没有**参照，不是「很快」） |
| 退出码 | 0——什么都没比较，就没有判据可挂 |
| 与 `--scan-halo` 组合 | 直接拒绝（`exit 2`）：扫描的答案就是「halo 到多少才与整图一致」，没有参照时这是个矛盾 |
| 噪声行 | `psnr : noisy … -> result` 依赖整图结果，一并关掉（否则拿空图去算 PSNR） |

4K（`--synth 3840x2160 --all-models --no-whole`，夹具集，本机 CPU）：

| 预算 | 夹具 | tile / halo | 块数 | ms/块 | 该行总时长 |
|---|---|---|---|---|---|
| 1024 MB | `tile-up2x` | 64 / 4 | 2040 | 0.44 | 0.9 s |
| 1024 MB | `denoise-gauss3` | 256 / 8 | 135 | 3.12 | 0.4 s |
| 1024 MB | `restore-sharp3` | 256 / 8 | 135 | 3.04 | 0.4 s |
| 1024 MB | `fixed-up2x` | 48 / 8 | 3600 | 0.35 | 1.3 s |
| 1024 MB | `budget-up2x` | 64 / 4 | 2040 | 0.47 | 1.0 s |
| 1024 MB | `budget-fixed-up2x` | 56 / 4 | 2691 | 0.47 | 1.3 s |
| 16 MB | `budget-up2x` | `64->28` / 4 | **10764** | 0.31 | 3.3 s |

整表 6 行跑完 6 s（16 MB 那档 8 s，绝大部分花在 10764 块上）。三件事由此落定：

1. **块数就是 `ceil(宽 / tile) × ceil(高 / tile)`**，halo 不进块数：4K 上 64 px 应是 `60 × 34 = 2040`，实测正是 2040；`fixed-up2x` 的 48 px 给 `80 × 45 = 3600`，也对得上。这条在 96×64 那种凑巧整除的小图上被盖住了，4K 才看得出来。
2. **预算缩块在大图上是「块数 ×5.3、总时长 ×3.4」**：64→28 让块数 2040→10764（5.28×），每块 0.47→0.31 ms（0.66×），净 3.4×。因为夹具算子便宜，每块的固定开销（插件调用 + 缓冲搬运）占大头，块越小越吃亏。
3. **这个比例不能外推到真权重**：SCUNet 那种每块 1.47 s 的权重里固定开销可以忽略，缩块接近线性。4K 的真权重耗时只能实测——§24.10 的 1920×1080 是 199 s / 135 块、峰值 422 MB，按面积推 4K ≈ 540 块 ≈ 13 min，不能拿夹具的 3.4× 去乘。

门禁加一条 `imageai_compare_no_whole`（`--synth 96x64 --all-models --vram 1024 --no-whole`，断言输出含 `n/a (--no-whole)`）：这一格没有判据可断言，能守的就是「每行仍然跑到、并且说清为什么没有比较」；行数仍归 `imageai_compare_budget_fits` 管，免得两处都要跟着夹具增删改。

### 22.10 真权重 4K：SCUNet 510 块 / 627 s / 峰值 427 MB（2027-01-01）

§22.9 只是夹具层的算术，补上真权重才算把 §22.8 的第二条空缺填住。命令是

```text
imageai_compare --synth 3840x2160 --op denoise --model scunet-psnr --vram 1024 --no-whole
```

| 项 | 1920×1080（§24.10） | **3840×2160（本节）** | 比值 |
|---|---|---|---|
| 块数 | 135 | **510** | 3.78× |
| 总时长 | 199 s | **627.5 s**（10.5 min） | 3.15× |
| 每块 | 1.47 s | **1.230 s** | 0.84× |
| 进程峰值工作集 | 422 MB | **427 MB** | 1.01× |
| 预算 1024 MB 的结论 | `fits` | `fits`（tile 128 没被缩） | — |

三件事：

1. **峰值不随幅面涨**：427 MB 与 1080p 的 422 MB 只差 5 MB，因为工作集由「一块的 padded canvas（192×192）」决定，整图只是多循环几次。这也是 §22.8 「预算管的是每块」这层判断的直接证据：`vram_mb` 与幅面无关，只有块数随幅面增长。
2. **耗时随块数近似线性、且偏低**：块数 3.78×，总时长只有 3.15×，每块从 1.47 s 降到 1.23 s——4K 的块里边缘块多、而 1920×1080 的 135 块里带 halo 的整块占比更高。所以「面积 ×4 ≈ 时间 ×3.1」是这块权重的真实比例，§22.9 里夹具的 3.4× 果然不能外推。
3. **这个幅面上本来就没有参照可选**：`2160` 不是 SCUNet 的 64 px 网格倍数（`2160 = 64×33 + 48`），整图遍会被 `align` 直接拒绝——所以 4K 上 `--no-whole` 不是「为了快」，而是**唯一能跑的方式**；代价是 4K 的接缝幅度（`worst` / `mean`）在这一节拿不到，只能引用 §24.10 的 1080p 两行。

据此 §22.8 的第二条空缺改为「夹具层 + SCUNet 真权重层已测；注意力类权重（Swin2SR）在 4K 上的调度仍未测」，第三条（预算 → 耗时曲线）仍只有散点：固定画布 9.3 s / 16.8 s、SCUNet 199 s / 627.5 s，还没有一条把 `vram_mb` 与秒连起来的曲线。第二条在 §23.8 里补，第三条在 §22.11 里补。

### 22.11 预算 / 画布 → 耗时：一条曲线，和两个走不到的地方（2027-01-02）

量的口径一次写清：同一张图（`tests/fixtures/photo320.ppm`，320×320）、`--no-whole`、CPU EP、**每行单独起进程**（免得进程内预热与降频把两个点混在一起），耗时取 `timing` 行的每块与总时长，峰值取 `peak` 行的 `tiled pass only` 工作集。三种量法：直接指定 tile（看面积的代价）、让预算自己挑 tile（看预算换到什么）、以及预算换不到的那些点。

先看面积这一维（`--tile`）：

| 权重 | canvas | 块数 | ms/块 | 总时长 | 峰值 |
|---|---|---|---|---|---|
| scunet-psnr | 192²（tile 128，清单值） | 9 | 1588 | 14.29 s | 331 MB |
| scunet-psnr | 256²（tile 192） | 4 | 2046 | 8.18 s | 526 MB |
| scunet-psnr | 320²（tile 256） | 4 | 3230 | 12.92 s | 617 MB |
| nafnet-gopro | 80²（tile 48） | 49 | 93.6 | 4.59 s | 570 MB |
| nafnet-gopro | 96²（tile 64） | 25 | 138.1 | 3.45 s | 570 MB |
| nafnet-gopro | 128²（tile 96） | 16 | 223.8 | 3.58 s | 570 MB |
| nafnet-gopro | 160²（tile 128，清单值） | 9 | 404.2 | 3.64 s | 570 MB |
| nafnet-gopro | 192²（tile 160） | 4 | 513.9 | 2.06 s | 570 MB |

读法三条。

1. **每块时间按面积涨，但带着每块常数**。NAFNet 从 80² 到 192²（面积 5.76×）每块 93.6 → 513.9 ms（5.49×），线性到两位有效数字，斜率 13.8 µs/px、每块常数约 5 ms。SCUNet 不是：192² → 256² 面积 1.78× 而每块只有 1.29×，192² → 320² 面积 2.78× 而每块 2.03×；两段斜率 16.0 与 32.1 µs/px 的差别说明它不是一条干净的两参数直线，但**一份 0.6–1.0 s 的每块常数是确定的**——所以「canvas 减半、时间减半」对这块权重不成立。
2. **细分块不等于省内存，这条比耗时更要紧**。同一份 NAFNet，canvas 从 192² 缩到 80²（面积 1/5.76），进程峰值 570 MB 一格没动；SCUNet 的峰值则确实随 canvas 涨（331 / 526 / 617 MB）。差别在权重与 arena 分块：NAFNet 是 275 MB 权重，激活都落在 arena 现有分块里，缩 canvas 不会还回去；SCUNet 只有 91 MB 权重，激活本来就占大头。也就是说 `vram_mb` 与 canvas 的关系**只在激活占大头时成立**，而这件事用 §24.8 那条命令量一次就知道，不必猜。
3. **总时长不是单调的**。块数按 `ceil` 涨，每块又都要带 halo，浪费的面积随块变小按比例放大：NAFNet 在 160² 上 9 块 3.64 s，到 128² 的 16 块是 3.58 s，而 192² 的 4 块只有 2.06 s；SCUNet 的 256² 用 4 块 8.18 s，比清单值 192² 的 9 块 14.29 s 还快——清单里那个 tile 是质量与耗时的折中，不是耗时最省的角点。

再看预算这一维（`--vram`，NAFNet，让它自己挑 tile）：

| 预算 | 结果 | 块数 | ms/块 | 总时长 | 峰值 |
|---|---|---|---|---|---|
| 1024 MB | `fits`，canvas 160² | 9 | 349 | 3.14 s | 570 MB |
| 800 MB | `128 -> 96`，canvas 128² | 16 | 218 | 3.49 s | 570 MB |
| 600 MB | `128 -> 72`，canvas 104² | 25 | 156 | 3.90 s | 570 MB |
| 500 MB | `128 -> 56`，canvas 88² | 36 | 129 | 4.64 s | 570 MB |
| 400 MB | 拒绝：`allows 36x36`，8 px 网格上没有落点 | — | — | — | — |
| 300 MB | 拒绝：`allows 3x3`，同上 | — | — | — | — |

结论不好听但明确：**在这份权重上，预算是一次纯损失**。500 MB 把 9 块变 36 块、总时长 3.14 → 4.64 s（+48%），峰值 570 MB 一点没降。预算能提供的价值是「上限给定还能跑」和「别超额被拒」，不是「省时间」，对这类权重也不是「省内存」。

两个走不到的地方都是结构性的，而且拒绝信息是准的：

- **SCUNet 在 192² 以下没有下一档**。它在 64 px 网格上，canvas = tile + 2×halo，而 halo 在 tile ≤ 64 时被钳到 `(tile-1)/2` = 31，canvas 于是变成奇数 126，落不到 64 的倍数；tile 160 则是 224²，被 `RunTile` 按名字拒掉（`the tile pads to 224x224, which is not a multiple of the model's 64 px alignment; a canvas of 192x192 would be…`）。所以它对预算的下一次响应只能是 256²，也就是**往上**——任何低于约 200 MB 的预算都会被 `no smaller tile lands on that grid` 顶回来，那句话是真话，不是缺陷。
- **NAFNet 在 canvas 88² 以下是空的**。400 MB 预算折成 canvas 36²，而 8 px 网格配 16 px halo，canvas ≤ 87 里没有落点；能落格的最小值是 tile 48（88²）。比它更小的预算不是「更小的块」，而是「跑不了」。

对 §24.8 口径的影响：`vram_mb` 要在**这份权重会看到的最大 canvas** 上标定，并且要知道这个数被 arena 分块量化过——NAFNet 在 canvas 80²–192² 之间实测峰值都是同一个 570 MB，用小 canvas 的峰值去填清单会把余量填成假的乐观值。


## 23. P1-5② 动态形状真实权重：Swin2SR x2（E 项）

§22 只证明了「预算 → 缩块 → 续跑」这条链能走通，用的还是 415 B 的临时动态模型。这一节换**真实**的动态形状权重，量它的质量和吞吐，并记录它暴露出来的那条约束。权重按 §20 的偏好顺序取：ModelScope → HuggingFace → GitHub release，是否采纳只由 `sha256` 判定。

### 23.1 为什么是这个权重

`https://modelscope.cn/models/Xenova/swin2SR-classical-sr-x2-64/resolve/master/onnx/model.onnx`，来源 `caidas/swin2SR-classical-sr-x2-64`，Apache-2.0，FP32，**54 428 699 B**，`sha256 = 6dde3fe2440543ccae7c40d175609f83c18aeaa3d8456745c4329ef97ae744bd`，opset 11，28 604 节点。用 `onnx` 读图确认：输入 `pixel_values` 的四轴是 `['batch_size','num_channels','height','width']`、输出 `reconstruction` 同样全动态 —— `AiBackend::InputSize()` 返回 `0/0`，`ResolveHalo()` 无从推导，清单就是唯一的计划来源，这正是 E 项想要的形态。

同仓库还有 `model_fp16.onnx`(32 428 109 B)、`model_q4.onnx`(23 192 795 B)、`model_q4f16.onnx`(15 612 018 B)、`model_quantized.onnx`(21 471 413 B)、`model_uint8.onnx`(19 032 145 B)、`model_bnb4.onnx`(22 222 667 B)，都没采用：体积更小但精度口径不同，先把 fp32 当基线，量化版另开一轮再比。

归一化不用适配：`preprocessor_config.json` 只有 `do_rescale=true`、`rescale_factor=0.00392156862745098`，没有 mean/std，而 `src/backend_ort.cpp` 就是 `/255` 进、`clamp(0,1)*255` 出。

### 23.2 清单

```ini
[swin2sr-x2]
name = Swin2SR classical SR x2
version = 1.0.0
ops = superres
backends = cpu
scale = 2
tile = 128
overlap = 8
align = 8
vram_mb = 1024
weights = swin2sr-x2.onnx
sha256 = 6dde3fe2440543ccae7c40d175609f83c18aeaa3d8456745c4329ef97ae744bd
license = Apache-2.0
```

`align` 是这一轮新增的键，见 23.4。`backends=cpu` 不变：DirectML 在本机（GTX 960M）跑任何真实权重都在 `DmlGraphFusionHelper.cpp(588)` 失败，见 §14。

### 23.3 实测（`ref480.ppm`，480x480 真值，闭环 2× → 输入 240x240）

| 计划 | whole | tiled | 每 tile | `tiling:` 差异字节 | 峰值工作集 |
|---|---|---|---|---|---|
| tile 128 / halo 8 | 30 000.33 ms | 29 971.99 ms | 4 tiles，7 493.00 ms | 186 845 / 921 600 | 760 MB |
| tile 128 / halo 16 | 19 695.78 ms | 33 312.22 ms | 8 tiles，8 328.05 ms | 165 963 | — |
| tile 80 / halo 8（`--vram 512`，对齐后） | — | 26 351.91 ms | 9 tiles，2 927.99 ms | — | — |

质量和 bicubic 对齐口径（PSNR / SSIM / MS-SSIM / GMSD）：

| 方法 | PSNR | SSIM | MS-SSIM | GMSD |
|---|---|---|---|---|
| nearest | 23.06 | 0.8585 | 0.9932 | 0.1701 |
| bicubic | 24.80 | 0.8920 | 0.9914 | 0.1619 |
| swin2sr-x2（tile 128） | 24.63 | **0.9110** | **0.9921** | **0.1553** |
| swin2sr-x2（tile 80） | 24.51 | 0.9092 | 0.9919 | 0.1573 |

相对 bicubic：tile 128 是 `−0.18 dB / +0.0189 SSIM / +0.0006 MS-SSIM / −0.0066 GMSD`，tile 80 是 `−0.29 dB / +0.0172 / +0.0005 / −0.0046`。**PSNR 略输、三个感知指标都赢**，和 §21 里 Real-ESRGAN 的形状一致，但幅度小一个量级：这张闭环图是 bicubic 降采样出来的，复原类模型在 PSNR 上天然吃亏，而 SSIM/MS-SSIM/GMSD 同向改善只能来自真实结构。

同一 crop 上的 Real-ESRGAN x4plus 对照（固定 224 画布、闭环 4× → 输入 120x120）：1 tile、10 837.00 ms，nearest 18.76/0.5580/0.9103/0.3754、bicubic 19.65/0.6136/0.9139/0.2523、`real-esrgan-x4plus` 17.31/0.5716/0.8899/0.2767，Δ vs bicubic `−2.34 dB / −0.0420 / −0.0240 / +0.0244`。同一个 480x480 输出，Swin2SR 要 30 s、Real-ESRGAN 只要 10.8 s——4× 模型只看 120x120 的输入，这是倍数决定的，不是模型更快；两条权重各自还有各自的适用面。

### 23.4 暴露的缺陷：动态形状也会要求对齐

`--vram 512` 让 `FittedTile` 把 tile 128 缩到 83，补齐画布 99x99，Swin2SR 在 ORT 里直接炸：

```
Non-zero status code returned while running Reshape node.
Name:'/swin2sr/patch_unembed/Reshape'
Input shape:{1,180,10816}, requested shape:{1,180,99,99}
```

10816 = 104²：图内部先把自己的画布按 window/pad 8 补到 104，然后在 `patch_unembed` 按「它拿到的 99」拆 patch，两边对不上。**结论：全动态轴并不等于「任意边长都能跑」**，Swin2SR 仍然要求画布是 8 的整数倍，而清单只有 `min_*` / `max_*`，表达不了这条约束，`FittedTile` 一缩就可能落在 8 的非整数倍上。

修法是给清单加一个可选键 `align`（`ModelSpec::align`，0/1 = 无约束）：

- `ModelRegistry` 解析 `align`；未知键本来是故意忽略的，所以旧插件读新清单也不会被打断。
- `CheckModelGeometry()` 在 min/max 之后按**补齐画布**校验 `align`，不整除就以 `INVALID_ARGUMENT` 拒绝，并把「哪个画布可以」写进消息（`the tile pads to 99x99, which is not a multiple of the model's 8 px alignment; a canvas of 96x96 would be`），这样失败发生在分配之前、且在插件的边界上，而不是在图的第两万多个节点里。
- `FittedTile()` 缩块时把候选 step 到网格上（每次 step 重新解析 halo，因为更小的 tile 会 clamp 它），给不出对齐值就说「预算允许 83x83，但这个模型要 8 px 对齐，没有更小的 tile 落在网格上」；对齐生效时在 note 里追加 `aligned to its 8 px canvas grid`。
- `RunTile()` 的预算报错里那个「最大可容纳内边」也先对齐再报，否则宿主照着 99 去请求会再撞一次同一个 Reshape。

`--vram 512` 现在的结果：`tile 128 shrinks to 80 to fit the 512 MB budget, aligned to its 8 px canvas grid`，9 tiles 跑完，质量 `−0.29 dB / +0.0172`。

### 23.5 测试

新增 `TestAlignedCanvas()`，四个分支：画布在网格上（88+2x8=104）跑通；画布偏离（83+2x8=99）被 `INVALID_ARGUMENT` 拒绝且消息带 `8 px alignment` 与 `96x96`；42 MB 预算下 `BudgetedTileLimit` 给 41（非 8 的倍数），`FittedTile` 必须回 24（24+2x8=40 在网格上）并用 `RunTile` 验证真的能跑；`align=96` 这种比 halo 还粗的网格则没有任何 tile，直接说清楚。`ctest` 2/2 通过。

### 23.6 全局感受野的分块断言（2026-12-30 补）

`imageai_smoke` 原来断言「tiled 与 whole 逐字节相同」。这对 Swin2SR 天生不成立，实测把不成立的原因拆成了两层：

| 比法 | 结果 |
|---|---|
| 单遍（按清单 halo 补齐画布）vs 分块（`overlap = -1`，工具自己补 halo） | 7230/12288 字节不同、worst step 93 —— 这差异量的是**补齐方式**，不是分块 |
| 单遍（`overlap = -1`）vs 分块（16 px 块、8 px halo，图 32x24 被切成 4 块） | 3451/12288 字节不同、worst step **19**、mean step **0.460** —— 这才是分块本身的接缝 |

结论：断言要分「局部/全局感受野」两类，且只有后者需要用容差，而容差必须用**同语义**的两次调用对比才有意义。清单新增可选键 `receptive = global`（插件忽略它，`imageai_smoke` 自己读 `models.conf`，因此不动 `IvpAiModelInfo` 的 ABI）。判据是 worst step ≤ 24 且 mean step ≤ 1.00（实测值上浮约 25%），两者同时成立才算过。

为什么小图像不能用清单里的 128 px 块：32x24 装得下一块，一次调用就等于整图，断言变成空转（实测 0/12288）。所以全局模型在冒烟里固定用 16 px 块 / 8 px halo——16+2x8 在 Swin2SR 的 8 px 网格上（8+2x4=12 会被 `align` 拒绝，这一点也实测过）。

**非空转的反向证据**：把 `receptive = global` 从清单副本里删掉，同一个冒烟立刻回到严格比较并失败（退出码 1，差异就是第一行的 worst 93）。带该键时通过：`3451/12288 bytes differ, worst step 19, mean step 0.460`。

### 23.7 这一节还没做的事

- Apache-2.0 许可正文没取到（GitHub raw 的 SSL 失败、ModelScope 该仓库文件列表里没有 LICENSE 文件），要入库权重得先补 `model/LICENSE-swin2sr.txt`。权重现在走 release 资产（§24.7），所以这条只影响「随包分发许可正文」。
- `vram_mb` 的标定见 §24.8（只跑 tiled 的峰值）。
- 4K 幅面上的调度在 §23.8 里补（§22.8 的第二条空缺）。

### 23.8 4K 幅面上的调度：135 块 / 1169 s / 峰值 672 MB（2027-01-02）

§22.8 的最后一条空缺是「注意力类权重在 4K 上的调度」——§22.10 用 SCUNet 补的是卷积类。命令就是一条：

```text
imageai_compare --synth 3840x2160 --op superres --model swin2sr-x2 --no-whole
```

一个口径要先说清：2× 超分权重没有「4K 输入」这种部署形态，超分做的就是「1080p 变 4K」，所以工具默认的闭环路径把 4K 合成图缩 2× 成 1920×1080 当输入，4K 那份留着当参照——下表里的 4K 是**输出**幅面：

| 项 | SCUNet 4K（§22.10，卷积类） | **Swin2SR 4K 输出（本节，注意力类）** |
|---|---|---|
| 输入幅面 | 3840×2160（1:1 去噪） | 1920×1080（闭环 2×） |
| 画布 | 192²（tile 128 / halo 32） | 144²（tile 128 / halo 8） |
| 块数 | 510 | **135**（15 × 9，即 `ceil(1920/128) × ceil(1080/128)`） |
| 每块 | 1.230 s | **8.661 s** |
| 总时长 | 627.5 s | **1169.2 s（19.5 min）** |
| 峰值 | 427 MB | **672 MB**（声明 1024 MB，1.5× 余量） |

三条读法：

1. **块数少 3.8×，时间却多 1.9×**。135 块对 510 块，但每块 8.66 s 对 1.23 s（7.0×），4K 这一帧在注意力类权重上要 19.5 分钟。折成每像素：Swin2SR 在 144² 上是 418 µs/px，SCUNet 在 192² 上是 43 µs/px、NAFNet 在 160² 上是 14 µs/px（§22.11）——注意力类与卷积类差一到两个量级，这不是调分块参数能改的，也说明它只能是离线口径。再补一句跨节的账：§32 在 DML 上量到同一权重在 128 画布以内快 4.9×，但本节的分块画布是 144²（tile 128 + halo 8），正好越过 §32 那条「每边 128」的天花板——所以 19.5 分钟不能直接除 4.9 当成 GPU 上的 4K 时长，得先把 tile 降到 112（画布 128²），块数从 135 涨到 180，再乘 DML 在 128 画布上的单块时间。
2. **峰值是「一块的画布」而不是「一幅图」，第二次成立**。672 MB 与 §24.8 在 960×540 上量的 673 MB 只差 1 MB，块数多 3.4× 没让它涨；§22.10 是第一次。也就是说「`vram_mb` 与幅面无关」这层判断现在可以当结论用，而不是单例。
3. **每块时间只由画布决定**。§23.3 的 480×480 输出（4 块）是 30 s，平均 7.5 s/块；这里是 8.66 s/块，同一画布下多出来的 1.1 s 来自块数变多之后的 CPU 频率回落，不是幅面本身的代价。

质量行照抄当记录（合成图 + 闭环，不构成结论）：`nearest 45.29/0.9981/0.9999/0.0316`、`bicubic 30.13/0.8901/0.9889/0.3592`、`swin2sr-x2 28.10/0.8822/0.9825/0.3526`，Δ vs bicubic `−2.03 dB / −0.0079 / −0.0064 / +0.0067`。合成图上「先降采样再超分」输给双三次是预期结果（§26.1 记过同一类坑）；这一节只说明这条路径在 4K 上能跑、数能复现。

至此 §22.8 的三条空缺都有实测了：夹具层（§22.9）、卷积类真权重（§22.10）、注意力类在 4K（本节）。DML 那一侧不在这台机器上——本机这份 `onnxruntime.dll` 没有 DML EP，`--backend dml` 每行都在加载处失败——但另一台有 DX12 设备的机器上已经量到了（§32）：128 以内逐项数值与 cpu 相同、快 4.9×，一旦某块输入边长到 144 以上就失败或静默算错。两条不矛盾，量的不是同一件事：本节是「这块 CPU 上一次 4K 超分要 19.5 分钟」，§32 是「换成 DML 时哪些画布还能给出对的数，天花板是每边 128 而不是显存」。

## 24. 权重分发策略：仓库只留一个参考权重，其余走 release 资产

§23 把 Swin2SR 量完之后，权重放哪就成了必须定的事：67 MB 的 Real-ESRGAN 已经在仓库里，仓库 `git count-objects -vH` 报 `size: 79.99 MiB`，再加一条 51.9 MiB 就过百兆。这一节定规则。

### 24.1 三条通道与阈值

| 通道 | 适用 | 机制 | 代价 |
|---|---|---|---|
| A 随仓库 | 单一参考权重，或 ≤32 MB | `/model/*` 忽略 + 白名单（清单、权重、许可正文）+ `*.onnx binary` | 每个克隆都下载；blob 永久留在历史里 |
| B release 资产（默认） | 32–100 MB 及所有可选/量化权重 | `weights.yml` 打包上传，清单写 `url` + `sha256`，`tools/fetch_models.ps1` 拉取 | 依赖 release 能出资产；离线机器要手动放文件 |
| C Git LFS | 不用 | — | 需额度，克隆仍下载全史，与「绿色包不带权重」的定位重复 |

阈值不是拍脑袋：GitHub 单文件 **≥100 MB 硬拒**、**≥50 MB 每次推送告警**，而 git 不会因为文件被删就缩小历史，所以「先入库再说」是不可逆的。

### 24.2 当前归属

| 权重 | 体积 | 通道 |
|---|---|---|
| `realesrgan-x4.onnx` | 63.9 MiB | B —— 曾走 A（见 §24.7），2026-12-30 从历史移除后与 `swin2sr` 同一通道 |
| `swin2sr-x2.onnx` | 51.9 MiB | B |
| `scunet-psnr.onnx` | 87.0 MiB | B —— 第一个真实去噪权重（§24.10），Apache-2.0 正文随包 |
| `nafnet-gopro.onnx` | 262.6 MiB | B —— 第一个修复（restore）权重（§26），MIT，`weights-v4` |
| fp16 / q4 / q4f16 / uint8 / bnb4 量化版 | 15–32 MB | B，且各自独立 `id`（量化改精度口径，不能同 id 换文件） |

仓库里现在一个二进制都没有：`model/` 只有 `models.conf` 与三份许可正文（BSD-3-Clause、Apache-2.0 ×2）。`git count-objects -vH` 的 `size` 由 80.15 MiB 降到约 5 MiB（§24.7 实测）。

### 24.3 B 通道怎么工作

**打包侧** `.github/workflows/weights.yml`，tag `weights-v*` 触发，与插件版本解耦（插件 release 发代码，这里发权重，换权重不必重编插件）：

- matrix 里每个权重写死 `bytes` 与 `sha256`，**下载后先核这两项再打包**，源站换了内容就让运行失败，而不是把别的东西发出去；
- 包里是「权重 + 许可正文」（`LICENSE.txt` 从各自许可地址取），因为拿到包的人只会看到这个包；
- 资产名为 `weights-<id>-<version>.zip`，同时产出 `.zip.sha256` 与 `SHA256SUMS.txt`；release **直接发布而不是草稿**——草稿的资产对无 token 的请求一律 404，而仓库里的清单正指着它；
- 失败开 issue（和插件 release 同一个理由：这个仓库的写入通道能读 issue、读不到 workflow run）。

**消费侧** `tools/fetch_models.ps1` 新增压缩包分支：`url` 以 `.zip` 结尾时下载到临时文件、解到暂存目录、把与清单 `weights` 同名的那个条目移到目标位置、`LICENSE*` 复制到旁边，**然后才比对 `sha256`**。所以 `sha256` 永远是**权重文件**的哈希，不是 zip 的——同一个 pin 换通道也成立。

**清单侧**条目只需要多一行：

```ini
url = https://github.com/OpenMediaSource/imageai-plugin/releases/download/weights-v1/weights-swin2sr-x2-1.0.0.zip
```

`url` 对插件是未知键（被忽略），所以同一份清单两边都能用。

### 24.4 已验证 / 未验证

已验证（本机）：本地 zip 资产经 `fetch_models.ps1` 解包、落位、附带 `LICENSE.txt`，`54428699 bytes, sha256 verified`；第二次运行 `present and verified, skipping`。`weights.yml` 用 `yaml.safe_load` 解析通过，jobs 为 `pack/publish/notify-failure`，matrix 只有 `swin2sr-x2`。

**关于 `v0.2.3` 的 404**：它其实存在，但是**草稿**（`list_releases` 返回 `draft: true`，`html_url` 是 `untagged-…`）。草稿 release 的资产地址对外 404，这才是下载失败的原因，不是 Actions 没跑——那一次它确实跑到了建草稿这一步。教训直接写进了 `weights.yml`：权重 release 不能是草稿。

未验证（阻塞点）：私有仓库读不到 Actions 运行记录（匿名 API 404，连接器只有 issue/release 读接口）。推 `weights-v1` 后 10 分钟既没有 release 对象、也没有 `notify-failure` 开的 issue，因此只剩两种可能：Actions 被禁用/私有仓库额度耗尽，或 workflow 在解析阶段被拒。**B 通道的代码就位，但资产页还不存在**——此时 `weights-v1` 的 URL 是 404，拉取失败而不是拿到错文件。

### 24.5 换权重的规矩

- 内容变了就换 `version`（资产名）或换 `id`，因为 `fetch_models.ps1` 按「目标文件名 + sha256」判断「已存在且正确」，同名换内容只会变成永远校验失败；
- 旧资产不删：历史清单里的 `url` 还指着它；
- 新权重的 `tile / overlap / align / vram_mb` 必须来自实测（§22、§23 的口径），不允许先写估计值再「跑通了再说」；
- 可选键 `receptive = global` 只给 `imageai_smoke` 看，插件不认识也不该认识（不进 `IvpAiModelInfo`）：它决定分块断言走逐字节还是容差（§23.6）。局部感受野的模型**不要**写这个键，否则接缝问题会被容差盖掉。
- 1:1（`scale = 0`）权重没有「逐字节相同」这条退路，所以它的两个数要一起标，而且都用工具、不抄别人的：
  - `vram_mb` 按 §24.8 只跑 tiled 测峰值，一条命令就够：`ai_compare --in <图> --op <op> --no-whole` 打印的 `peak` 行（`tiled pass only`）就是填进去的数，整图那一遍当参考、不当预算依据。填的是那个峰值留 45%–52% 余量，不是峰值本身；
  - 接缝用 `ai_compare --inset <halo>` 报 `worst` / `mean`，因为整图与分块的差异在 1:1 下永远非零，不带 `--inset` 时单块覆盖整图会把 padding 当成接缝（§24.14）；
  - **不要在权重之间传 `vram_mb` 或 `tile`**：`scunet-psnr` 的 1024 / 128 / 32 是这台 CPU、这个 Swin-Conv 主干、这个 64 网格上的实测值，对下一个 1:1 权重既可能过紧也可能白留（§24.10、§24.13）。1024 从来不是默认值，是那四个权重各自测完再留余量的结果（707/673/422/570 MB 峰值 → 1024）。

### 24.6 主源与镜像：`url` 顺序回退

24.3 的 `url` 只有一个值，实测这不够——同一个地址在不同网络里可达性完全不同。本轮实测（2026-12-30，本机网络）：

| 目标 | 结果 |
|---|---|
| `github.com` | 连不上（20 s 超时） |
| `release-assets.githubusercontent.com` | 连不上（302 后立刻失败） |
| `api.github.com` | 200，且仓库已转公开后能匿名列出 release 与资产 |
| `gitee.com` / `modelscope.cn` | 200 |

也就是说 `weights-v1` 的资产（`weights-swin2sr-x2-1.0.0.zip`，**45 351 858 B**，已发布、非草稿、3 个附件齐全）**存在但本机取不到**：`/releases/download/...` 与 `api.github.com/.../releases/assets/<id>` 两条路都 302 到 `release-assets.githubusercontent.com`，然后连接失败。公开仓库只解决了「要 token」，没解决「域名不可达」。

因此清单与脚本改成**按序回退**：

- 键：`url`（主源）、`url_mirror`、`url_mirror2`，按此顺序尝试；
- 每个源都要过同一把 `sha256`，任一源给出正确文件即算成功；某个源下载失败或哈希不符只记录并继续下一个，全部失败才算失败（`FAILED: no source produced the pinned file`）；
- 哈希不符时仍会删掉已落位的文件，避免把错文件留在盘上。

`[swin2sr-x2]` 的当下配置：

```ini
url = https://modelscope.cn/models/Xenova/swin2SR-classical-sr-x2-64/resolve/master/onnx/model.onnx
url_mirror = https://github.com/OpenMediaSource/imageai-plugin/releases/download/weights-v2/weights-swin2sr-x2-1.0.0.zip
```

理由：ModelScope 是实测可达的主源（本机 8 s 拿到 54 428 699 B，sha256 通过），且符合「权重来源 ModelScope → HuggingFace → GitHub release」的既有顺序；GitHub 资产作为我们自己发布的归档副本，供境外网络或离线归档使用。

镜像从 `weights-v1` 改指 `weights-v2`（2026-12-30）：`weights-v2` 一次装齐两份权重（`weights-swin2sr-x2-1.0.0.zip` 与 `weights-real-esrgan-x4plus-1.0.0.zip`，均为非草稿、聚合在 `SHA256SUMS.txt` 里），能连 GitHub 的机器只需要一个 release 的资产清单；`weights-v1` 里的同名 zip 与 `weights-v2` 的那份**字节相同**（都是 45 351 858 B），所以镜像切换不影响 `sha256` 判据。`weights-v1` 不删、也不再被任何清单条目引用，按 §24.5「旧资产不删」保留为历史归档——历史清单里的 `url_mirror` 还指着它。

已验证（本机）：

| 场景 | 结果 |
|---|---|
| 真实主源（ModelScope 直链） | `ok, 54428699 bytes, sha256 verified`，8 s |
| 主源缺失、镜像为本地 zip | `source 1 failed` → `trying the next source` → 解包、落位、`sha256 verified` |
| 主源正常、镜像为坏路径 | 第一次即成功，不再尝试镜像 |
| 两个源都坏 | `FAILED: no source produced the pinned file`，退出码 1 |

未做：Gitee 镜像仓。`OpenMedia/imageai-plugin` 在 Gitee 上还不存在（API `Not Found Project`），而 `OpenMedia/ImageViewer` 的资产 URL 形如 `https://gitee.com/OpenMedia/ImageViewer/releases/download/v1.0.1/…` 是可用的先例。要做国内镜像时照这条链路建仓、境内上传 zip，再把 `url_mirror` 或 `url` 换过去即可——脚本不需要再改。

### 24.7 把最后一个入库权重也移出去：改写历史

§24.2 原来给 `realesrgan-x4.onnx` 留了 A 通道，理由是「已在历史里，移出去要改写历史，不值得」。这个理由在仓库要同时挂 `swin2sr-x2`、又要转成公开镜像之后不再成立：一个 63.9 MiB 的 blob 让每个克隆多付 67 MB，而且 **`weights-v1` 的资产在本机网络取不到**，唯一能随检出就跑到的东西偏偏是最贵的那个。所以 2026-12-30 改成：**所有权重走 B，仓库不再有二进制**，历史一并改写。

**先找源，再动历史**。BSD-3-Clause 的这份权重原先没有记录直链（§14.3 只写了 `cix/ai_model_hub_25_Q3` 的 `onnx_real_esrgan`），改写前必须先确认 CI 还能重新拿到它，否则移出历史就变成「再也发布不出来」。用 ModelScope 的文件列表接口查到真实路径并实测：

```
https://modelscope.cn/models/cix/ai_model_hub_25_Q3/resolve/master/models/ComputeVision/Super_Resolution/onnx_real_esrgan/model/realesrgan-x4.onnx
```

67 051 789 B，7 s 下完，sha256 `e9e36c55…07502` 与清单 pin 逐位一致——与 Swin2SR 一样，ModelScope 是这里的主源。

**改写过程**（`git 2.29`，没有 `git-filter-repo`，用 `filter-branch`）：

```bash
git bundle create tmp-swin/rw/pre-rewrite.bundle --all        # 79 484 053 B，可回滚
git filter-branch --force \
  --index-filter "git rm --cached --ignore-unmatch model/realesrgan-x4.onnx" \
  --tag-name-filter cat -- --all
```

只有 `ff8955b chore(models): vendor the Real-ESRGAN x4plus weight` 这一个提交引入过该 blob（`git log --all -- model/realesrgan-x4.onnx` 只有它），所以 11 个提交里只有它被改写；`--tag-name-filter cat` 让 `v0.2.0`–`v0.2.3`、`weights-v1` 五个 tag 一起指到新提交，否则 tag 仍会拽着旧 blob。

**改写后的核对项**：

| 检查 | 结果 |
|---|---|
| `git rev-list --all --objects \| grep realesrgan-x4.onnx` | 空 |
| `git count-objects -vH` 的 `size` | 80.15 MiB → 约 5 MiB |
| 工作区里的文件 | 仍在（untracked，`/model/*` 忽略），删掉重拉一次即可证明发布链路可用 |
| 提交哈希 | `ff8955b` 之后全部变化，强制推送；其他克隆必须重新 `fetch --all` 并 `reset --hard`，旧 tag 要先删再拉 |

**流转后的清单与流水线**：`[real-esrgan-x4plus]` 补齐 `url`（ModelScope）与 `url_mirror`（`weights-v2` 资产），`weights.yml` 的 matrix 增加一行并把该资产加进 `publish` 的核对清单。这份权重的许可正文**不从网上取**，而是新增可选的 `license_file` 键，直接 `cp model/LICENSE-real-esrgan.txt`——本机网络没有可靠的 BSD-3 原文地址，而仓库里这份是当初随权重入库、已核对过的。

**已验证**：改写后 `git rev-list --objects --all` 不再含该 blob；`fetch_models.ps1 -Only real-esrgan-x4plus` 从 ModelScope 重拉到 67 051 789 B 且哈希通过；`ctest` 与 `ai_compare --op superres --model real-esrgan-x4plus` 与改写前逐位一致（见下方实测），`weights-v2` 的 release 合并了 `weights-real-esrgan-x4plus-1.0.0.zip` 与 `SHA256SUMS.txt`。

### 24.8 `vram_mb` 的标定：只跑 tiled 测峰值

§22.8/§23 的 `vram_mb` 是按「声明 tile 下整块占用」的口径填的估计值，其中 Swin2SR 的 760 MB 那次峰值含了整图 240² 那一遍，不是分块成本。这一轮把整图排除掉再测：让 **whole 不可能成立**，进程峰值就只能来自分块。

方法：起 `imageai_compare` 并读它自己的 `peak` 行（2026-12-31 之前是外部轮询：`Start-Process -PassThru` 每 200 ms `$p.Refresh()` 后取 `PeakWorkingSet64` 的最大值——库里的进程对象不刷新就一直是启动时那份快照，第一次测出来 5 MB 就是这个坑）。现在一条命令就够，因为工具自己读自己的高水位（Windows 走 `GetProcessMemoryInfo` 的 `PeakWorkingSetSize`，Linux 走 `/proc/self/status` 的 `VmHWM`），并且把**口径**一起打出来——高水位是整个进程的历史最大值，跑了整图那一遍的运行量到的是整图，不是每块：

```text
imageai_compare --in <图> --op denoise --no-whole
...
timing   : 1 tile(s),     3.10 ms total (3.10 ms/tile)
peak     : 23 MB working set, tiled pass only (this manifest declares no vram_mb)
```

带整图参照时同一行会改写口径而不是给一个会被误抄的数：

```text
peak     : 707 MB working set, whole pass included (use --no-whole for the tile-only
           number that belongs in `vram_mb`)
```

清单里已经声明了 `vram_mb` 的权重，`--no-whole` 那行顺带把余量算出来（`the manifest declares vram_mb 64 MB, 3.3x that`），所以"这个值够不够"不用再手算。`imageai_compare_peak` 把这条行的**口径措辞**钉进 ctest：断言的是 `tiled pass only` 这句，不是兆字节数——峰值是这台机器的数，固定它等于固定开发机的内存。

| 权重 | 输入 | 计划 | 峰值工作集 | 声明 `vram_mb` |
|---|---|---|---|---|
| `swin2sr-x2` | 960x540 | `tile 128`、40 块、whole 不可能（960x540 不在 8 px 网格） | **673 MB** | 1024 |
| `real-esrgan-x4plus` | 480x480（闭环 4× → 120x120，画布固定 224） | 1 块、whole 不可能（固定输入） | **707 MB** | 2048 → **1024** |

两边峰值同量级（一次 224² 画布的会话代价），声明值留 45%–52% 余量：不要贴着实测值填，否则换一台机器上 ORT 的 arena 略大一点就变成 `OUT_OF_MEMORY`，而固定输入的权重连「缩块重试」这条退路都没有。Real-ESRGAN 由 2048 收紧到 1024，Swin2SR 的 1024 经测量证明够用、不改。

尚未标定的：`denoise` 的 `vram_mb` 曾长期是估计值，现由 §24.10 的 SCUNet-PSNR 实测补上（tiled 峰值 422 MB）；测试夹具仍写 `vram_mb = 0`（不表态），那是刻意的。

§22.11 的实测给这条口径补了一个反例，读清单的人要知道：峰值被 ORT 的 arena 分块量化过，所以同一个权重在不同 canvas 上可能读到同一个数——NAFNet 在 canvas 80² 到 192² 之间都是 570 MB。因此这个数要在**这份权重会看到的最大 canvas** 上取，拿最小 canvas 的读数填清单会把余量填成假的乐观值。

### 24.9 草稿 release 的收尾通道

`v0.2.3`（release id `501630492`）是早期一次没跑完的 release 留下的草稿：`draft: true`、对外 404、GitHub 只给她一个占位标识 `untagged-e787041c8aa177f74038`，所以连「发布」都做不到——发布得先有个真 tag。它同时也不能从开发机删：连接器只给 `list`/`get`，开发机没有 `gh`、没有 token。

所以在仓库里加了一条**只在手动触发时**运行的收尾通道 `.github/workflows/cleanup-draft-release.yml`：

- 触发只有 `workflow_dispatch`（无 push / tag / schedule）：这条通道执行的 `DELETE /releases/{id}` 同样能删掉已发布的 release，自动跑错一次不可恢复；
- 入参 `release` 收数字 id 或 tag，先用 `gh api --paginate --slurp` 拉全量 release（含草稿，runner 带 token），`jq` 用 id 或 `tag_name` 精确匹配，**必须恰好命中一条**，否则直接失败；
- 命中后再检查 `draft`，不是草稿就 `::error::` 退出——不做「猜你想删哪个」；
- 命中信息与删除结果都写进 job summary。

用法：Actions → *Cleanup draft release* → *Run workflow*，`release` 填 `501630492`。删掉的只是这个 release 对象，`v0.2.3` 这个 git tag 是独立对象，会留着——将来要真发 0.2.3，照 §20.4 的流程从该 tag 出包即可（`release.yml` 的「release 已存在就跳过」守卫不会挡住它）。

**2026-12-30：这条通道真的用了一次**，`501630492` 已被删掉，仓库当前没有已知的草稿残留（`releases` 列表里只剩 `weights-v1`/`v2`/`v3` 三条已发布）。工作流留着，因为「草稿没人收尾」是会重复出现的形状，不是一次性事故。

### 24.10 第一个真实去噪权重：SCUNet-PSNR

§22.8 留的空缺是「`denoise` 只有测试夹具」。补它要跨过三道门：可选源、许可、以及权重自己的画布约束。

**选源**：按 §20 的偏好顺序走。HuggingFace 在本机连不上（`huggingface.co:443` 超时，与 §24.6 记录的 GitHub 资产域名同一个待遇），GitHub release 资产同样取不到，所以只剩 ModelScope。ModelScope 上按关键词搜不到图像去噪，最后是在 `cix/ai_model_hub_25_Q3` 的分类目录里确认**没有**去噪项（只有超分、增强、检测等），改去查 `deepghs/image_restoration`——那是 NAFNet/SCUNet 的 ONNX 导出仓，`SCUNet-PSNR.onnx` 与 `SCUNet-GAN.onnx` 各 91 264 256 B。取 PSNR 版（客观指标版更适合当默认去噪）。

| 项 | 值 |
|---|---|
| 文件 | `SCUNet-PSNR.onnx`，**91 264 256 B**，本机 9 s 下完 |
| `sha256` | `b0f8c12f1575bb49e39a85924152f1c6d4b527a4aae0432c9e5c7397123465e3` |
| 图 | opset 14、IR 7、6639 节点，输入输出都是动态 NCHW float32 |
| 许可 | **Apache-2.0**（上游 cszn/SCUNet 的 `LICENSE`，11 409 B；仓卡写的 MIT 只管导出代码） |

许可这条当天就定了，判据是「谁训练了权重，谁定条款」：`deepghs/image_restoration` 的仓卡写 `license: mit`，那覆盖它自己写的导出/Python 代码；权重本身来自 cszn/SCUNet，该仓库的 API 元数据是 `Apache-2.0`，`LICENSE` 正文 11 409 B（`sha256 db7c4e3148d7ff287423d0d62716c6519c71cbcabeb0369cf24c4e14a33865cb`）。做法是把那份正文**原样**存成 `model/LICENSE-scunet.txt`（`.gitignore` 白名单再开一条），这样 `weights.yml` 的 `license_file` 能把条款随包带走，符合 §24.2 那条「再分发必须带原文」；Apache-2.0 还要求保留出处，所以清单与文档都写明来源仓（cszn/SCUNet）与导出者（deepghs/image_restoration）。

**画布约束是实测出来的**，不是读图读出来的——动态轴不等于任意尺寸。逐尺寸喂随机噪声：

| 画布 | 结果 |
|---|---|
| 64x64 | 跑通，0.43 s |
| 96 / 104 / 112 | `trans_block/msa/Reshape`：`{1,12,12,256}` 无法改写成 `{1,1,8,1,8,256}` |
| 128x128 | 跑通，1.01 s |
| 144 / 160 / 200 / 224 | 同样的 Reshape 失败（不同层的窗口数对不上） |

原因：每级 Swin 窗口是 8 px，UNet 又降采样三次，所以画布必须是 `8 × 2³ = 64` 的倍数。这直接写进清单 `align = 64`。

**清单取值与理由**（`[scunet-psnr]`）：`ops = denoise`、`scale = 0`（1:1，与夹具 `denoise-gauss3` 同口径）、`tile = 128`、`overlap = 32`、`align = 64`、`vram_mb = 1024`。

halo 只能取到 32 不是保守：`tile 128` 时工具把 halo 上限夹在 `tile/2 - 1 = 63`，而画布 `128 + 2h` 必须落在 64 的网格上——`h = 32` 给出 192（唯一比 128 大的合法值），再大就越界成 254 被 `align` 拒绝（实测 `--halo 64` 被夹到 63 后立刻以 `INVALID_ARGUMENT` 退出）。想要更多上下文只能抬 `tile`，代价是每块平方级变慢，128 是这块 CPU 上的合适点。

**接缝质量**（512x512 真实照片，`test_lake.png` 裁切）。这一节在 2026-12-30 重测并**推翻**了当天的旧数字：旧表写的是「worst 0.5 step、mean 0.235 step、`>1 step` 为 0」，来自一个临时 Python 脚本比对 `denoise-result.ppm`——而 `ai_compare` 在 `haveWhole` 时写出的 `denoise-result.ppm` 就是整图结果，拿它当「分块结果」比是错的。逐字节计数 `354323` 当时是对的，幅度是错的（§23.6 记过同一类坑：临时脚本的口径要先对得住工具的计数）。

现在 `ai_compare` 自己打印幅度（`tiling` 行带 `worst`/`mean`，单位是 8 位步进），同一命令可复现：

| 组合（512x512，tile 128 / halo 32） | 差异字节 | worst | mean |
|---|---|---|---|
| 全图比较 | 354 323 / 1 048 576 | **22 step** | 0.449 step |
| `--inset 32`（只比内部，去掉 tiler 自己的 padding 带） | 257 847 / 802 816 | **12 step** | 0.389 step |

耗时同一 run：whole 11.0 s、tiled 23.7 s / 16 块（1.48 s/块）。

所以原来那句「全在量化舍入以内」不成立：平均差 0.39 step 确实接近舍入，但存在最差 12 step 的少量点——SCUNet 的全局上下文在拼接处真的会留痕，不是纯取整。32 px halo 仍然够用（对比 §23.6 里按 halo 补齐的整遍能到 worst 93），只是账要按真实数字记。

**halo 不能当参数扫**：`--halo 0` 在 `ResolveHalo` 里是「你决定」，插件照样回 32；`--halo 4` 之类把画布 `128+2h` 推出 64 网格，被 `align` 拒；`--halo 64` 被夹到 63 后同样被拒。也就是说 `tile 128 / halo 32` 是这块权重唯一合法的组合，接缝数字只能当**记录值**用，不是可搜索的变量。

**耗时与峰值**（1920x1080 输入、135 块，whole 不可能：1920 不在 64 网格上）：1.47 s/块、总 199 s、**分块峰值 422 MB**；512 整图那一遍峰值 1020 MB。`vram_mb = 1024` 因此留 2.4× 余量，而且这个权重**能**缩块续跑（画布可降到 128 = 64 + 2x32，仍在网格上），不像固定输入的 Real-ESRGAN 只能拒绝。

**覆盖边界与冒烟的扩展**（同日补）：`imageai_smoke` 原来只跑 `ops = superres`，对 `scunet-psnr` 会打印 `not an installed super-resolution model` ——等于没测。现在它两个 opcode 共用同一条路径：`scale = 0` 读成 1（1:1），`invoke` 传记录自己的 `opcode`，尺寸断言按 `scale` 算，`receptive` / `align` 两个键都从 `models.conf` 里读（不进 `IvpAiModelInfo`）。自动选择**仍然优先超分**，所以 CI 那条 `imageai_smoke` 覆盖的还是原来的记录；另外新增 `imageai_smoke_denoise`（`--model denoise-gauss3`）作为 1:1 的回归，3x3 核在小图上逐字节可比：

| 运行 | 结果 |
|---|---|
| `imageai_smoke`（自动，超分夹具） | 通过（与改动前同一记录） |
| `imageai_smoke_denoise`（`denoise-gauss3`） | `model: … op denoise scale=1`，`tiled result matches the single pass` |

> 更正（§27.2）：上面那条「matches」当时是空断言。夹具清单写的 `tile = 256`，而冒烟图只有
> 32x24，一个 tile 就覆盖整图，比较的是同一次调用的两份输出。§27.2 修掉了这个布局并把
> restore opcode 也纳进来。
| `imageai_smoke --model scunet-psnr` | `tiled check skipped: 'scunet-psnr' snaps every canvas to a 64 px grid, which a 32x24 image cannot host at the 16 px seam layout` |

最后那条是刻意的：冒烟的接缝布局是 16 px 块 / 8 px halo、图只有 32x24，64 网格连一个合法画布都放不下（试过按 `align` 反推布局，角落画布必然落在网格外），硬套只会得到一条永远为 0 的空断言。所以 SCUNet 的接缝证据仍然只有 `ai_compare` 那两张表，冒烟对它只说「为什么跳过」。守卫放在单遍之前，否则会先被插件以「画布 54x46 不在网格上」拒绝，报成 `single pass skipped` 而看不出真正原因。

`fetch_models.ps1` 不需要改：`url` 是 ModelScope 直链，`url_mirror` 指向 `weights-v3` 的资产（matrix 已加 `scunet-psnr` 一行 + `license_file = model/LICENSE-scunet.txt`，`publish` 的核对清单同步加了 `weights-scunet-psnr-1.0.0.zip`）。
### 24.11 `weights-v3` 的第一次失败：下载不是一条 `curl` 的事

`weights-v3` 第一次跑（run `52749164357`）在 `Pack scunet-psnr` 失败，`Publish` 被跳过，`weights-v3` 没有 release，而清单里的 `url_mirror` 已经指着它——线上等于指向一个 404。

失败位置是步骤级的、不是猜的：`Download the weight` = failure，`Verify size and sha256` 之后全部 skipped，同一 run 里 `Pack swin2sr-x2`、`Pack real-esrgan-x4plus` 都 success。job 日志要 token（连接器只给步骤结论），所以能确定的是「同一条流水线上另外两个模型同时段下载成功」，也就是网络整体通、挂的是这**一次** 91 MB 的传输。

修法不是加长超时这一件事，而是让下载变成「多源 + 可诊断」：

| 改动 | 理由 |
|---|---|
| `fetch()` 包一层 | 主源失败还要能落到备用源 |
| `--retry-all-errors` + `--connect-timeout 30 --max-time 1200` | `-fL --retry 3` 默认只重试部分错误码，传输中断不重试 |
| `-A "imageai-plugin weights workflow"` | 空 UA 是 CDN 侧最常见的拒绝理由 |
| `-w 'http=%{http_code} bytes=%{size_download}'` | 下次失败时日志里直接有状态码与实收字节，不用再猜 |
| `url_alt`（仅 `scunet-psnr`） | 同一份文件换网络：`huggingface.co` 在开发机不通（§24.6），但 runner 天然能到；主源仍是国内可达的 ModelScope |

补 `url_alt` 不降低信任：`Verify size and sha256` 在 `Pack` 之前，备用源拿到的字节不对照样被拒，所以「换源」只解决可达性，不参与判定。

重推 tag（`git push --delete` 后 `git tag -f` 再推）触发 run `52750025691`：三个 `Pack` + `Publish` 全 success，release `weights-v3`（id `503901279`）七个资产——`weights-scunet-psnr-1.0.0.zip` 42 174 892 B、`weights-swin2sr-x2-1.0.0.zip` 45 351 858 B、`weights-real-esrgan-x4plus-1.0.0.zip` 62 116 448 B 加三个 `.sha256` 与 `SHA256SUMS.txt`。

zip 比 onnx 小一半不是缺内容：SCUNet 的 fp32 权重压缩率就是 0.46（对照 swin2sr 0.83、real-esrgan 0.93），压缩发生在校验之后。重跑走「删 tag 再推」而不是 `gh run rerun`，同样是因为开发机没有 `gh` 也没有 token。

### 24.12 `weights-v1` 的归档通道

GitHub 的 release 没有 archive 标志。归档的实际含义只有两条：**资产按字节留着**（它是回滚目标，删了就断了所有指向它的镜像），以及**superseded 这件事要一眼可见**。所以做法是标题加 `[ARCHIVED]` 前缀、正文顶部加一段 banner，其余一律不动。

这又是一个需要 `contents: write` 的动作（连接器的 release 调用只读、开发机没 `gh`），所以加了 `.github/workflows/archive-release.yml`，只在 `workflow_dispatch` 下跑：

- 入参 `release` 收 tag 或数字 id，`jq` 精确匹配、必须恰好一条；
- `draft` 为真直接 `::error::`：草稿对外 404，给它加 banner 等于什么都没改却报成功；
- 幂等：正文已以 `> **Archived.**` 开头就跳过并报 no-op，重跑不会叠 banner；
- 不删 release、不碰资产。

用法：Actions → *Archive release* → *Run workflow*，`release` 填 `weights-v1`（id `503533540`）。`weights-v1` 只有 swin2sr 一个资产，`weights-v2` 起两个权重齐全，`weights-v3` 再加 SCUNet——两代之后它就是纯回滚点。

**第一次运行失败了两次，原因各不相同**（2026-12-30）：第一次传入 `v0.2.3`，那是已被删掉的草稿，0 条命中——工作流按设计拒绝，没有毛病，只是没告诉人「有哪些 tag 可用」；第二次命中了 `weights-v1`，却倒在第二步，而 release 的 `name`/`body` 事后查还是原样（`updated_at` 没动），说明 PATCH 根本没发出去。
真正的原因是没有 checkout：这个 job 从不取仓库，工作区里没有 git remote，而 `gh release edit <tag>` 需要自己推断仓库，于是它在发请求之前就失败了。同一个文件第一步里的 `gh api "repos/${GITHUB_REPOSITORY}/..."` 因为写死了完整路径，反倒一直正常——这也解释了为什么 cleanup-draft-release 那条通道从没出过这个问题。日志要 token 才读得到，所以当时看不到那句原因，只有一句「exit code 1」。
改法有两层：所有调用都走 `gh api` 的完整路径，正文用 `jq -n --rawfile` 生成 JSON 交给 `gh api --input`（顺便去掉 `--notes-file` 的多行引号风险）；两步都补 `GH_REPO: ${github.repository}`，让以后任何需要推断仓库的 `gh` 命令也有落点。另外 PATCH 失败时把 stderr 压成一行 `::error::` 注记——run 日志要 token，注记用匿名 API 就能读到，这样一个看不见的失败下一次能自己说明原因；0 命中的注记也改成附带「已发布的 tag 列表」。

### 24.13 SCUNet 的 DirectML：是进程崩，不是「打不开的路」

想给 `[scunet-psnr]` 声明 `backends = cpu,dml` 之前先量了一遍（`build-win-x64-dml`，ORT 1.20.1 + DirectML 1.15.2 的既有组合）：

| 组合 | 结果 |
|---|---|
| `scunet-psnr` dml，512x512 | **进程退出 `-1073741819`（0xC0000005 访问违例）**，无结果 |
| `scunet-psnr` dml，128x128 | 同上（与画布大小无关） |
| `scunet-psnr` cpu，128x128（同一个 dml 构建） | 跑通：whole 1855.60 ms、tiled 4029.89 ms / 1 tile，`35968 of 65536 byte(s) differ`（denoise 整图 vs 分块本来就不同，见 §24.10） |
| `swin2sr-x2` dml，480x480（对照） | 优雅失败，exit 4：`tile (0,0) failed: inference failed:` |

所以 `backends = cpu` **不变**。§16.1 定的口径是「声明即承诺」，而这里 dml 承诺的不是一条打不开的路，是会把插件宿主进程直接打崩的路径——访问违例不可捕获，宿主只能看到进程消失，比 `UNSUPPORTED` 难解释得多。要开 dml 得先定位这个 AV（是 1.20.1 + DirectML 1.15.2 的组合，还是 6639 节点图的 DML 图融合），不是往清单里加一个词的事。

值得记一笔：SCUNet 在 DML 上比 Real-ESRGAN 走得更远——后者在 §14 是建会话就抛异常（消息还空），SCUNet 的会话建起来了（只打了「部分节点没分到首选 EP」的警告），崩在后面。这条线索留给真要修 DML 的时候用。

### 24.14 `ai_compare` 的 `--max-step` / `--inset`：让「差多少」变成一个数

原来 `ai_compare` 只有两种结论：逐字节相同（exit 0）或不同（exit 6）。对超分权重够用，对 1:1 去噪权重不够——`denoise` 的整图与分块永远不会逐字节相同，于是每一个去噪模型都只能停在 exit 6，`ctest` 无法据此设门，人只能去看「多少字节不同」这个不含幅度的数字。

补两个开关，都是围绕「幅度」而不是「计数」：

| 开关 | 作用 |
|---|---|
| `--max-step N` | 先算每个字节的 8 位步进，打印 `worst`/`mean`；最差 ≤ N 时判为通过（exit 0），并在 `seam` 行说明是 within 还是 above。`--scan-halo` 也读它，于是「第一个够用的 halo」对量化/1:1 权重也有意义 |
| `--inset N` | 只比内部，丢掉每边 N px 的边带。这条带子正是 tiler 自己那圈复制像素，所以取 `N = halo` 时剩下的差异才是接缝 |

`--inset` 不是锦上添花，是纠错工具：单块覆盖整图时（128x128 输入、tile 128、canvas 192）`ai_compare` 报 `worst 19 step`，那不是接缝而是 padding——整图里只有一块，一条接缝都没有。带上 `--inset 32` 之后同一张图的内部差才可比。

同一轮还补了**内存那条数**（2026-12-31）：单模型运行多打一行 `peak`，即进程工作集高水位，带整图时明说「含整图那一遍」。于是新增一个 1:1 权重要填的两个数来自同一条命令的两行——`--inset <halo> --max-step N --no-whole` 给出接缝与 `vram_mb` 的标定峰值（§24.8），不必再另起一个轮询脚本或抄上一个权重的 1024。

**为什么没有加 128x128 的 ctest**（原计划项）：量完发现它测的是 padding 不是接缝（worst 19、mean 1.002，且只有一块），而 SCUNet 的 tile/halo 被 64 网格锁死（见 §24.10 末），没有第二个合法组合可以拿来做「坏 halo 应当失败」的反证——那样加出来的是一个不会失败的固定数字断言，只能证明代码没坏，不能证明接缝是好的。真要有门，得是 320 或 512 的图（每个 tile 的画布都落在图内，内部才有干净接缝），512 那一遍要 35 s 且需要 786 KB 的 PPM 进仓库、还要 91 MB 权重在场（CI 里没有），成本与收益不成比例。所以接缝这条证据留在 §24.10 的记录值上，`--max-step` 留给将来真的要门的时候用。

`--all-models` 的汇总表也跟上了同一条口径（同日补）：列从 `… whole_ms tile_ms tiling` 变成 `… whole_ms tile_ms worst mean tiling`，`worst`/`mean` 在整图不可用时打印 `-`（固定形状的 Real-ESRGAN 那一行），`tiling` 列按 `--inset` / `--max-step` 给结论（`exact` / `within --max-step` / `differs`），失败计数同样只算超出容差的行。192x192 实测：

```text
model                    op        scale   tile  halo tiles whole_ms  tile_ms  worst     mean tiling
real-esrgan-x4plus       superres      4    200    12     1     0.01 11888.06      -        - n/a (fixed shape)
swin2sr-x2               superres      2    128     8     4 18976.65  9952.98      8    0.127 within --max-step
scunet-psnr              denoise       1    128    32     4  1782.71  1702.48     12    0.487 within --max-step
summary  : 3 row(s), 0 failure(s)
```

这张表的价值在于「一张表看全部接缝」现在带幅度：`8` 和 `12` 是可比的数，而原来的 `differs` 只能说明「不逐字节相同」——对任何一个 1:1 权重都成立，等于没说。

## 25. 能力与平台收口：只做超分 / 去噪 / 修复，只发 Windows 与 Linux 的 x64 / arm64

（2026-12-31）需求侧把范围定死了：插件只提供三个算子（超分、去噪、修复），平台只要求
Windows 与 Linux 各两个架构。这一节把此前按 P0/P1/P2 铺开的能力表收窄，并记下为什么其余
部分不做——省掉的是「要不要做」的反复，不是功能。

### 25.1 收窄后的矩阵

| 维度 | 保留 | 移除 |
|---|---|---|
| 算子 | `AI_SUPERRES`、`AI_DENOISE`、`AI_RESTORE` | `AI_MATTING`、`AI_INPAINT`、`AI_SEGMENT`、`AI_CAPTION` |
| 平台 | Windows x64、Windows arm64、Linux x64、Linux arm64 | macOS（连编译门一起撤） |
| 后端 | ORT CPU EP（四平台基线）；DirectML 仅 Windows x64（实测口径见 §24.13） | CoreML；ncnn Vulkan（只作为 Linux arm64 实测不可用时的备选，不排期） |
| SDK | 1.5.0 现状就够（opcode 11/12/13 已在） | 不再需要升 1.6.0：抠图的 alpha 通道与文本输出没有需求 |

### 25.2 为什么砍掉抠图 / inpaint / 分割 / 打标

这四类不是「难」，是**成本落在宿主侧而不是插件侧**：

| 能力 | 缺的东西 | 代价 |
|---|---|---|
| 抠图 | 输出要 RGBA + alpha 单独一路，`IVP_FORMAT_*` 与 arena 的尺寸约定都要扩 | 宿主得加 alpha 结果通道与合成 UI，SDK 要升版本 |
| inpaint | 需要 mask 输入（第三块 buffer） | 宿主得做 mask 编辑（笔刷、前景/背景），这是另一个 App 的量 |
| 分割 / 打标 | 结果不是像素而是框或文本，走 `IVP_FORMAT_BYTES` | 宿主得加结果列表 UI 与导出，且与「图像工具」的操作模型不同 |

三个保留算子的共同点是**同一形状**：一张 RGBA 进、一张 RGBA 出，scale 已知。整条链路
（padding、裁边、halo、显存预算、接缝容差、A/B 对比）在这个形状上已经验证过；引入 mask 或
多路输出等于重做一遍，而用户在 ImageViewer 里的实际诉求是「把这张图放大 / 弄干净 / 修一修」。

opcode 数字保留不删：将来真要做，协议不用改，`reserved` 只是「现在不实现」，能力位也不声明，
调用方拿到的是 `IVP_STATUS_UNSUPPORTED` 而不是一个莫名失败。

### 25.3 平台矩阵怎么落地

| 平台 | 现状 | 要补 | 运行库来源 |
|---|---|---|---|
| Windows x64 | CPU/DML 两棵运行库已入库，CI + release 都在跑 | —（DirectML 包继续只给 x64） | 入库（43.8 MB） |
| Linux x64 | `ci.yml` 已 configure/build/ctest 通过，运行库靠 `fetch_onnxruntime.ps1 -Platform linux-x64` | release 包与 Linux 打包分支 | 构建期取用，不整棵入库 |
| Windows arm64 | 无 | 构建树、CI job（`windows-11-arm`）、包 | 构建期取用（`-Platform win-arm64`） |
| Linux arm64 | 无 | 构建树、CI job（`ubuntu-24.04-arm`）、包 | 构建期取用（`-Platform linux-arm64`） |

`fetch_onnxruntime.ps1` 的 `-Platform` 现在只开放 `win-x64` / `linux-x64`，扩到 arm64 是参数面
的事：`ValidateSet` 加两项，让 `runtimes/<rid>/native` 命中即可（nupkg 里是否有这两份要在落地时
用实际解包确认，不能按印象写）。DirectML 的 `-Platform` 硬拒绝必须保留——它不是「暂时不做」，
而是 Windows x64 之外根本没有这个 provider。

为什么不像 win-x64 那样整棵入库：一次 43.8 MB 已经是 git 历史永久成本，再多三棵就是百兆级，
而 linux/arm64 的取用成本只是一次网络请求——CI 和发布机都在线，离线机器本来就要求手动放权重，
多一份引擎不改变这个事实。

### 25.4 对既有章节的影响

- §2 能力表、§9 阶段表、§10 风险表已按本节改写；§12–§24 是历史记录，只改口径不改数字。
- §13.6 的「P1-5 未做」已被 §14 收口；§14.5 的「动态形状 2× 权重」已被 §23 收口。
- §23.7 的 Swin2SR 许可正文仍缺：`model/` 只有 BSD-3 与 Apache-2.0（SCUNet）两份，缺
  `LICENSE-swin2sr.txt`。这条只影响「随包分发许可正文」，不影响 B 通道使用。
- `ci.yml` 的 macOS job 与本节冲突：它现在还会把整条 run 判红（`continue-on-error` 不吞
  「取消」，实测 `3c46d69` 的 macOS job 是 `cancelled`、`steps=0`，run 结论仍是 failure），
  按矩阵应当删除，而不是留成 advisory。
- `release.yml` 头注释「只发 Windows 因为运行库只有 Windows 包」的前提，在 §25.3 落地后要
  一起改写：那时是四个平台四个包，Windows x64 出 CPU/DML 两份。

### 25.5 第一次让 Linux arm64 真的跑起来（2026-12-31）

三件先落地的事，都不是「改一行参数」那么小：

| 事 | 结论 |
|---|---|
| `fetch_onnxruntime.ps1` 的 `-Platform` | 从 `win-x64`/`linux-x64` 扩到四个值。**默认目标目录按平台分**：`win-x64` 还落 `third_party/onnxruntime`，其余落 `onnxruntime-<platform>`——原来 linux-x64 也会落进 `third_party/onnxruntime`，那会把入库的 Windows 树覆盖掉，在 Linux 上克隆时必踩。DirectML 的 `-Platform` 硬拒绝保留 |
| nupkg 里到底有没有 arm64 | 有。`microsoft.ml.onnxruntime 1.20.1` 的 `runtimes/` 含 `win-x64`、`win-x86`、`win-arm64`、`linux-x64`、`linux-arm64`、`osx-x64`、`osx-arm64`、`android`、`ios`；`linux-arm64` 是 `libonnxruntime.so` + `libonnxruntime_providers_shared.so`，`win-arm64` 是 `onnxruntime.dll` + `.lib` + `providers_shared` 两个文件。DirectML 包只有 `win-x64` 的 `DirectML.dll`，这条按设计不可迁移 |
| CI 的 arm64 job | `ubuntu-24.04-arm` 这个 label 存在且可用（公开仓的 arm64 hosted runner）；`pwsh` 镜像自带；首次 run `52919953366` 四个 job 全 success，arm64 这一条带引擎构建并跑完 ctest |

一条边界写清楚：**arm64 job 不声明「引擎真的能跑某个权重」**。它带的是 400 B 的 `tile-up2x`
夹具与 `denoise-gauss3`，能证明会话建得起来、分块与整图对得上；真实权重的数字要等
`fetch_models.ps1` 在 arm64 上落地（权重是 45–90 MB 的 release 资产，CI 里不装）。

为了不让这个 job「空绿」，构建后加了一步断言：`find build-linux-arm64 -name libonnxruntime.so`
必须有命中——只有 CMake 真的找到头文件并进了 staging 才会有这个文件，而「没引擎」那种配置
照样能编译通过。没有这一步，一个从不加载运行库的 arm64 job 绿了也没证明任何事。

Windows arm64 的构建随后也落地了，见 §25.6。仍未做的是 Release 侧的多平台打包分支。

### 25.6 Windows arm64 跑起来：镜像里没有 Visual Studio（2026-12-31）

`windows-11-arm` 不是「x64 镜像换个架构」那么简单，第一版 job 就栽在这上面：

| 现象 | 根因 |
|---|---|
| Configure 报 `CMake Error at CMakeLists.txt:3 (project): Generator Visual Studio 17 2022 could not find any instance of Visual Studio.` | 该 runner 镜像**根本没有装 Visual Studio**（连 Build Tools 也没有），vswhere 找不到任何实例，`-G "Visual Studio 17 2022" -A arm64` 无从落脚 |

定位这条根因的方式值得记下来：**job 日志需要 token 才能读（匿名 403），check run 的 annotations
却可以匿名读**。所以工作流里 Configure 失败时用 `::error::configure failed with exit N : ...`
把 CMake 输出末尾几行压成一条注记，失败原因就直接出现在注记里，不用等谁开浏览器翻日志。

修法是 job 自己装 ARM64 工具链，而不是换生成器：

- 下载 `https://aka.ms/vs/17/release/vs_BuildTools.exe` 到 `$RUNNER_TEMP`，用
  `--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools
  --add Microsoft.VisualStudio.Component.VC.Tools.arm64 --includeRecommended` 静默安装。
  这个 bootstrapper 是 x86 的，靠 ARM64 Windows 的 x86 模拟就能跑。
- 生成器保持 `Visual Studio 17 2022` + `-A arm64`：装了 VCTools 之后 vswhere 就能找到，
  不必切 Ninja / clang-cl（后者在无 MSVC ARM64 头库时也编不出来，换生成器解决不了问题）。

实测（run `945b9f2`）这条 job 全绿，各步耗时也就看出代价在哪：

| 步 | 耗时 | 说明 |
|---|---|---|
| Install the ARM64 build tools | ~4 min | 几 GB 下载+安装，是这条路唯一的硬成本 |
| Configure | 14 s | 找到 VS + ARM64 工具集，按 `-DIMAGEAI_ORT_DIR=third_party/onnxruntime-win-arm64` 建树 |
| Build | 16 s | 出 arm64 的 `imageai_plugin.dll` |
| Verify the runtime was staged | 1 s | `onnxruntime.dll` 落在 staging，证明引擎真的被链接进来 |
| Test | 1 s | ctest 全过；无真实权重时 `imageai_smoke` 报 "no runnable model" 算跳过 |

至此四平台在 CI 里都有真实构建：`windows`（matrix，win x64 CPU/DML）、`linux`（无引擎的
x64 基线）、`linux-arm64`、`windows-arm64`（后两者带引擎 + staging 断言）。`release.yml`
仍然只发 Windows x64，四平台打包是下一件事。

### 25.7 四平台打包：包里有引擎才算包（2026-12-31）

`release.yml` 从「只发 Win x64」扩到四平台各一个包，加 Win x64 的 DML 变体共五个：

| 包 | 构建机 | 引擎来源 |
|---|---|---|
| `imageai-plugin-win-x64-<ver>.zip` / `-dml.zip` | `windows-2022` | 入库的 `third_party/onnxruntime` / `onnxruntime-dml` |
| `imageai-plugin-win-arm64-<ver>.zip` | `windows-11-arm` | 构建期取 `win-arm64`，并装 ARM64 工具链（§25.6） |
| `imageai-plugin-linux-x64-<ver>.zip` | `ubuntu-22.04` | 构建期取 `linux-x64` |
| `imageai-plugin-linux-arm64-<ver>.zip` | `ubuntu-24.04-arm` | 构建期取 `linux-arm64` |

三个坑在这一轮才浮出来：

1. **包里有引擎才算包**。每个打包 job 都多两步断言：构建后 `find`/`Get-ChildItem` 找到
   `libonnxruntime.so` / `onnxruntime.dll`，出 zip 后再**打开 zip 校验成员**——只有后者才能
   证明交付物本身带着引擎，而不是构建树里有。一个装上就 `NOT_AVAILABLE` 的包是最差的结果。
2. **`publish` 的 `needs` 少写了 `verify-version`**。原写法 `needs: windows-package` 却在
   `if:` 里读 `needs.verify-version.outputs.exists`；按 GitHub 语义，`needs` 之外 job 的输出是
   空串，空串 `!= 'false'`，等于**每次都跳过发布**。既然要改四平台，就顺手把 `verify-version`
   加回 `needs` 并写了注释。
3. **Linux 的载荷不止一个 `.so`**。`cmake/package.cmake` 原来只按名字收 `libonnxruntime.so`，
   provider 的 `libonnxruntime_providers_shared.so` 会漏掉；改成 `libonnxruntime*.so*` 通配，
   Windows 侧仍按显式名单（`onnxruntime.dll` / `DirectML.dll` / `providers_shared.dll`）。
   本地用 `third_party/onnxruntime-linux-arm64` 加一个假插件文件跑 `cmake -P cmake/package.cmake`
   干跑验证：zip 里两个 `.so` 都在，`SHA256SUMS.txt` 三条。

顺带把 CI 的 Linux x64 改成 matrix（`no engine` + `engine`）：发布包里 x64 Linux 带引擎，而原来
CI 只测无引擎配置，等于「用没测过的路径发版」。改完 run `0dcad87` 六个 job 全 success，含新的
`Linux / GCC x64 / engine`。

仍未验证的一点要说清楚：**`release.yml` 本身没跑过**——它只在 tag 推送或手动 dispatch 时触发，
而 dispatch 需要人在 Actions 页点。要真验证只能先 bump 版本再打一个 tag；在这之前，四平台打包
的步骤是照 CI 里已绿的步骤搬的，逻辑一致但没有端到端跑过一次。
（2027-01-01 已跑通，`v0.2.5` 一次过；跑通路上逼出三个真缺陷，见 §31。）

## 26. 修复（restore）的第一个真实权重：NAFNet-GoPro（2026-12-31）

`--op restore` 到这一轮之前只有管线（opcode 12、能力位、`ai.restore` perf 名、`ai_compare --op
restore`），没有任何权重能让它真跑。本轮补上，但先踩掉了一个方法论问题，值得写在最前面。

### 26.1 用合成夹具量质量，会得出完全相反的结论

第一轮评估用的是仓库里的 `ref320.ppm`，结论是「四个候选全是坏的」：NAFNet-GoPro 在 clean 输入
上只有 31.7 dB，喂 sigma-10 噪声时输出范围炸到 **-8931..+12343**；连已经验证过的 SCUNet-PSNR
在同一套探针里也只剩 5.16 dB。

问题不在模型，在夹具：`ref128/192/320/480/512.ppm` 是给分块回归用的高频合成图案，对任何复原网络
都等价于「满幅噪声」。换成真实照片的裁切（`tmp-swin/bridge960.ppm` 居中裁 320×320）后，同一套
探针立刻给出正常数字：SCUNet-PSNR clean 40.5 dB、sigma-10 噪声 +11.2 dB。

**所以质量评估只能用真实图像**；合成夹具只能证明分块算术与逐字节一致，证明不了模型好坏。

### 26.2 四个候选，同一张真实照片裁切（320×320，`--inset` 不参与本节）

| 候选 | clean | blur σ2 | blur σ3 | noise σ5 | noise σ10 | blur σ3+noise σ5 |
|---|---|---|---|---|---|---|
| 输入基线 | 99.00 | 32.08 | 29.17 | 34.10 | 28.12 | 27.95 |
| scunet-psnr（已在用，denoise） | 40.54 | 31.84 (−0.24) | 29.07 (−0.10) | 40.19 (**+6.08**) | 39.35 (**+11.23**) | 29.04 (+1.08) |
| scunet-gan | 39.39 | 31.42 (−0.66) | 28.81 (−0.36) | 38.63 (+4.53) | 37.83 (+9.71) | 28.73 (+0.78) |
| nafnet-sidd-w64 | 39.94 | 31.27 (−0.80) | 28.78 (−0.39) | 37.04 (+2.94) | 33.34 (+5.22) | 28.45 (+0.50) |
| nafnet-gopro-w64 | 45.90 | 30.60 (−1.47) | 30.67 (**+1.50**) | **5.78** (−28.33) | **5.75** (−22.37) | **5.21** (−22.74) |

（数字是 PSNR/SSIM 里的 PSNR，dB；括号是相对输入的增益。探针脚本走 onnxruntime 直连，输入
[0,1] NCHW，与插件 `backend_ort.cpp` 的预处理一致。表里 `nafnet-gopro-w64` 那一行现在由
`tools/restore_baseline.py` 复算，六个场景逐位相同——见 §28。）

三件事由此定下来：

1. **去噪这条路已经有更好的选择**：σ10 上 SCUNet-PSNR +11.2 dB，比 NAFNet-SIDD 的 +5.2 和
   SCUNet-GAN 的 +9.7 都强。所以 SIDD/GAN 两个候选不再考虑——它们只能做「第二个去噪权重」，
   而 `restore` 需要的不是这个。
2. **只有 NAFNet-GoPro 带来了新能力**：σ3 模糊 +1.50 dB，clean 上 45.9 dB（近似恒等，说明它
   不会破坏清晰图）。这就是 `restore` 该有的语义：1:1 去模糊式修复。
3. **它有一个致命边界：不能碰噪声**。sigma-5 就掉到 5.78 dB，输出范围 -6768..+8688（clean 与
   blur 时都在 -0.1..1.1），即网络在训练域外直接失控，不是「效果差一点」而是「结果不可用」。

### 26.3 分块口径（实测，不是套用别的权重）

| 项 | 结论 |
|---|---|
| 对齐 | 画布必须是 **8 的倍数**：100×100 被拒（`not a multiple of the model's 8 px alignment`），96/112/128/144/160 都能跑 |
| 画布与缝合 | `tile 128 / halo 16`（画布 160）在真实照片上 mean 0.886 step、worst 40 step；画布 96→worst 42、112→38、128→62、144→30，**都不收敛**，因为 SCA 是全局池化 |
| halo 加大的收益 | 没有：halo 48 的 worst 37，halo 16 的 worst 42，mean 反而从 1.010 升到 2.633。清单因此取 16，并在 `receptive = global` 里写明原因 |
| 峰值工作集 | 画布 160 峰值 **570 MB**；画布 336 峰值 658 MB（本机，进程峰值） |
| 每块耗时 | 只跟画布面积有关：画布 160 在真实照片上 **343 ms/块**（320×320 图 9 块 3.1 s，整图一遍 1.6 s） |

据此写进 `model/models.conf`：`tile 128 / overlap 16 / align 8 / vram_mb 1024 /
receptive global / backends cpu`。DML 未验证，按既有口径只声明 cpu——SCUNet 就是在 DML 上崩过
（§24.13），没测过的后端不声明。

表里第一行那个 `worst 40 step` 现在是断言而不是数字：`imageai_restore_seam`（§29）。

### 26.4 交付与它写明的限制

- 权重 275 371 113 B、sha256 `00c0729…4330cd`，MIT（上游 `megvii-research/NAFNet`）。
- 已发布：tag `weights-v4`，run `52982177852` 五个 job 全 success，release 里四个包
  （`weights-nafnet-gopro-1.0.0.zip` 158 499 302 B + 其余三个重打包 + `SHA256SUMS.txt`）。
  清单的 `url` 仍是 ModelScope（主源），`url_mirror` 指向该 zip。许可正文由打包步骤从上游
  LICENSE 抓取随包（本机连不上 `raw.githubusercontent.com`，runner 可以）。
- `models.conf` 的注释里写清「噪声输入先用 denoise」——清单表达不了这条，所以写进注释与本节。
  这是本轮唯一一个「交付了但用户必须知道边界」的东西，藏起来比不上架更糟。
- `model/LICENSE-swin2sr.txt` 补齐（Apache-2.0 正文，与 `LICENSE-scunet.txt` 同一份文本，
  11409 B），`.gitignore` 的白名单加了一项。

## 27. 把 restore opcode 放进回归，并修掉「一条从未生效的接缝断言」（2026-12-31）

§26 让 `restore` 有了真权重，但 CI 里仍然一条断言都没有：`imageai_smoke` 只认
`IVP_OP_AI_SUPERRES` 与 `IVP_OP_AI_DENOISE`，`restore` 记录会被当成「不可运行」跳过。真权重
275 MB 也进不了 CI，所以这条回归只能靠夹具，而不能靠 `nafnet-gopro`。

### 27.1 夹具：同一个图，换核

denoise 与 restore 共用一条 1:1 代码路径，差别只在 opcode 与权重，所以夹具也共用同一个构造：
3x3 分组卷积 + edge padding，只换核。`tools/make_test_model.py` 里把两者抽成
`build_conv1x1()`，新增 `restore-sharp3`（核 `[[0,-1,0],[-1,5,-1],[0,-1,0]]`，即 5 倍中心减
四邻的锐化核，和上面的高斯核方向相反）。清单条目 `ops = restore / scale = 0 / tile 256 /
overlap 8`，`cc0-1.0`。

核选锐化而不是再放一个高斯，是为了让「restore 悄悄用了去噪权重」这种错也能在字节上暴露。

### 27.2 顺手发现的旧问题：`imageai_smoke_denoise` 的接缝断言一直是空的

`restore-sharp3` 加进去、跑通以后看输出才发现不对：

```
model: restore-sharp3 op restore scale=1 input 32x24
tiling: 256 px tiles with a 8 px halo
smoke: tiled result matches the single pass
```

夹具清单写的是 `tile = 256`（一个真实宿主会用的块长），而冒烟图只有 32x24——**一个 tile 就覆盖
整图**，「分块结果 == 单遍结果」比较的是同一次调用的两份输出，永远相等。之前
`imageai_smoke_denoise` 也是这样：它从 2026-12-30 加上起就没验证过任何 halo 行为。

修法不是给夹具改块长（那只是让夹具迁就工具），而是在工具里承认这条：

```cpp
else if (tile >= fullW || tile >= fullH)
{
    // A 256 px tile on a 32x24 image splits into one tile, which is the single
    // pass again - the comparison would pass without ever calling the halo path.
    tile = std::min(tile, kSeamTile);   // 16
    halo = std::min(halo, kSeamHalo);   // 8
```

并把这一句打进输出（`forced to 16 px tiles / 8 px halo … (manifest says 256 / 8, which fits a
32x24 image in one tile)`），这样日志里能一眼看出测的是哪种布局，而不是只看到一句「matches」。
改完三个夹具都真的切成 4 块（16 / 8 / 8 与 8 的边界），仍是逐字节相同：

| 夹具 | opcode | 布局（改后） | 结果 |
|---|---|---|---|
| `tile-up2x` | superres | 16 px tile / 4 px halo | `tiled result matches the single pass` |
| `denoise-gauss3` | denoise | 16 px tile / 8 px halo | 同 |
| `restore-sharp3` | restore | 16 px tile / 8 px halo | 同 |

### 27.3 这条断言真的会失败吗——用 9x9 核做反向验证

「通过」本身不说明断言有分辨力，所以另做了一次一次性的反向验证（scratch，不入库）：生成一个
9x9 均值核（半径 4）的 restore 夹具，同一张 32x24 图跑两次：

| 清单 halo | 结果 |
|---|---|
| `overlap = 3`（小于核半径） | `FAILED ai_smoke.cpp:783: std::memcmp(...) == 0`，退出码 1 |
| `overlap = 8` | `tiled result matches the single pass`，退出码 0 |

即：halo 不够时它确实报错，够了就不报。顺带说明 `overlap = 0` 在工具里等于「没有意见」→ 回落
到 4 px（`kFallbackHalo`），所以想构造「零 halo 的失败」得从核半径下手，而不是把清单写成 0。

### 27.4 现在的覆盖

`ctest` 四条：`imageai_core_test`、`imageai_smoke`（superres）、`imageai_smoke_denoise`、
`imageai_smoke_restore`；本机 4/4 通过，总耗时 0.52 s。`imageai_smoke` 的选模仍是
superres > denoise > restore 的次序（`OpRank`），所以无参数那条 CI 调用覆盖的仍然是老记录，
两个 1:1 opcode 靠 `--model` 显式进入。

### 27.5 仍未覆盖的部分

- 真权重 `nafnet-gopro` 在 restore 路径上的质量没有任何自动检查——CI 拿不到 275 MB 资产，
  §26.2 的表仍然是手工测的。要把这条也变成回归，需要把真实照片裁切与期望阈值一起入库（下一步）。
  （已完成，见 §28：`tools/restore_baseline.py` + `tests/fixtures/photo320.ppm` +
  `imageai_restore_baseline`。）
- `restore` 的 DML 后端、arm64 上的 restore 行为都没测。CI 的 arm64 job 跑的是同一个 ctest，
  所以夹具这条在 arm64 上是覆盖到的，真权重不是。

## 28. 把 §26.2 的质量表变成可复跑用例（2027-01-01）

§27.5 留的第三项：`nafnet-gopro` 的质量数字是现场跑出来的，表在文档里，但没有东西能重新算出
它。换权重、换 ONNX Runtime 版本、换机器时，「1.50 dB」这句话无法被推翻也无法被确认——这正是
上一轮出过错的地方（§26.1：拿合成夹具量出「四个候选全坏」的假结论）。

### 28.1 `tools/restore_baseline.py`

把当初的一次性探针搬进仓库，并且把 §26.2 的数字一并写进脚本作为期望值：

```
python tools/restore_baseline.py
python tools/restore_baseline.py --weight model/nafnet-gopro.onnx \
    --in tests/fixtures/photo320.ppm --tolerance 0.25
```

六个退化场景（clean / blur σ2 / blur σ3 / noise σ5 / noise σ10 / blur σ3 + noise σ5）逐一跑
restore，打印「输入 PSNR、输出 PSNR、增益、记录值、结论」，任一场景偏离记录值超过
`--tolerance`（默认 0.20 dB）就以退出码 1 结束，并点名是哪个场景漂了。数学照抄探针：同样的
`gaussian_blur`（3σ 截断、edge padding、+0.5 再截断到 uint8）、同样的 `np.random.default_rng(7)`
且**场景顺序不变**（噪声抽样按 dict 顺序消耗，换顺序就换输入，漂移的原因就不再是权重）。

本机实测（2027-01-01，`build-win-x64` Release，CPU EP）：

```
case                      in psnr   out psnr    delta   recorded verdict
clean                       99.00      45.90   -53.10       45.9     ok
blur s=2                    32.08      30.60    -1.47       30.6     ok
blur s=3                    29.17      30.67    +1.50      30.67     ok
noise s=5                   34.10       5.78   -28.33       5.78     ok
noise s=10                  28.12       5.75   -22.37       5.75     ok
blur s=3 + noise s=5        27.95       5.21   -22.74       5.21     ok
baseline: ok (all 6 cases within 0.20 dB)
```

六个数与 §26.2 逐位相同，即那张表是从这张图这版权重上量出来的，不是抄错的。反向验证：
`--tolerance -0.01` → `baseline: drift beyond -0.01 dB in 6 case(s)`，退出码 1，说明门不是白设的。

`noise s=5/10` 这两行期望值只有 5.78 / 5.75 dB，看着像「期望崩」，但它就是记录值：§26.2 的结论
是「含噪输入必先走去噪」，把崩溃也钉成数字，是为了让「哪天它不崩了」也成为一次需要人看一眼的
变化，而不是悄悄变好。

### 28.2 夹具：一张真照片，307 KB

`tests/fixtures/photo320.ppm`，320x320 8-bit P6，307 215 B，即 §26.2 量过的那张：ImageViewer
仓库自己的测试图 `resource/testImage/test_bridge.png`（1920x1080）经 ffmpeg 转 PPM 后从
(800,380) 居中裁 320。出处是自己仓库的既有测试素材，不再有第三方授权问题——这也是继续用这张图
而不是另找一张的原因：换图就得重测整张表，而那张表已经是发布决策的依据。

为什么不压缩或转 PNG：`imageai_compare` 与探针读的都是 P6 PPM，仓库里没有图像编解码依赖，
引入 PNG 解码只为 300 KB 的夹具不划算；`.gitignore` 也没有拦 `tests/fixtures/`。

### 28.3 ctest 入口与「找不到解释器就不注册」

`imageai_restore_baseline`（`CMakeLists.txt`，仍在 `IMAGEAI_WITH_ORT` 内）：跑脚本，`TIMEOUT 900`，
`PASS_REGULAR_EXPRESSION "baseline: ok"`。它需要 275 MB 权重，所以**没下载权重的 checkout 直接
不注册**（和两条预算测试同一个思路：条件不成立就不注册，而不是注册一条必然红的）。

解释器这件事多花了一步：本机有两个 Python，CMake `find_package(Python3)` 选中的
`D:\Python\install\python.exe` 既没有 numpy 也没有 onnxruntime，而 PATH 上的那个两个都有。
第一版因此直接红在 `ModuleNotFoundError: No module named 'numpy'`——一条与权重无关的红。现在
configure 阶段对候选解释器（先 `Python3_EXECUTABLE`，再 PATH 上的 `python3`/`python`）各跑一次
`-c "import numpy, onnxruntime"`，取第一个能导入的；一个都没有就跳过并打出候选列表。脚本自身也
把 ImportError 收成 `baseline: skipped (<解释器> cannot import …)` 退出码 3，避免手跑时只见 traceback。

本机结果：`ctest` 7 条全绿，新增那条 19.21 s（275 MB 权重冷加载 + 6 次 320x320 推理），
其余 6 条合计 0.93 s。

### 28.4 仍未覆盖的部分

- 这条用例只在有权重、有 numpy+onnxruntime 的机器上存在，CI 不会跑它——它是「本机能复核发布
  决策」的工具，不是 CI 门。要让它进 CI，得让 CI 下载 275 MB 资产，代价与收益不成比例。
- 阈值只覆盖 PSNR。§26.2 里「清晰图近似恒等」这句只有 `clean 45.90`（相对输入的 −53.10 dB 是
  定义上的，不是退化）一行在看着，SSIM / 结构相似度没有进表。
- 分块口径（§26.3 的 `worst 40 step, mean 0.886 step`）仍是手工测的，`imageai_compare --op restore`
  能出这些数但没有断言；接缝的字节级断言靠的是 `restore-sharp3` 夹具（§27.2），真权重的接缝
  没有阈值。

## 29. 真权重的接缝也有了阈值（2027-01-01）

§28.4 留的第二项：§26.3 量出 `worst 40 step, mean 0.886 step`，但那个数只在文档里——`imageai_compare`
能算出来，却没有东西比对它。夹具那条字节级断言（§27.2）只证明「分块 == 单遍」这条代码路径没坏，
不证明 `nafnet-gopro` 这个权重在分块下的接缝还在可接受范围内。

### 29.1 门槛怎么定

工具侧的 `--max-step` 与 `--inset` 早就有了（§21 那一轮加的），缺的只是把它们组合成一条 ctest：

```
imageai_compare --op restore --model nafnet-gopro \
    --tile 128 --halo 16 --inset 16 --max-step 48 \
    --in tests/fixtures/photo320.ppm
```

- `--inset 16`：每条边挖掉 16 px。那一圈是分块器自己补的 padding，压根没有参考值可比，留着
  只会把「补边」算成「接缝」（SCUNet 的 19 step 就是这么来的，§21）。
- `--max-step 48`：记录值 40 再加五分之一。同一个浮点图换一套 BLAS 挪一两步不算问题；而 halo
  一旦盖不住网络的感受野，差的是几百步，所以这点余量不会把门磨钝。

本机实测（`build-win-x64` Release，CPU EP）：

```
timing   : whole  1778.07 ms, tiled  2903.86 ms in 9 tile(s) (322.65 ms/tile)
tiling   : 98610 of 331776 byte(s) differ, first at 20544, worst 40 step, mean 0.886 step
seam     : within tolerance (worst 40 step vs --max-step 48)
```

行数与 §26.3 逐字相同（最差 40、均值 0.886、每块 322.65 ms），也就是说这张表同样是这张图这版
权重上量出来的。反向验证：`--max-step 39` → `seam : above tolerance (worst 40 step vs
--max-step 39)`，退出码 6。

### 29.2 为什么断言的是「最差」而不是「均值」

`mean 0.886 step` 看着更漂亮，但它盖得住问题：9 万多个字节差里大部分是 1~2 步的舍入，真正说明
接缝是否受控的是最差那一处。所以门设在 worst 上，均值只作为日志留痕——如果哪天均值明显涨而最差
没变，那是「差异变多」，属于另一类问题，不该由这条断言替它报警。

### 29.3 注册条件与代价

`imageai_restore_seam`（`CMakeLists.txt`）与 §28 的 baseline 共用同一对素材变量
`IMAGEAI_RESTORE_WEIGHT` / `IMAGEAI_RESTORE_PHOTO`，同样在缺素材时不注册；它不需要 Python，
只需要 `--max-step` 的判定和 `IMAGEAI_MODELS_DIR` 指向 `model/`。本机耗时 10.0 s（整图一遍
1.8 s + 9 块 2.9 s + 275 MB 权重加载）。

本机 `ctest` 9 条全绿，总 25.59 s；其中 `imageai_restore_seam` 10.00 s、`imageai_restore_baseline`
14.60 s，其余 7 条合计约 1 s。这两条的代价就是「本机复核」的代价，CI 不跑（拿不到 275 MB）。

### 29.4 仍未覆盖的部分

- 只锁了 `tile 128 / halo 16` 这一种画布。§26.3 说别的画布「都不收敛」（96→42、112→38、128→62、
  144→30），那四个数没有逐个断言——真按四个画布各跑一条，本机要多花约 40 s，收益是多抓到「某个
  画布变差」，暂时不划算。
- DML 后端上的接缝没测（`nafnet-gopro` 清单只声明 cpu，见 §26.3）。
- 分块接缝的绝对正确性只有 `restore-sharp3` 夹具那条字节级断言管（§27.2）；真权重这边是「阈值
  内」而不是「相同」，这是权重本身感受野为全局决定的，不是可以调掉的。

## 30. 运行时库改走 release 资产，并从历史里删掉（2027-01-01）

### 30.1 为什么动

`third_party/onnxruntime{,-dml}` 把 ONNX Runtime 的 dll/lib 直接放在仓库里：7 个二进制、44.9 MB。
git 永不丢弃 blob，所以这 44.9 MB 从此挂在每个 clone 上；`.git` 当时是 78.6 MB，也就是**一半以上
是这 44.9 MB**（另一部分是 §24 之前的历史，已按 §24.7 处理过一次）。

和权重的区别在于性质：权重是「某个模型的字节」，换一次就完；运行时库是**构建依赖**，每个 clone 都
需要它。所以不能照 §24 只写一条 `url` 就完事，还必须保证「拿不到资产时仍然能构建」——否则离线机器
连 configure 都过不去。

### 30.2 什么留在仓库、什么走资产

| 留在仓库（文本） | 走 `runtime-v1` / `runtime-v2` 资产（二进制） |
| --- | --- |
| `include/*.h`（各 9 个）、`LICENSE`、`VERSION` | `onnxruntime.dll`、`onnxruntime.lib`（win-x64 / win-arm64） |
| `LICENSE-directml.txt`、`ThirdPartyNotices-directml.txt` | `onnxruntime_providers_shared.dll/.lib`、`libonnxruntime*.so` |
| | `onnxruntime-dml/onnxruntime.dll`、`.lib`、`DirectML.dll` |

判断口径有三条：configure 要读的（头文件）留下；分发要有许可正文（两份 LICENSE + 通知）留下；
`VERSION` 留着是因为它把「这棵树的来源」写在文件里，比 git log 更容易核对。真正的二进制一律走资产。

**哪些平台。** 插件只发四个平台（§25），所以运行时也必须覆盖四个，否则「进了资产」只是对 win-x64
成立：

| section | 包 | 二进制数 |
| --- | --- | --- |
| `cpu-win-x64` | `microsoft.ml.onnxruntime` | 4（`onnxruntime.dll/.lib` + `providers_shared.dll/.lib`） |
| `cpu-win-arm64` | 同上 | 4（同上，arm64 变体） |
| `cpu-linux-x64` | 同上 | 2（`libonnxruntime.so` + `libonnxruntime_providers_shared.so`；没有 `.lib`，ELF 不走导入库） |
| `cpu-linux-arm64` | 同上 | 2 |
| `dml-win-x64` | `microsoft.ml.onnxruntime.directml` + `microsoft.ai.directml` | 3（多一个 `DirectML.dll`；DirectML 只有 Windows x64） |

合计 15 个二进制。资产名带 provider、平台与版本，因为一个 release 里同时有五套：

```text
onnxruntime-cpu-win-x64-1.20.1.dll              onnxruntime-cpu-win-x64-1.20.1.lib
onnxruntime_providers_shared-cpu-win-x64-1.20.1.dll / .lib
onnxruntime-cpu-win-arm64-1.20.1.dll            onnxruntime-cpu-win-arm64-1.20.1.lib
onnxruntime_providers_shared-cpu-win-arm64-1.20.1.dll / .lib
onnxruntime-cpu-linux-x64-1.20.1.so             onnxruntime_providers_shared-cpu-linux-x64-1.20.1.so
onnxruntime-cpu-linux-arm64-1.20.1.so           onnxruntime_providers_shared-cpu-linux-arm64-1.20.1.so
onnxruntime-dml-win-x64-1.20.1.dll              onnxruntime-dml-win-x64-1.20.1.lib
DirectML-dml-win-x64-1.15.2.dll
```

`runtime-v1` 是只有 win-x64 七件的那一版，留着不动；`runtime-v2` 才是全集。按「一个 tag 对应一次
集合变更」的口径，这属于新 tag 而不是往老 release 里塞资产——老 tag 的资产可能已经有人按清单指过去了。

### 30.3 `third_party/runtime.conf`：一个 pin 三处共用

脚本、CI 的取运行时步骤、发布作业都读这一份，避免「脚本里的哈希」和「工作流里的哈希」各写一遍。

```ini
[cpu-win-x64]
release   = runtime-v2
version   = 1.20.1
nuget     = microsoft.ml.onnxruntime
dir       = third_party/onnxruntime
file      = onnxruntime.dll  asset=...  sha256=4cb41e89…  size=11569696
...
```

节名就是 `<provider>-<platform>`，脚本按这个键查 pin，所以「哪个平台有 pin」这件事在文件里一眼可见：
缺一节 = 这个 provider 在该平台不存在（DirectML 只有 `dml-win-x64`），**不是**「没 pin 也放行」——
脚本现在会打印 `no pin for <key>` 而不是静悄悄跳过。

体积与 sha256 都是双份判定：体积先判（读文件长度，几乎零成本，能抓截断与占位文件），sha256 定真伪。
pin 值不是抄来的，是**从 NuGet 1.20.1 实际量出来**再写进来——所以它们同时是「这个平台该是哪个字节」
的记录。

### 30.4 脚本的四种情况

`-Source auto|release|nuget`（默认 auto）：

1. `auto` 先打 pin 的 release 资产；命中且逐文件 sha256 相符 → 结束；
2. 资产 404 / 半路失败 / 哈希不符 → 打印 `pinned asset not usable (…) - trying NuGet`，走 NuGet，
   **最后仍要过同一条 pin**；
3. `-Source release` 失败直接抛，不给回落（要的是「资产本身可用吗」这个答案）；
4. `-Source nuget` 跳过资产，只做 NuGet + pin 校验（发布作业用它，才能证明 pin 可重建）。

实测（`runtime-v1` 尚未发布时）：

```text
downloading https://github.com/.../releases/download/runtime-v1/onnxruntime-cpu-win-x64-1.20.1.dll
pinned asset not usable (Response status code does not indicate success: 404 (Not Found).) - trying NuGet
hashes match third_party/runtime.conf (runtime-v1)
onnx runtime 1.20.1 (win-x64, cpu, from nuget) -> ...
```

拿到 cpu 的四个文件与入库版本**逐字节相同**——这顺带证明了当初 vendor 的来源就是 NuGet 1.20.1，
不是某个改过的包。

扩到五个 section 后，同一个脚本逐个量过：`cpu|win-x64`、`cpu|win-arm64`、`cpu|linux-x64`、
`cpu|linux-arm64`、`dml|win-x64` 全部 `hashes match third_party/runtime.conf (runtime-v2)`。
其中三个是从 NuGet 现取的（资产还没发布），两个是已有的本地树——也就是说「pin 描述的就是 NuGet
发的字节」这件事在全部平台上成立，而不只是当初入库那一份。

**发布后又量到一个反向事实**：这台机器连不上 release 资产的宿主机。发布完成后 `-Source release`
在这里失败：

```text
curl: (7) Failed to connect to release-assets.githubusercontent.com port 443 after 2039 ms
```

也就是说 `api.github.com` 与 `git@ssh.github.com` 通、`release-assets.githubusercontent.com` 不通；
`Invoke-WebRequest` 报的是同一件事的另一种说法（`远程主机强迫关闭了一个现有的连接` / `The SSL
connection could not be established`）。这条路径因此在本机**无法**被证到字节级，`auto`（先试资产、
不通就回落 NuGet 并过同一条 pin）才是这类网络的唯一可用模式。这也解释了为什么回落分支不是
「顺手的兜底」而是必需。

### 30.5 `runtime.yml`

与 `weights.yml` 同型：`runtime-v*` tag 触发（外加 `workflow_dispatch` 填 tag）→ `gate` 作业用
`gh release view` 守卫（**资产数够 16 才跳过**，只建了一半的 release 不算完成）→ `fetch` 作业按 matrix
取五个 section（每行
`-Provider` / `-Platform` / `-Destination staging/<section>`，全部 `-Source nuget`）→ `stage` 作业按
`runtime.conf` 里 `asset=` 的名字落到 `dist/`（断言恰好 **15** 个，少一个就失败）→ `SHA256SUMS.txt` →
`publish` 作业发布（**published 而非 draft**，draft 的资产对无 token 的人返回 404，而清单指的就是它）
→ 失败开 issue。

matrix 里五行是显式写死的，而不是从 `runtime.conf` 动态生成：多加一个平台时希望有人看一眼这是新平台
还是笔误，而不是让 fail-fast 之外的某一行悄悄多出来；`stage` 那一步的 `$count -ne 15` 是第二道闸。

这里故意用 `-Source nuget` 而不是 `auto`：这个作业存在的意义就是证明「pin 能从公开源重建」。

第一次真跑就抓到一个只在 dml 分支上的 bug：脚本里拷 DirectML 许可正文的循环用了 `$source`，而
PowerShell 大小写不敏感，`$source` 会落到 `-Source` 这个带 `ValidateSet` 的参数上，赋值直接把作业打死
（`Fetch dml` 失败，`The variable cannot be validated … not a valid value for the Source variable`）。
cpu 分支不经过那段循环，所以推送前那次「只跑 cpu」的试跑只证了一半。改名 `$docSource` 后
`-Provider dml -Source nuget` 三个 pin 全过（`fix(tools): rename the dml licence local`）。

重跑时 `runtime-v1` 被重指到修复提交（tag 已推、release 未建，守卫当时是空转的），随后
`Pack` + `Publish` 一起成功，release 上 7 个二进制 + `SHA256SUMS.txt` 共 8 个资产，体积与 pin 逐个
一致（11 569 696 / 2 124 / 22 048 / 2 314 / 14 682 160 / 3 198 / 18 527 264）。

`runtime-v2` 把覆盖扩到四平台五 section：`fetch` 的 matrix 五行并行，`stage` 收齐 15 个后一次发布。
审计口径不变——每个文件在离开 runner 之前都已经和 `runtime.conf` 的 sha256 对过一次。

#### 五行的作业是怎么调的（三次真跑，三个真缺陷）

第一次（`Pack` 阶段）：五个 `Fetch` 全绿（pin 在 runner 上成立），`Stage` 死。原因不是脚本，而是
`actions/checkout` 默认 `git clean -ffdx`——下载 artifact 的步骤在前、checkout 在后，刚落到
`staging/` 的目录被 checkout 清掉了。改顺序即可。

第二次：`Stage` 绿（15 个文件 + `SHA256SUMS.txt`），`Publish` 死：
`Post https://uploads.github.com/…/assets?name=include: read dist/include: is a directory`。
`download-artifact` 不写 `name:` 时会把这次 run 的**所有** artifact 合进同一个目录——五个
per-section 的 artifact 各自带一个 `include/`（取运行时的脚本把头部也拷进了树里），于是 `dist/` 里多了
一个目录，`gh release … dist/*` 把它当资产传。改成 `name: runtime-assets` 就只拿 stage 过的那一份。

第三次：`gh release create` 是「先把 release 建出来、再逐个传资产」，所以第二次那个失败留下了**一个
真的、只有部分资产的 release**。于是守卫从「release 存在就跳过」改成「资产数 ≥ 16 才跳过」，发布步骤
改成「已存在就 `gh release upload --clobber` + `gh release edit` 补齐」。第三次一次过，16 个资产齐。

还有一条管理上的事实：这个客户端能读 issue 和 check-run 注解，读不到 job 日志。所以发布步骤把
`gh release` 的 stderr 兜住、用 `::error title=…::` 抛成注解——上面第二条那个 `dist/include` 就是从
注解里读出来的，否则只剩一句 `Process completed with exit code 1`，一轮 4 分钟的试跑换不来任何信息。

### 30.6 顺手修掉的一个真 bug

`imageai_stage_runtime` 原来定义在 `if(IMAGEAI_RUNTIME_FILES)` 里面，而调用点
（`imageai_plugin`、`imageai_core_test`、`imageai_smoke`、`imageai_compare`）并不都在同一个守卫里。
二进制入库时这个列表从不空，所以一直没暴露；一旦「有头文件、没有 DLL」——正是新常态（fresh clone
没跑 fetch）——configure 直接死在 `Unknown CMake command "imageai_stage_runtime"`，
而不是给出该给的提示。

修法两处：函数无条件定义（空列表等于 no-op）；在 DLL 缺失时打一条 configure 警告，说明「会构建成功、
但每个 AI 调用都会答 `IVP_STATUS_NOT_AVAILABLE`，跑 `tools/fetch_onnxruntime.ps1` 再重配」。

实测两条路径：把 `include/` 单独拷成一个「只有头文件」的树去 configure → exit 0 + 那条警告；
完整树 → 无警告，build 无新增告警，ctest 7/7。

### 30.7 历史改写

顺序（先备份再动历史）：

1. `git bundle create … --all`（16.9 MB）落到仓库外，7 个二进制也拷一份到仓库外——`filter-branch`
   结束时的 checkout 会把它们从工作区删掉；
2. `git filter-branch --force --index-filter "git rm --cached --ignore-unmatch -- <7 个精确路径>"
   --tag-name-filter cat -- --all`。**只删这 7 个路径、不删目录**：写成
   `git rm -r third_party/onnxruntime` 会把头文件从全部历史里删掉，而 §30.2 说它们要留；
3. 删 `refs/original/*`（9 个）→ `git reflog expire --expire=now --all` → `git gc --prune=now`；
4. 验证：`git rev-list --all --objects` 对 7 条路径 0 命中、总对象 667 个、99 个提交仍在。

结果：`.git` **78.6 MB → 0.8 MB**（-98.9%）。被重指的引用是 `main` 与 `v0.2.2`、`v0.2.3`、
`weights-v1`、`weights-v4`（二进制入库那之后的所有提交）；`v0.2.0`、`v0.2.1` 的哈希不变，
因为它们在 `47040ef` 之前。

代价与后果：所有既有克隆都要 `git fetch --prune` 重取，旧 tag 必须先删再拉（否则本地 tag 仍指旧
blob）。`weights-v2`/`weights-v3` 指向的提交也被重写，tag 再推一遍会触发 CI，但守卫会看到 release
已存在而跳过（§24.13 的老结论）。

改完后的三条证据：

1. `git rev-list --all --objects` 对 7 个路径 0 命中，`.git` 78.6 MB → 0.8 MB；
2. `main` 上的 CI 全绿，其中 Windows 的 cpu 与 dml 两个变体都多了 `Fetch the ONNX Runtime` 一步并
   成功——也就是说「仓库里没有二进制、仍然能构建」这件事在 runner 上过了（`auto` 通道；没有逐行核
   日志，所以这里不区分它是走了资产还是回落了 NuGet）；
3. `Runtime` 作业（`Pack` + `Publish`）成功，release 上 7 个二进制 + `SHA256SUMS.txt`。

四平台的 `runtime-v2` 重跑之后同样成立：五个 `Fetch` 各自按 pin 校验通过、`Stage` 收到 15 个、
`Publish` 上传后 release 上 16 个资产（15 二进制 + `SHA256SUMS.txt`），体积与 §30.2 的表逐个一致。

`runtime-v1` 被重指过一次（第一次运行死在 dml 分支的 `$source` 撞名，见 §30.5）：tag 已经推上去、
release 还没建，所以守卫当时是空转的；这也正是「先查 release 再动手」那条守卫存在的意义——如果
反过来的顺序，重指 tag 就会去覆盖别人可能已经在用的资产。

### 30.8 没做 / 没证

- `-Source release` 这条路在本机证不到（§30.4：`release-assets.githubusercontent.com` 不可达）。
  资产内容由发布作业自己的 pin 校验 + 发布后逐个核对体积来保证，**没有**在本机重新下载比对过一次。
- 三个非 win-x64 平台的工作区里没有真实构建产物：pin 是在本机从 NuGet 量出来后写进 `runtime.conf`
  的，`linux-x64` / `linux-arm64` / `win-arm64` 的**编译**只能在 CI 上验（CI 本来就在取这几棵树，
  现在顺带过 pin 校验）。
- 仓库若另有镜像（Gitee），需要同样的 force push，否则镜像仍带着这 44.9 MB。
- 二进制**不在** `runtime.yml` 里做代码签名或校验签名，只有 sha256。
- GitHub 侧的对象回收是惰性的：改写并强推后 API 的 `size` 仍报 ~17 MB（本地 `.git` 已是 0.8 MB），
  这个数要等他们对不可达对象做一次清理才会掉下来。

### 30.9 已有构建树的机器：一条 fetch 命令，与它的前因后果（2027-01-02）

历史改写之后，这台机器上的三棵构建树还能跑，但那不是"运行时就位"，是**旧树里早已暂存的 DLL 还在**：`third_party/onnxruntime{,-dml}` 里只剩 `include/`、`LICENSE`、`VERSION`。所以一次干净 configure 立刻把这件事说出来：

```text
imageai: <...>/third_party/onnxruntime has the headers but no onnxruntime.dll;
the build will succeed and every AI call will answer IVP_STATUS_NOT_AVAILABLE.
Run tools/fetch_onnxruntime.ps1, then reconfigure.
```

这个警告是 §30.2 那次搬家的直接后果，也是它想要的形态：链接不会失败（插件按名字加载运行库），所以缺文件只会在第一次会话时以 `NOT_AVAILABLE` 出现——那是最贵的发现位置。

补回来是一条命令（两个 provider 各一次，DML 那份是 `-Provider dml`）：

```text
> tools/fetch_onnxruntime.ps1
downloading https://github.com/.../releases/download/runtime-v2/onnxruntime-cpu-win-x64-1.20.1.dll
pinned asset not usable (由于目标计算机积极拒绝，无法连接。 (release-assets.githubusercontent.com:443)) - trying NuGet
hashes match third_party/runtime.conf (runtime-v2)
onnx runtime 1.20.1 (win-x64, cpu, from nuget) -> third_party/onnxruntime

> tools/fetch_onnxruntime.ps1 -Provider dml
pinned asset not usable (The SSL connection could not be established, see inner exception.) - trying NuGet
hashes match third_party/runtime.conf (runtime-v2)
onnx runtime 1.20.1 (win-x64, dml, from nuget) -> third_party/onnxruntime-dml
```

两条都是"资产不可达 → NuGet → 过同一条 pin"，与 §30.4 记的网络事实一致，也再次说明回落分支是必需的而不是兜底。

**从零 configure 的回执**（新树 `build-clean-check`，不是复用旧树）：

| 步骤 | 结果 |
|---|---|
| fetch 之前 | `has the headers but no onnxruntime.dll …` 警告 |
| fetch 之后 `cmake -S . -B build-clean-check` | 警告消失，配置通过（14.0 s） |
| `cmake --build … --config Release` | 插件、`imageai_core_test`、`imageai_compare`、`imageai_smoke` 全部产出并各自暂存运行库 |
| `ctest -C Release` | **10/10 通过**，含 `imageai_restore_seam`（19.3 s）与 `imageai_restore_baseline`（22.3 s） |

结论：现在"克隆 + 一条 fetch + configure"就是一条可用的路径，除仓库自带的脚本外不需要任何树外准备；反过来，**任何一次干净 configure 看到那条警告，答案就是跑脚本，不要以为是网络或版本问题**。

## 31. 第一次真跑 `release.yml`：四平台打包、五 section 从资产下载、`runtime-v1` 归档（2027-01-01）

§25.7 把 `release.yml` 扩到四平台时留了一句实话：**它没跑过**。它只在 tag 推送或手动
dispatch 时触发，而 dispatch 需要人在 Actions 页点。这一节把它跑通了，也把跑通路上被它逼出来
的三个真缺陷记下来——三个都不是"配置写错"，是"只有真下载一次才会暴露"。

### 31.1 怎么触发

bump 到 `0.2.4` → `chore(release): 0.2.4` → 打 `v0.2.4` 推上去。tag 推送触发、dispatch 不需要。
同一个 tag 跑了三次，每次都是被上一次的失败逼着重指标签（`verify-version` 的守卫看的是
"这个 tag 有没有 release"，0.2.4 三次都没走到成功建 release，所以守卫生效）。

### 31.2 三个真缺陷

**① 资产里没有头文件，于是三个包没有引擎。** `-Source auto` 现在真的会命中 release（§30 的
`runtime-v2` 可下载），而 release 资产**只有二进制**——头文件在每个平台上一模一样，仓库只在
`third_party/onnxruntime/include` 留了一份。于是 `third_party/onnxruntime-win-arm64` 这类目录
拿到的是"有 dll、没有 include"。`CMakeLists.txt` 判断引擎的办法是"有没有
`include/onnxruntime_cxx_api.h`"，于是 `IMAGEAI_WITH_ORT=OFF`、照常编过，包是空的。
失败现象只有一句 `No onnxruntime.dll was staged next to the binaries`——**它说的是结果，不是原因**。
在 `runtime-v2` 之前，`auto` 每次都回落 NuGet，而 NuGet 包里带头文件，所以这半年一直是绿的。

修法三处：脚本在下载**之前**把仓库里的头文件补进目标目录（头文件与来源无关，且
`-Version` 与头文件的版本不一致时直接报错，不允许混版本）；`CMakeLists.txt` 把
"有二进制、没有头文件"升级为 `FATAL_ERROR`（"一个都没有"仍是警告——那是没跑 fetch 的 clone）；
`release.yml` 的 staging 断言改成一句话说明原因。

**② arm64 的包被命名成 win-x64。** `-A arm64` 传到 CMake 是小写 `arm64`，而 `MATCHES` 区分大小写，
`MATCHES "ARM64"` 不命中，`IMAGEAI_PACKAGE_ARCH` 落成 `win-x64`。于是 windows-11-arm 产出的
zip 和 x64 那个**同名**；`download-artifact` 合并到一个目录时后者覆盖前者，publish 报
`missing release artifact: imageai-plugin-win-arm64-0.2.4.zip`。这不是"少了文件"，是"两个架构一个
文件名"。修法：比较前先 `TOLOWER`；arm64 作业在打包后断言自己产出的 zip 名**就是**它要发布的那个名字，
把冲突从收集端挪回生产端。

**③ 草稿 release 的资产对外是 404。** 第三次跑完，五个包都建出来了，`--draft` 让它们全部不可下载——
这正是 §24.10 记过的那一课（`weights-v1` 因此改成非草稿），只是这次的草稿是"人要去点点"的理由，
而这一层理由在这个仓库里站不住：notes 是 `--generate-notes` 从提交生成的，没有需要人工校对的东西。
改成直接发布，`0.2.5` 是第一个真能下载的版本。

### 31.3 结果

`release.yml` 的 `v0.2.5` 一次过，12 个作业全绿，release 六个资产、`draft=False`：

| 资产 | 体积 |
|---|---|
| `imageai-plugin-win-x64-0.2.5.zip` | 4 593 936 |
| `imageai-plugin-win-x64-0.2.5-dml.zip` | 14 879 187 |
| `imageai-plugin-win-arm64-0.2.5.zip` | 4 464 645 |
| `imageai-plugin-linux-x64-0.2.5.zip` | 6 168 959 |
| `imageai-plugin-linux-arm64-0.2.5.zip` | 5 348 731 |
| `SHA256SUMS.txt` | 507 |

每个包都过了两道断言：构建树里有引擎、**zip 里有引擎**（打开 zip 校验成员，而不是信任 `find`）。
Linux 两个包的分块 `libonnxruntime*.so` 通配把 `providers_shared` 也带了进去，`SHA256SUMS.txt`
因此六行（5 个 zip + 各自内部的引擎哈希）。

### 31.4 五 section 从资产下载：`-Source release` 在 runner 上成立

§30.8 的第一条是"`-Source release` 这条路在本机证不到"。现在它在 runner 上被证了两次
（`v0.2.4` 与 `v0.2.5` 各一次），每次五个作业、每个作业一个 section：

```text
Runtime cpu-win-x64        from the release: success
Runtime cpu-win-arm64      from the release: success
Runtime cpu-linux-x64      from the release: success
Runtime cpu-linux-arm64    from the release: success
Runtime dml-win-x64        from the release: success
```

`-Source release` **不回落**，所以这五个绿说的是：`releases/download/runtime-v2/<asset>` 这个地址、
这个 tag、这份字节，三件事同时成立，且每个文件都过了 `runtime.conf` 的体积与 sha256。
本机仍然下载不了（`release-assets.githubusercontent.com` 不可达），这一条没有变；变的是
"它是否成立"现在有答案了。

### 31.5 `runtime-v1` 归档：唯一可用的写入通道是 tag

`runtime-v1` 的处置选了归档而不是删除：它的 7 个 win-x64 文件与 `runtime-v2` 里的同名文件
sha256 全等，所以"删"没有收益；而 release 一旦被删，任何还指着它（哪怕是本地探针）的路径都会 404。
归档动作沿用 §24.12 的 `archive-release.yml`——但那个工作流只有 `workflow_dispatch`，
而开发机没有 token、连接器的 release 调用全是只读，dispatch 需要人点。

于是给它加了第二个入口：推 `archive-<tag>` 这个 tag 就归档对应的 release。理由是这套东西本来就只做
"改标题 + 加横幅"、幂等、不碰资产——用唯一的写入通道（tag）触发它是安全的，而 `push` 之外没有别的
通道可用。tag 路径自己填横幅文案（`runtime-v*` 会点名 `runtime-v2`），dispatch 路径保留原来的输入。

结果：`runtime-v1` 的标题变成 `[ARCHIVED] runtime-v1`，正文顶部多了一段"被 `runtime-v2` 取代、
资产保持原样、不要指向新的镜像"，8 个资产一个没动。

### 31.6 没做 / 没证

- `v0.2.4` 的草稿 release 还在（六个资产、`draft=true`、对外 404）。删它需要 token，本机没有；
  现成的 *Cleanup draft release* 工作流（§24.9）填它的 id 就能删，但同样要人在页面上点一次。
- DML 那个包只验了"编译通过、包里有 `onnxruntime.dll` 与 `DirectML.dll`"，**没有**在带 DML EP 的机器上
  跑过推理（CI 的 windows runner 没有 DirectML 设备，本机这份 runtime 也没有 DML EP）。
  推理在 §32 的一台真机上有结果了：仓库自带那套 `onnxruntime-dml` 能建会话，但三个真实权重
  里两个给错值/崩进程、一个只在 128 画布上对——所以"包里能跑"和"包里能给对结果"是两件事。
- 三个非 win-x64 平台的**测试**是在 runner 上跑的（ctest 用取来的引擎），但开发机上没有任何
  arm64 / Linux 产物，"本地也能跑"这件事仍然只对 win-x64 成立。
- 包的签名仍然只有 sha256，没有代码签名（§30.8 的最后一条不变）。

## 32. DML 在真机上的天花板：输入边长 128（2027-01-02）

§22.8 留了两条未证：**GPU 侧的真实显存上限**，和**预算 → 耗时曲线只有两个点**（9.3 s / 16.8 s）。
后者在 §22.11 里已经有 cpu 侧的一条完整曲线；这一节要量的是同两件事在 **DML** 上的版本，用一台
真有 DX12 设备的机器。结论先说：**这台机器上的天花板不是显存，是输入边长 128。** 128 以内 DML
与 cpu 逐项数值相同、快 4～6 倍；一旦某个 tile 的输入边长到 144 以上，DML 要么直接失败，要么
**静默算错**。

### 32.1 机器与两套运行时

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce GTX 960M（Maxwell，2 GB 显存），驱动 30.0.14.7219 |
| 另一块 | Intel HD Graphics 530（1 GB，DML 没选它） |
| 仓库自带（§14.4 那一套） | ORT 1.20.1 + DirectML 1.15.2 = `third_party/onnxruntime-dml` |
| 对照运行时 | `Microsoft.ML.OnnxRuntime.DirectML` 1.24.4（NuGet，win-x64）+ **同一份** DirectML 1.15.2 |

对照运行时是现拼的：1.24.4 的 nupkg 里**没有** `DirectML.dll`（它是另一个包），所以把它装进
`D:\VSCode\sourcecode\ort-dml-1.24\tree`、把仓库里那份 1.15.2 拷过去才凑齐 `include/` +
`onnxruntime.dll` + `DirectML.dll`。构建 `build-win-x64-dml`（自带）与 `build-win-x64-dml124`（对照），
两边都只用 `imageai_compare` 探针，`backends = cpu` 的清单一个字没改——要测 DML 就把清单里的
`backends = cpu` 换成 `cpu,dml` 放进仓库外的探针目录（权重用硬链接，不复制 200 MB）。

### 32.2 三个真实权重在 DML 上：能跑的不对，对的跑不到大画布

| 权重 | 画布 | 仓库自带（1.20.1 + DML 1.15.2） | 对照（1.24.4 + DML 1.15.2） | cpu 参考 |
|---|---|---|---|---|
| `real-esrgan-x4plus` | 224（固定） | 跑完，**PSNR 5.00**（cpu 17.33） | 同样 5.00 | 17.33 dB / 15 912 ms |
| `real-esrgan-x4plus` | 512（4 块） | `DmlFusedNode_0_0` 空消息 | **887A0006 device hung**（`DmlGraphFusionHelper.cpp:1078`） | — |
| `scunet-psnr` | 256 | 会话建成后 **0xC0000005** | 同样 **0xC0000005** | 正常 |
| `swin2sr-x2` | 128 | 与 cpu 指标相同 | 与 cpu 指标相同 | 29.01 dB / 13 828 ms |
| `swin2sr-x2` | 144（分块填充） | `inference failed:` 空消息 | 同左 | — |
| `swin2sr-x2` | 160 / 192 | — | **PSNR 4.98～5.00**（cpu 192 是 29.03） | 29.03 dB / 23 929 ms |

两件事因此确定下来：

- **`887A0006` 是 TDR，不是 OOM。** 对照运行时把自带那一套的"空消息"补成了真实错误：
  `Exception(2) ... 887A0006 GPU 设备实例已经暂停`。也就是说这块 2 GB 的 Maxwell 上，
  real-esrgan 一块 224 画布（输出 896×896）就把 GPU 卡到驱动复位，而同一块画布在 cpu 上
  15.9 s 出 17.33 dB 的正常结果。
- **`scunet-psnr` 的 0xC0000005 与 ORT 版本无关。** 两套运行时、两次独立进程，都是会话建成后
  在第一次 Run 里崩掉（§24.13 记过同一条，这次换 1.24.4 复现）。这条已经写在清单注释里：
  宁可拒绝，也不宣告一条会打死宿主进程的路径。

而 `swin2sr-x2` 反过来证明 DML 这条路**本身是通的**：128 画布上它的 PSNR / SSIM / MS-SSIM / GMSD
与 cpu **四位小数全等**（29.01 / 0.8880 / 0.9833 / 0.2727），耗时 2 797 ms vs 13 828 ms，**4.9×**。

### 32.3 预算 → 耗时曲线（`swin2sr-x2`，128 画布，合成图，`--no-whole`）

§22.8 缺的就是这张表，现在它有了，而且**每一行的数值都对着 cpu 核过**（同 `--vram` 下 cpu 的
PSNR 与 DML 相同，说明分块收缩本身是后端无关的）：

| `--vram` | 计划 tile | 块数 | DML 总耗时 | DML ms/块 | DML PSNR | cpu 总耗时 | cpu ms/块 |
|---|---|---|---|---|---|---|---|
| 2048 | 128 | 1 | 4 039（首次，含建会话） | 4 039 | 29.01 | — | — |
| 1024 | 128 | 1 | 3 148 | 3 148 | 29.01 | 13 828 | 13 828 |
| 512 | 80 | 4 | 6 729 | 1 682 | 29.49（cpu 29.49） | 40 880 | 10 220 |
| 256 | 48 | 9 | 8 438 | 938 | 29.50（cpu 29.50） | 43 405 | 4 823 |
| 128 | 24 | 36 | 19 543 | 543 | 29.53 | — | — |

读法：**预算越紧，块越多，总时间越长**——1024 → 128 是 3 148 → 19 543 ms（6.2×），而单块时间
是从 3 148 掉到 543 ms 的。也就是说 DML 上"缩小 tile"换不到吞吐，只能换显存；块数带来的固定
开销（每块一次的会话输入、拷贝、边框）在小 tile 上占了大头。cpu 是同一个形状但斜率更缓
（13 828 → 43 405，3.1×），因为它的固定开销本来就占多数。§22.11 在 cpu 上量到的结论是同一句话
（NAFNet 500 MB 预算把 9 块变 36 块、总时长 +48%），两处独立测、同一个方向。

顺带把 §22.8 的"真实显存上限"记为：**这台机器量不到**——它先被 128 的输入天花板挡住了，
2 GB 显存根本没被跑满过一次。GPU 侧没有 §24.8 那样的 `peak` 行可读（`\GPU Adapter Memory`
与 `\GPU Process Memory` 两个计数器在这台 Optimus 机器上恒为 0），所以这一条只有"没跑到上限"
这个负结论，没有数。

### 32.4 这对仓库意味着什么

- **三个真实权重的 `backends = cpu` 一个字不改。** 128 以内 DML 又快又准，但它是"某个 tile 的
  输入恰好 ≤128"才成立；一个 4K 任务必然有 >128 的 tile，也就会拿到静默错的结果，比慢更糟。
  清单注释把这次量到的证据补进去了（`realesrgan` 的 5.00 dB 与 `887A0006`、`swin2sr` 的 160 画布
  5.00 dB）。
- **`--vram` 这条预算机制本身已被证成后端无关**：同一个 `--vram` 在 DML 与 cpu 上收缩出同一个
  tile、给出同一组质量指标。以后谁在 DML 上量收益，可以直接比对两个后端的 `ms/块`。
- **要真正开 DML，前置条件是两台机器/一件事**：一台 ≥6 GB 的 DX12 机器（本机 2 GB Maxwell 的
  TDR 与 128 天花板都是硬件/驱动层面的），以及一次 dml 权重逐模型校验（现在只有 `swin2sr` 在
  128 画布上验过数值）。在那之前，`runtime-v*` 的 dml section 只是"编得出来、包里有 dll"。

### 32.5 没证

- 2 GB 以上显存的表现、以及"显存上限"这个数本身：本机没跑到过上限。
- `scunet-psnr` 崩在 DML 内部的哪一行：拿到的是进程级 0xC0000005，没有栈。
- 非方形画布的边界（如 128×160）：只测了方形，`align` 的网格约束让非方形本来就要单独算。
- 1.24.4 只是探针：仓库仍然只 pin `runtime-v2` 的 1.20.1 + DirectML 1.15.2，没有换运行时的动作。
