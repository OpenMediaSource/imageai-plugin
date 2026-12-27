// imageai-plugin entry point: implements imageplugin/plugin.h (ABI v1, SDK 1.5.0).
//
// The host loads this DLL through ivplugin-host. Every INVOKE maps an opcode +
// a fixed C config (imageplugin/configs.h) + buffers to one tile of work.
// Buffer order:
//   AI_SUPERRES / AI_RESTORE / AI_DENOISE : [0]=input tile [1]=output tile (RGBA8)
//   QUERY_MODELS : [0]=output (IVP_FORMAT_BYTES, IvpAiModelHeader + records)
//   QUERY_PERF   : [0]=output (IVP_FORMAT_BYTES, IvpPerfHeader + records)
//
// The tiling loop is deliberately absent: it belongs to the host, which is what
// lets progress and cancellation work without a protocol change. This file sees
// one tile per call and must not assume anything about the ones around it.

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#include "ai_backend.h"
#include "ai_ops.h"
#include "imageplugin/ai.h"
#include "imageplugin/configs.h"
#include "imageplugin/perf.h"
#include "imageplugin/plugin.h"
#include "model_registry.h"
#include "perf_registry.h"
#include "plugin_paths.h"

#ifndef IMAGEAI_PLUGIN_VERSION
#  define IMAGEAI_PLUGIN_VERSION "0.1.0"
#endif

namespace {

const IvpPluginInfo kInfo = {
    sizeof(IvpPluginInfo),
    IVP_PLUGIN_ABI_VERSION,
    // Reserved opcodes (matting/inpaint/segment/caption) are not advertised
    // until they actually run, so the host greys them out instead of calling
    // into a stub.
    IVP_CAP_AI_SUPERRES | IVP_CAP_AI_RESTORE | IVP_CAP_AI_DENOISE |
        IVP_CAP_QUERY_MODELS | IVP_CAP_QUERY_PERF,
    0,
    "imageviewer.ai",
    IMAGEAI_PLUGIN_VERSION
};

struct Instance
{
    ImageAI::ModelRegistry registry;
    ImageAI::PerfRegistry perf;
    std::unique_ptr<ImageAI::AiBackend> backend;
    // One sandbox hosts one instance and the protocol serializes calls, but the
    // lock keeps a future multi-threaded sandbox from running two tiles through
    // one session cache.
    std::mutex lock;
    std::string lastError;
};

void SetError(IvpInvokeResponse* response, const char* text)
{
    if (response == nullptr)
        return;
    if (text == nullptr)
        text = "";
    std::strncpy(response->error_text, text, IVP_MAX_ERROR_TEXT - 1);
    response->error_text[IVP_MAX_ERROR_TEXT - 1] = '\0';
}

IvpStatus Fail(Instance* instance, IvpInvokeResponse* response, IvpStatus status,
    const char* text)
{
    if (response != nullptr)
        response->status = static_cast<uint32_t>(status);
    SetError(response, text);
    if (instance != nullptr)
        instance->lastError = text != nullptr ? text : "";
    return status;
}

template <typename T>
bool ReadConfig(const IvpInvokeRequest* request, uint32_t expectedKind, T& out)
{
    if (request->config.data == nullptr || request->config.kind != expectedKind ||
        request->config.size < sizeof(T))
    {
        return false;
    }
    std::memcpy(&out, request->config.data, sizeof(T));
    return out.struct_size >= sizeof(T);
}

bool IsAiOpcode(uint32_t opcode)
{
    switch (opcode)
    {
    case IVP_OP_AI_SUPERRES:
    case IVP_OP_AI_RESTORE:
    case IVP_OP_AI_DENOISE:
    case IVP_OP_AI_MATTING:
    case IVP_OP_AI_INPAINT:
    case IVP_OP_AI_SEGMENT:
    case IVP_OP_AI_CAPTION:
        return true;
    default:
        return false;
    }
}

// A query is an ordinary INVOKE, so it is answered before the per-op timing
// starts: the plugin must not count its own bookkeeping in the numbers it
// reports.
IvpStatus InvokeQueryModels(Instance& instance, const IvpInvokeRequest* request,
    IvpInvokeResponse* response)
{
    IvpQueryModelsConfig config{};
    if (!ReadConfig(request, IVP_CONFIG_QUERY_MODELS, config))
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "query models requires IvpQueryModelsConfig");

    if (request->buffer_count < 1 || request->buffers == nullptr ||
        request->buffers[0].data == nullptr || request->buffers[0].desc.size == 0)
    {
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "query models requires one output buffer");
    }

    const bool includeUnavailable =
        (config.flags & IVP_MODELS_QUERY_INCLUDE_UNAVAILABLE) != 0;
    const std::size_t written = instance.registry.Serialize(
        request->buffers[0].data,
        static_cast<std::size_t>(request->buffers[0].desc.size),
        config.opcode_filter, includeUnavailable, kInfo.capabilities,
        instance.backend->SupportedBackends());
    if (written == 0)
        return Fail(&instance, response, IVP_STATUS_OUT_OF_MEMORY,
            "model manifest does not fit the output buffer");

    // Report what was written, not the capacity: the sandbox forwards this size
    // and the host reads exactly that many bytes.
    if (response->buffers != nullptr && response->buffer_count >= 1)
        response->buffers[0].desc.size = written;
    return IVP_STATUS_OK;
}

IvpStatus InvokeQueryPerf(Instance& instance, const IvpInvokeRequest* request,
    IvpInvokeResponse* response)
{
    IvpQueryPerfConfig config{};
    if (!ReadConfig(request, IVP_CONFIG_QUERY_PERF, config))
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "query perf requires IvpQueryPerfConfig");

    if (request->buffer_count < 1 || request->buffers == nullptr ||
        request->buffers[0].data == nullptr || request->buffers[0].desc.size == 0)
    {
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "query perf requires one output buffer");
    }

    const std::size_t written = instance.perf.Serialize(
        request->buffers[0].data,
        static_cast<std::size_t>(request->buffers[0].desc.size),
        config.opcode_filter, config.max_samples);
    if (written == 0)
        return Fail(&instance, response, IVP_STATUS_OUT_OF_MEMORY,
            "performance snapshot does not fit the output buffer");

    if (response->buffers != nullptr && response->buffer_count >= 1)
        response->buffers[0].desc.size = written;
    return IVP_STATUS_OK;
}

IvpStatus InvokeAi(Instance& instance, const IvpInvokeRequest* request,
    IvpInvokeResponse* response)
{
    IvpAiConfig config{};
    std::string error;
    IvpStatus status = ImageAI::ParseAiConfig(request->config, config, error);
    if (status != IVP_STATUS_OK)
        return Fail(&instance, response, status, error.c_str());

    // Reserved opcodes are not advertised in kInfo, so a host that calls one is
    // out of contract: say so instead of failing later for a missing model.
    if (request->opcode == IVP_OP_AI_MATTING || request->opcode == IVP_OP_AI_INPAINT ||
        request->opcode == IVP_OP_AI_SEGMENT || request->opcode == IVP_OP_AI_CAPTION)
    {
        return Fail(&instance, response, IVP_STATUS_UNSUPPORTED,
            "opcode is reserved for a later release");
    }

    if (request->buffer_count < 2 || request->buffers == nullptr)
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "AI op requires an input and an output buffer");

    IvpBuffer in = request->buffers[0];
    IvpBuffer out = request->buffers[1];
    const bool querySize = (out.desc.flags & IVP_BUFFER_FLAG_QUERY_SIZE) != 0;
    if (in.data == nullptr || (!querySize && out.data == nullptr))
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "AI op requires a non-empty input and output");

    // P0 accepts RGBA8 only: it is what IvpAiConfig documents, and silently
    // reinterpreting 16-bit or HDR samples as 8-bit would corrupt the result in
    // a way the user cannot see from the UI.
    if (in.desc.format != IVP_FORMAT_RGBA8 || out.desc.format != IVP_FORMAT_RGBA8)
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "AI ops take RGBA8 tiles");
    if (in.desc.width <= 0 || in.desc.height <= 0)
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "AI op input has no pixels");

    const ImageAI::ModelSpec* model = config.model_id[0] != '\0'
        ? instance.registry.Find(config.model_id)
        : instance.registry.FindForOp(request->opcode);
    if (model == nullptr)
    {
        return Fail(&instance, response, IVP_STATUS_NOT_AVAILABLE,
            config.model_id[0] != '\0' ? "requested model is not installed"
                                       : "no model is installed for this op");
    }
    if ((model->opMask & IVP_CAP_BIT(request->opcode)) == 0)
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT,
            "model does not serve this opcode");
    if (!model->installed)
        return Fail(&instance, response, IVP_STATUS_NOT_AVAILABLE, model->reason.c_str());

    const int scale = ImageAI::ResolveScale(request->opcode, config, *model, error);
    if (scale <= 0)
        return Fail(&instance, response, IVP_STATUS_INVALID_ARGUMENT, error.c_str());

    const int64_t targetWidth = static_cast<int64_t>(in.desc.width) * scale;
    const int64_t targetHeight = static_cast<int64_t>(in.desc.height) * scale;
    const uint64_t requiredBytes =
        static_cast<uint64_t>(targetWidth) * static_cast<uint64_t>(targetHeight) * 4;

    // The host asks for geometry before it allocates: an upscaled tile can be
    // 16x the input and must not be guessed at.
    if (querySize)
    {
        if (response->buffers != nullptr && response->buffer_count >= 2)
        {
            response->buffers[1].desc.width = static_cast<int32_t>(targetWidth);
            response->buffers[1].desc.height = static_cast<int32_t>(targetHeight);
            response->buffers[1].desc.stride = static_cast<int32_t>(targetWidth * 4);
            response->buffers[1].desc.size = requiredBytes;
        }
        return IVP_STATUS_OK;
    }

    if (out.desc.size < requiredBytes)
        return Fail(&instance, response, IVP_STATUS_OUT_OF_MEMORY,
            "output buffer is too small for the target tile");

    const int inputStride = in.desc.stride > 0 ? in.desc.stride : in.desc.width * 4;
    const int outputStride = out.desc.stride > 0 ? out.desc.stride
                                                 : static_cast<int>(targetWidth * 4);

    status = ImageAI::RunTile(request->opcode, config, *model, *instance.backend,
        static_cast<const uint8_t*>(in.data), in.desc.width, in.desc.height,
        inputStride, static_cast<uint8_t*>(out.data), outputStride, error);
    if (status != IVP_STATUS_OK)
        return Fail(&instance, response, status, error.c_str());
    // A successful call can still leave a reason behind: AUTO falling back from
    // DirectML to CPU is the case. Keeping it in last_error means the host can
    // show "ran on cpu because ..." without this op needing a status for it.
    if (!error.empty())
        instance.lastError = error;

    if (response->buffers != nullptr && response->buffer_count >= 2)
    {
        response->buffers[1].desc.width = static_cast<int32_t>(targetWidth);
        response->buffers[1].desc.height = static_cast<int32_t>(targetHeight);
        response->buffers[1].desc.stride = outputStride;
        response->buffers[1].desc.size = requiredBytes;
    }
    return IVP_STATUS_OK;
}

IvpStatus PluginInvoke(void* instance, const IvpInvokeRequest* request,
    IvpInvokeResponse* response)
{
    if (instance == nullptr || request == nullptr || response == nullptr)
        return IVP_STATUS_INVALID_ARGUMENT;
    if (request->struct_size < sizeof(IvpInvokeRequest) ||
        response->struct_size < sizeof(IvpInvokeResponse))
    {
        return IVP_STATUS_INVALID_ARGUMENT;
    }

    Instance& self = *static_cast<Instance*>(instance);
    std::lock_guard<std::mutex> guard(self.lock);

    IvpStatus status = IVP_STATUS_UNSUPPORTED;
    if (request->opcode == IVP_OP_QUERY_MODELS)
    {
        status = InvokeQueryModels(self, request, response);
    }
    else if (request->opcode == IVP_OP_QUERY_PERF)
    {
        status = InvokeQueryPerf(self, request, response);
    }
    else if (IsAiOpcode(request->opcode))
    {
        const uint64_t startUs = self.perf.NowUs();
        status = InvokeAi(self, request, response);
        self.perf.Record(request->opcode, startUs, self.perf.NowUs() - startUs,
            status == IVP_STATUS_OK);
    }
    else
    {
        status = Fail(&self, response, IVP_STATUS_UNSUPPORTED, "unknown opcode");
    }

    response->status = static_cast<uint32_t>(status);
    return status;
}

IvpStatus PluginCreate(void** outInstance)
{
    if (outInstance == nullptr)
        return IVP_STATUS_INVALID_ARGUMENT;

    auto instance = std::make_unique<Instance>();
    instance->backend = ImageAI::CreateAiBackend();

    std::string error;
    if (!instance->registry.LoadFromDirectory(ImageAI::ModelsDirectory(), error))
    {
        // A broken manifest is a fixable configuration mistake, not a reason to
        // drop the plugin: keep the instance so the reason stays visible through
        // last_error and the model query answers "nothing installed".
        instance->lastError = error;
    }

    *outInstance = instance.release();
    return IVP_STATUS_OK;
}

void PluginDestroy(void* instance)
{
    delete static_cast<Instance*>(instance);
}

void PluginCancel(void* instance, uint32_t requestId)
{
    // Best effort by contract, and per-tile work is short: the host's real
    // cancellation is to stop sending tiles, which needs nothing from here.
    (void)instance;
    (void)requestId;
}

const char* PluginLastError(void* instance)
{
    if (instance == nullptr)
        return "";
    return static_cast<Instance*>(instance)->lastError.c_str();
}

const IvpPluginInfo* PluginInfo()
{
    return &kInfo;
}

} // namespace

extern "C" IVP_PLUGIN_EXPORT const IvpPluginApi* ivPluginGetApiV1(
    uint32_t hostAbiVersion)
{
    if (hostAbiVersion != IVP_PLUGIN_ABI_VERSION)
        return nullptr;

    static const IvpPluginApi api = {
        sizeof(IvpPluginApi),
        IVP_PLUGIN_ABI_VERSION,
        &PluginInfo,
        &PluginCreate,
        &PluginDestroy,
        &PluginInvoke,
        &PluginCancel,
        &PluginLastError
    };
    return &api;
}
