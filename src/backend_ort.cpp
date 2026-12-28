// ONNX Runtime backend (CPU execution provider).
//
// The runtime is loaded dynamically instead of being linked: the plugin must
// build and load on a machine that has no runtime at all (it then answers
// IVP_STATUS_NOT_AVAILABLE), and the release bundle ships onnxruntime.dll next
// to imageai_plugin.dll rather than inside it. ORT_API_MANUAL_INIT is what makes
// that possible with the C++ wrapper: every Ort:: call goes through the function
// table we hand it after LoadLibrary.
//
// One model path maps to one session, kept alive across tiles. A session holds
// the loaded graph and its arenas, so rebuilding it per tile - which is what a
// stateless tile handler would do - costs one to two orders of magnitude more
// than the inference itself. The cache is small and LRU because a user may
// switch models and each live session holds real memory.

#include "ai_backend.h"

#ifdef IMAGEAI_WITH_ORT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <list>
#include <map>
#include <system_error>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "plugin_paths.h"

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace ImageAI {
namespace {

// Two live sessions is enough for the app's "compare two models" case and keeps
// the cache from holding a whole model zoo resident.
constexpr std::size_t kMaxSessions = 2;

using OrtGetApiBaseFn = const OrtApiBase* (*)();

// The runtime handle stays open for the lifetime of the process on purpose:
// dlclose/LoadLibrary churn under a live Ort::Env is not worth the risk.
void* g_runtimeHandle = nullptr;
bool g_runtimeReady = false;
std::string g_runtimeError;
std::once_flag g_runtimeOnce;

std::string JoinPath(const std::string& dir, const char* name)
{
    if (dir.empty())
        return std::string(name);
    std::string result = dir;
    if (result.back() != '/' && result.back() != '\\')
        result.push_back('/');
    result += name;
    return result;
}

std::string LibraryFileName()
{
#if defined(_WIN32)
    return "onnxruntime.dll";
#elif defined(__APPLE__)
    return "libonnxruntime.dylib";
#else
    return "libonnxruntime.so";
#endif
}

void* OpenLibrary(const std::string& path)
{
#if defined(_WIN32)
    // UTF-8 -> UTF-16: the sandbox may live under a non-ASCII path.
    if (path.empty())
        return nullptr;
    const int length = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (length <= 0)
        return nullptr;
    std::wstring wide(static_cast<std::size_t>(length), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wide.data(), length) <= 0)
        return nullptr;
    wide.resize(static_cast<std::size_t>(length) - 1);
    return static_cast<void*>(LoadLibraryW(wide.c_str()));
#else
    return path.empty() ? nullptr : dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void* ResolveSymbol(void* handle, const char* name)
{
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

// Search order: an explicit override, then the plugin's own directory (what the
// release bundle ships), then the loader's default search path. The sandbox's
// working directory is not part of it, which is why the explicit candidates come
// first: relying on the OS search order would make behaviour depend on where the
// user started ImageViewer.
Ort::Env& RuntimeEnv()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "imageai");
    return env;
}

bool EnsureRuntime(std::string& error)
{
    std::call_once(g_runtimeOnce, []()
    {
        std::vector<std::string> candidates;
        if (const char* override = std::getenv("IMAGEAI_ORT_LIBRARY"))
        {
            if (override[0] != '\0')
                candidates.push_back(override);
        }
        const std::string moduleDir = ModuleFileDirectory();
        if (!moduleDir.empty())
            candidates.push_back(JoinPath(moduleDir, LibraryFileName().c_str()));
        candidates.push_back(LibraryFileName());

        std::string reasons;
        for (const std::string& candidate : candidates)
        {
            void* handle = OpenLibrary(candidate);
            if (handle == nullptr)
                continue;
            OrtGetApiBaseFn getApiBase =
                reinterpret_cast<OrtGetApiBaseFn>(ResolveSymbol(handle, "OrtGetApiBase"));
            if (getApiBase == nullptr)
            {
                reasons += candidate + ": OrtGetApiBase is missing; ";
                continue;
            }
            const OrtApiBase* base = getApiBase();
            const OrtApi* api = base != nullptr ? base->GetApi(ORT_API_VERSION) : nullptr;
            if (api == nullptr)
            {
                // A runtime older than these headers is a packaging mistake, not
                // a runtime condition: name both sides so it can be fixed.
                reasons += candidate + ": " +
                    (base != nullptr ? base->GetVersionString() : "unknown version") +
                    " does not provide API version " +
                    std::to_string(ORT_API_VERSION) + "; ";
                continue;
            }
            // No exception may escape here: call_once would cache the failure
            // and report it forever, but the host deserves a reason string.
            try
            {
                Ort::InitApi(api);
                (void)RuntimeEnv();
            }
            catch (const std::exception& ex)
            {
                reasons += candidate + ": runtime initialisation failed (" + ex.what() + "); ";
                continue;
            }
            g_runtimeHandle = handle;
            g_runtimeReady = true;
            return;
        }

        g_runtimeError = reasons.empty()
            ? "no ONNX Runtime library was found (set IMAGEAI_ORT_LIBRARY)"
            : "no usable ONNX Runtime: " + reasons;
    });

    if (!g_runtimeReady)
    {
        error = g_runtimeError;
        return false;
    }
    return true;
}

// Which execution providers the loaded runtime actually carries.
//
// Asked once and cached: the answer cannot change while the process lives, and a
// provider that is not in this list cannot be appended at all. DML support is
// therefore a property of the runtime file, not of this build - the same
// imageai_plugin.dll loads against a CPU-only runtime and against the DirectML
// one.
const std::vector<std::string>& AvailableProviders()
{
    static const std::vector<std::string> providers = []()
    {
        std::string error;
        if (!EnsureRuntime(error))
            return std::vector<std::string>();
        try
        {
            return Ort::GetAvailableProviders();
        }
        catch (const Ort::Exception&)
        {
            return std::vector<std::string>();
        }
    }();
    return providers;
}

bool HasProvider(const char* name)
{
    for (const std::string& provider : AvailableProviders())
    {
        if (provider == name)
            return true;
    }
    return false;
}

// DirectML is appended through the provider's own C entry point instead of a
// compile-time header: that symbol exists only in the DirectML build of the
// runtime, so looking it up is both the capability check and the call.
using AppendDmlFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);

AppendDmlFn DmlEntryPoint()
{
    static const AppendDmlFn entry = []() -> AppendDmlFn
    {
        std::string error;
        if (!EnsureRuntime(error) || g_runtimeHandle == nullptr)
            return nullptr;
        if (!HasProvider("DmlExecutionProvider"))
            return nullptr;
        return reinterpret_cast<AppendDmlFn>(
            ResolveSymbol(g_runtimeHandle, "OrtSessionOptionsAppendExecutionProvider_DML"));
    }();
    return entry;
}

bool AppendDmlProvider(Ort::SessionOptions& options, std::string& error)
{
    const AppendDmlFn entry = DmlEntryPoint();
    if (entry == nullptr)
    {
        error = "this ONNX Runtime build carries no DirectML provider";
        return false;
    }
    // SessionOptions is a thin wrapper over OrtSessionOptions*, so the provider's
    // C entry point takes it directly. Device 0 is the only adapter the contract
    // has an index for; a multi-GPU host picks one by starting the sandbox on it.
    OrtStatus* const status = entry(static_cast<OrtSessionOptions*>(options), 0);
    if (status == nullptr)
        return true;
    const char* const text = Ort::GetApi().GetErrorMessage(status);
    error = text != nullptr ? std::string(text) : std::string("DirectML provider was refused");
    Ort::GetApi().ReleaseStatus(status);
    return false;
}

// Which provider will actually run, or why the request cannot be honoured.
// AUTO means "the fastest provider this build has" (the SDK's wording), so it
// becomes DML when the runtime carries it and CPU otherwise. Naming a provider
// the build lacks is an error, never a silent downgrade: a user who asked for
// the GPU must not get a CPU result without being told.
bool ResolveBackend(int32_t requested, int32_t& effective, std::string& error)
{
    if (requested == IVP_AI_BACKEND_CPU)
    {
        effective = IVP_AI_BACKEND_CPU;
        return true;
    }
    if (requested == IVP_AI_BACKEND_DML)
    {
        if (DmlEntryPoint() == nullptr)
        {
            error = HasProvider("DmlExecutionProvider")
                ? "the DirectML provider is present but exposes no entry point"
                : "DirectML is not available in this ONNX Runtime build";
            return false;
        }
        effective = IVP_AI_BACKEND_DML;
        return true;
    }
    if (requested == IVP_AI_BACKEND_AUTO)
    {
        effective = DmlEntryPoint() != nullptr ? IVP_AI_BACKEND_DML : IVP_AI_BACKEND_CPU;
        return true;
    }
    error = "AI backend " + std::to_string(requested) +
        " is not implemented in this build";
    return false;
}

// How many sessions the reported VRAM budget allows.//
// Sessions are what this backend keeps resident: one per weight file, holding
// the model bytes plus the activations of a tile-sized graph. A host that sets
// max_vram_mb is saying how many may stay alive, so the number shapes the cache
// instead of being reported back as a hint. Unknown weight size means "do not
// guess": the default cap applies rather than a made-up budget.
std::size_t BudgetedSessions(const TileRequest& request)
{
    if (request.maxVramMb <= 0 || request.weights.empty())
        return kMaxSessions;
    std::error_code failed;
    const uint64_t weightsBytes = std::filesystem::file_size(request.weights, failed);
    if (failed || weightsBytes == 0)
        return kMaxSessions;
    const uint64_t budget = static_cast<uint64_t>(request.maxVramMb) * 1024ull * 1024ull;
    if (weightsBytes > budget)
        return 0;
    // Twice the file size: weights plus roughly one tile of activations. It is an
    // estimate, but an optimistic cache is what this budget exists to prevent.
    const std::size_t fits = static_cast<std::size_t>(budget / (weightsBytes * 2));
    return std::clamp<std::size_t>(fits, 1, kMaxSessions);
}

struct SessionSlot
{
    std::string key;
    std::unique_ptr<Ort::Session> session;
    std::string inputName;
    std::string outputName;
    // Read once at load time: 0 means the exporter left that axis dynamic.
    int fixedWidth = 0;
    int fixedHeight = 0;
};

// ORT's DirectML session creation reports an unpatchable graph as "Exception
// during initialization: " with nothing after the colon. Left as-is that reads
// like a dropped detail, so collapse the empty case into an explicit statement.
std::string Detail(const std::string& what)
{
    std::string text = what;
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == ':'))
        text.pop_back();
    if (text.empty() || text == "Exception during initialization")
        return "the provider reported no reason";
    return text;
}

std::string BuildSessionKey(const TileRequest& request, int32_t effectiveBackend)
{
    // Backend and precision are part of the key: the same weights compiled with
    // a different provider is a different graph, and reusing one for the other
    // would silently run the wrong thing. The key uses the provider that will
    // actually run, so AUTO and an explicit CPU request share one session.
    return request.weights + "|" + std::to_string(effectiveBackend) + "|" +
        std::to_string(request.precision);
}

// RGBA8 tile -> float NCHW RGB in [0,1]. Alpha is dropped here on purpose: the
// upscale writes it back by nearest neighbour, because a model trained on RGB
// would treat a premultiplied alpha channel as image content.
void RgbaToTensor(const uint8_t* source, int width, int height, int stride,
    float* destination)
{
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    for (int y = 0; y < height; ++y)
    {
        const uint8_t* row = source + static_cast<std::size_t>(y) * stride;
        for (int x = 0; x < width; ++x)
        {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            const uint8_t* pixel = row + static_cast<std::size_t>(x) * 4;
            destination[index] = static_cast<float>(pixel[0]) * (1.0f / 255.0f);
            destination[plane + index] = static_cast<float>(pixel[1]) * (1.0f / 255.0f);
            destination[plane * 2 + index] = static_cast<float>(pixel[2]) * (1.0f / 255.0f);
        }
    }
}

uint8_t ToByte(float value)
{
    const float clamped = std::clamp(value, 0.0f, 1.0f);
    return static_cast<uint8_t>(clamped * 255.0f + 0.5f);
}

// Tensor channels -> RGBA8 output. Alpha comes from the input tile scaled with
// nearest neighbour, so a super-resolved result keeps the source's transparency
// even though the model never saw it.
void TensorToRgba(const float* source, int channels, int width, int height,
    const uint8_t* alphaSource, int alphaWidth, int alphaHeight, int alphaStride,
    uint8_t* destination, int destinationStride)
{
    const std::size_t plane = static_cast<std::size_t>(width) * height;
    for (int y = 0; y < height; ++y)
    {
        uint8_t* row = destination + static_cast<std::size_t>(y) * destinationStride;
        const int alphaY = alphaHeight > 0
            ? std::min(alphaHeight - 1, y * alphaHeight / height) : 0;
        for (int x = 0; x < width; ++x)
        {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            uint8_t* pixel = row + static_cast<std::size_t>(x) * 4;
            pixel[0] = ToByte(source[index]);
            pixel[1] = ToByte(channels > 1 ? source[plane + index] : source[index]);
            pixel[2] = ToByte(channels > 2 ? source[plane * 2 + index] : source[index]);
            if (alphaSource != nullptr)
            {
                const int alphaX = alphaWidth > 0
                    ? std::min(alphaWidth - 1, x * alphaWidth / width) : 0;
                pixel[3] = alphaSource[static_cast<std::size_t>(alphaY) * alphaStride +
                    static_cast<std::size_t>(alphaX) * 4 + 3];
            }
            else
            {
                pixel[3] = 255;
            }
        }
    }
}

class OrtBackend : public AiBackend
{
public:
    IvpStatus Run(const TileRequest& request, std::string& error) override;
    void Reset() override;
    uint32_t SupportedBackends() const override;
    void InputSize(const TileRequest& request, int& width, int& height) override;

private:
    SessionSlot* Acquire(const TileRequest& request, int32_t effectiveBackend,
        std::string& error, IvpStatus& status, bool& created);
    void Touch(std::size_t index);

    std::mutex lock_;
    std::list<SessionSlot> slots_;
    // Baked-in input size per weight path, kept apart from the session cache: the
    // answer does not depend on the provider, and the plan asks for it before a
    // session exists. Without it a provider this card refuses would be retried -
    // and fail - on every query, which is seconds of nothing.
    std::map<std::string, std::pair<int, int>> sizes_;
};

uint32_t OrtBackend::SupportedBackends() const
{
    // Only what the runtime can actually open: reporting a backend that has no
    // library or no provider behind it would make the model manifest advertise
    // models that fail on first use.
    std::string error;
    if (!EnsureRuntime(error))
        return 0;
    uint32_t mask = 1u << IVP_AI_BACKEND_CPU;
    if (DmlEntryPoint() != nullptr)
        mask |= 1u << IVP_AI_BACKEND_DML;
    return mask;
}

void OrtBackend::Reset()
{
    std::lock_guard<std::mutex> guard(lock_);
    slots_.clear();
}

void OrtBackend::InputSize(const TileRequest& request, int& width, int& height)
{
    width = 0;
    height = 0;
    if (request.weights.empty())
        return;
    {
        std::lock_guard<std::mutex> guard(lock_);
        const auto known = sizes_.find(request.weights);
        if (known != sizes_.end())
        {
            width = known->second.first;
            height = known->second.second;
            return;
        }
    }
    std::string error;
    if (!EnsureRuntime(error))
        return;
    int32_t effectiveBackend = IVP_AI_BACKEND_CPU;
    if (!ResolveBackend(request.backend, effectiveBackend, error))
        return;
    // fp16 lives on DirectML only; asking the CPU provider for a session would
    // build one whose key no run ever matches.
    if (request.precision == IVP_AI_PRECISION_FP16 &&
        effectiveBackend != IVP_AI_BACKEND_DML)
    {
        return;
    }

    // Reading the baked-in shape means loading the model, so this pays for a
    // session. Best effort by contract: every failure below leaves "unknown" and
    // the caller falls back to the manifest, because a geometry query must never
    // be the reason a run fails. On AUTO the CPU retry matters here: the shape is
    // the same whichever provider ends up running, and the DirectML session that
    // cannot be created on this card would otherwise throw the answer away.
    std::lock_guard<std::mutex> guard(lock_);
    IvpStatus status = IVP_STATUS_NOT_AVAILABLE;
    bool created = false;
    SessionSlot* slot = Acquire(request, effectiveBackend, error, status, created);
    if (slot == nullptr && request.backend == IVP_AI_BACKEND_AUTO)
    {
        error.clear();
        slot = Acquire(request, IVP_AI_BACKEND_CPU, error, status, created);
    }
    if (slot == nullptr)
        return;
    width = slot->fixedWidth;
    height = slot->fixedHeight;
    sizes_[request.weights] = std::make_pair(width, height);
}

SessionSlot* OrtBackend::Acquire(const TileRequest& request, int32_t effectiveBackend,
    std::string& error, IvpStatus& status, bool& created)
{
    status = IVP_STATUS_NOT_AVAILABLE;
    created = false;
    const std::size_t sessionLimit = BudgetedSessions(request);
    if (sessionLimit == 0)
    {
        error = "model needs more than the " + std::to_string(request.maxVramMb) +
            " MB budget this request allows";
        status = IVP_STATUS_OUT_OF_MEMORY;
        return nullptr;
    }

    const std::string key = BuildSessionKey(request, effectiveBackend);
    for (std::list<SessionSlot>::iterator it = slots_.begin(); it != slots_.end(); ++it)
    {
        if (it->key != key)
            continue;
        // Move to the front: the list is ordered by recency.
        slots_.splice(slots_.begin(), slots_, it);
        return &slots_.front();
    }

    SessionSlot slot;
    slot.key = key;
    try
    {
        Ort::SessionOptions options;
        // Leave the intra-op thread count to the runtime: the sandbox holds one
        // session and ORT's default already saturates the machine without
        // fighting the host's own worker threads.
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (effectiveBackend == IVP_AI_BACKEND_DML)
        {
            // Refused here rather than inside Ort::Session so the reason names the
            // provider instead of surfacing as a generic graph-load failure.
            if (!AppendDmlProvider(options, error))
            {
                status = IVP_STATUS_UNSUPPORTED;
                return nullptr;
            }
        }

#if defined(_WIN32)
        // Session paths are wide on Windows; the manifest stores UTF-8.
        const int length = MultiByteToWideChar(CP_UTF8, 0, request.weights.c_str(), -1,
            nullptr, 0);
        if (length <= 0)
        {
            error = "model path is not valid UTF-8";
            return nullptr;
        }
        std::wstring wide(static_cast<std::size_t>(length), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, request.weights.c_str(), -1, wide.data(), length);
        wide.resize(static_cast<std::size_t>(length) - 1);
        slot.session = std::make_unique<Ort::Session>(RuntimeEnv(), wide.c_str(), options);
#else
        slot.session = std::make_unique<Ort::Session>(RuntimeEnv(), request.weights.c_str(),
            options);
#endif
        Ort::AllocatorWithDefaultOptions allocator;
        slot.inputName = slot.session->GetInputNameAllocated(0, allocator).get();
        slot.outputName = slot.session->GetOutputNameAllocated(0, allocator).get();
        // What the exporter baked in, asked once so the tiling loop can derive
        // a halo that lands exactly on it. Dynamic axes arrive as -1 or as a
        // symbolic name and answer 0 here, i.e. "no constraint".
        const std::vector<std::int64_t> inputShape =
            slot.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (inputShape.size() == 4 && inputShape[2] > 0 && inputShape[3] > 0)
        {
            slot.fixedHeight = static_cast<int>(inputShape[2]);
            slot.fixedWidth = static_cast<int>(inputShape[3]);
        }
    }
    catch (const Ort::Exception& ex)
    {
        if (effectiveBackend == IVP_AI_BACKEND_DML)
        {
            // Split out because this is the failure the vendored 1.20.1 DirectML
            // build produces on a graph it cannot partition, and it arrives as
            // "Exception during initialization: " with nothing after the colon:
            // saying "failed to load model" would send the reader looking for a
            // corrupt weight instead of a runtime limit.
            error = std::string("DirectML rejected model '") + request.modelId + "': " +
                Detail(ex.what()) +
                " (the provider is installed; this graph is beyond what the runtime's "
                "DirectML build can partition)";
        }
        else
        {
            error = std::string("failed to load model '") + request.modelId + "': " +
                ex.what();
        }
        return nullptr;
    }

    slots_.push_front(std::move(slot));
    created = true;
    while (slots_.size() > sessionLimit)
        slots_.pop_back();
    return &slots_.front();
}

IvpStatus OrtBackend::Run(const TileRequest& request, std::string& error)
{
    if (request.in == nullptr || request.out == nullptr ||
        request.inWidth <= 0 || request.inHeight <= 0 ||
        request.outWidth <= 0 || request.outHeight <= 0)
    {
        error = "AI tile has no pixels";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    if (request.weights.empty())
    {
        error = "model has no weight file";
        return IVP_STATUS_NOT_AVAILABLE;
    }

    if (!EnsureRuntime(error))
        return IVP_STATUS_NOT_AVAILABLE;

    // Only what the runtime carries is honoured. Saying so is better than
    // silently running on the CPU after the user asked for the GPU, which would
    // look like a quality or performance regression with no explanation.
    int32_t effectiveBackend = IVP_AI_BACKEND_CPU;
    if (!ResolveBackend(request.backend, effectiveBackend, error))
        return IVP_STATUS_UNSUPPORTED;
    if (request.precision == IVP_AI_PRECISION_FP16 &&
        effectiveBackend != IVP_AI_BACKEND_DML)
    {
        error = "fp16 inference needs the DirectML provider; the CPU provider runs fp32";
        return IVP_STATUS_UNSUPPORTED;
    }
    if (request.precision != IVP_AI_PRECISION_AUTO &&
        request.precision != IVP_AI_PRECISION_FP32 &&
        request.precision != IVP_AI_PRECISION_FP16)
    {
        error = "unknown AI precision " + std::to_string(request.precision);
        return IVP_STATUS_INVALID_ARGUMENT;
    }

    std::lock_guard<std::mutex> guard(lock_);
    IvpStatus acquireStatus = IVP_STATUS_NOT_AVAILABLE;
    bool created = false;
    SessionSlot* slot = Acquire(request, effectiveBackend, error, acquireStatus, created);
    if (slot == nullptr && effectiveBackend == IVP_AI_BACKEND_DML &&
        request.backend == IVP_AI_BACKEND_AUTO)
    {
        // AUTO 的字面含义就是"用这个构建能跑的最快的 provider"，所以这里必须回落。
        // 显式指定 DML 时不回落:用户点名要 GPU,给他 CPU 结果是静默降级。
        // FP16 同样不回落:CPU provider 只有 fp32,悄悄改精度比报错更坏。
        if (request.precision == IVP_AI_PRECISION_FP16)
        {
            error += "; fp16 needs DirectML and cannot fall back to the cpu provider";
            return IVP_STATUS_UNSUPPORTED;
        }
        const std::string dmlError = error;
        std::string cpuError;
        effectiveBackend = IVP_AI_BACKEND_CPU;
        acquireStatus = IVP_STATUS_NOT_AVAILABLE;
        created = false;
        slot = Acquire(request, effectiveBackend, cpuError, acquireStatus, created);
        if (slot == nullptr)
        {
            error = dmlError + "; cpu fallback also failed: " + cpuError;
            return acquireStatus;
        }
        // Kept in `error` although the call succeeds: the plugin copies a non-empty
        // reason into last_error, so "this ran on the CPU although DirectML exists"
        // stays visible instead of being inferred from timings.
        error = "ran on cpu: " + dmlError;
    }
    if (slot == nullptr)
        return acquireStatus;

    const std::size_t inputPixels =
        static_cast<std::size_t>(request.inWidth) * static_cast<std::size_t>(request.inHeight);
    std::vector<float> inputValues(inputPixels * 3);
    RgbaToTensor(request.in, request.inWidth, request.inHeight, request.inStride,
        inputValues.data());

    const std::int64_t inputShape[4] = { 1, 3, request.inHeight, request.inWidth };

    // One full pass: build the input value, run, validate the output geometry and
    // write the pixels. Kept as a lambda because a warmup call runs the very same
    // pass an extra time - warming up with a different geometry would compile a
    // different kernel set and buy nothing.
    const auto runOnce = [&]() -> IvpStatus
    {
        try
        {
            Ort::MemoryInfo memory =
                Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input = Ort::Value::CreateTensor<float>(memory, inputValues.data(),
                inputValues.size(), inputShape, 4);

            const char* inputNames[1] = { slot->inputName.c_str() };
            const char* outputNames[1] = { slot->outputName.c_str() };
            std::vector<Ort::Value> outputs = slot->session->Run(Ort::RunOptions{ nullptr },
                inputNames, &input, 1, outputNames, 1);
            if (outputs.empty() || !outputs[0].IsTensor())
            {
                error = "model produced no tensor";
                return IVP_STATUS_BACKEND_ERROR;
            }

            const auto info = outputs[0].GetTensorTypeAndShapeInfo();
            const std::vector<std::int64_t> shape = info.GetShape();
            const std::size_t elementCount = info.GetElementCount();
            const std::int64_t channels64 = shape.size() == 4 ? shape[1] : 3;
            const int channels = static_cast<int>(std::max<std::int64_t>(1, channels64));

            // The model, not the caller, decides the output geometry. When it does
            // not match the tile the host asked for, the honest answer is an error:
            // cropping or stretching here would hide a scale mismatch between the
            // manifest and the weights.
            const std::size_t expected =
                static_cast<std::size_t>(request.outWidth) * request.outHeight * 3;
            if (elementCount < expected)
            {
                error = "model output is " +
                    std::to_string(shape.size() == 4 ? shape[3] : 0) + "x" +
                    std::to_string(shape.size() == 4 ? shape[2] : 0) + "x" +
                    std::to_string(channels) + ", expected " +
                    std::to_string(request.outWidth) + "x" +
                    std::to_string(request.outHeight) + "x3";
                return IVP_STATUS_BACKEND_ERROR;
            }

            TensorToRgba(outputs[0].GetTensorData<float>(), channels, request.outWidth,
                request.outHeight, request.in, request.inWidth, request.inHeight,
                request.inStride, request.out, request.outStride);
        }
        catch (const Ort::Exception& ex)
        {
            error = std::string("inference failed: ") + ex.what();
            // A failed run usually means the graph and the tile disagree; dropping
            // the session makes the next call rebuild rather than repeat it.
            slots_.clear();
            return IVP_STATUS_BACKEND_ERROR;
        }
        return IVP_STATUS_OK;
    };

    // The first pass after a session is built pays for graph compilation, and it
    // is the caller's tile when nobody warmed the session up. `warmup` says "pay
    // it here, on a pass whose result is thrown away": the pixels are written
    // twice and stay identical, only the timing moves.
    const int passes = (created && request.warmup != 0) ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass)
    {
        const IvpStatus status = runOnce();
        if (status != IVP_STATUS_OK)
            return status;
    }

    return IVP_STATUS_OK;
}

} // namespace

std::unique_ptr<AiBackend> CreateAiBackend()
{
    return std::make_unique<OrtBackend>();
}

} // namespace ImageAI

#endif // IMAGEAI_WITH_ORT
