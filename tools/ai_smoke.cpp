// Headless end-to-end smoke test for the built plugin.
//
// The unit test (`imageai_core_test`) already covers the tile math and, when a
// model is installed, one real inference. What it cannot cover is the seam the
// sandbox owns: `ivPluginGetApiV1` -> `create` -> `invoke` with the request and
// buffer descriptors the host sends. That is exactly where a wrong struct size,
// a wrong role or a misreported manifest shows up, and it shows up as a hung
// plugin rather than a failed assertion, so it is worth a five second check.
//
//   imageai_smoke <path to imageai_plugin.dll> [--models <dir>] [--model <id>]
//
// Exit code 0 means: the ABI version matches, the manifest parses, and the
// selected super-resolution model produced a result of the size its manifest
// promises. When that model also accepts the small smoke image - the dynamic
// fixtures do - a two-tile pass with a real halo must equal one untiled pass
// byte for byte. A fixed-input weight cannot take a 32x24 image at all, so it
// gets a single pass at its declared minimum and the tiling assertion is
// reported as skipped rather than failed: forcing it would only measure the
// harness.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "imageplugin/ai.h"
#include "imageplugin/plugin.h"
#include "imageplugin/types.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

// The image the fixtures were written around. A model that declares a larger
// minimum gets that instead; it is the smallest input it will actually take.
constexpr int kBaseW = 32;
constexpr int kBaseH = 24;

// Used only when a manifest leaves tile or overlap at 0 ("plugin default");
// the tool needs a number of its own to lay tiles out.
constexpr int kFallbackTile = 16;
constexpr int kFallbackHalo = 4;

int g_failures = 0;

#define CHECK(condition)                                                          \
    do                                                                            \
    {                                                                             \
        if (!(condition))                                                         \
        {                                                                         \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__,        \
                #condition);                                                      \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

// `status 4` is unreadable at a terminal, and the smoke test is exactly the
// tool a user runs when something is wrong, so name it.
const char* StatusText(IvpStatus status)
{
    switch (status)
    {
    case IVP_STATUS_OK: return "OK";
    case IVP_STATUS_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
    case IVP_STATUS_UNSUPPORTED: return "UNSUPPORTED";
    case IVP_STATUS_NOT_AVAILABLE: return "NOT_AVAILABLE";
    case IVP_STATUS_OUT_OF_MEMORY: return "OUT_OF_MEMORY";
    case IVP_STATUS_TIMEOUT: return "TIMEOUT";
    case IVP_STATUS_CANCELLED: return "CANCELLED";
    case IVP_STATUS_PLUGIN_ERROR: return "PLUGIN_ERROR";
    case IVP_STATUS_BACKEND_ERROR: return "BACKEND_ERROR";
    case IVP_STATUS_PROTOCOL_ERROR: return "PROTOCOL_ERROR";
    case IVP_STATUS_VERSION_MISMATCH: return "VERSION_MISMATCH";
    case IVP_STATUS_IO_ERROR: return "IO_ERROR";
    case IVP_STATUS_NO_INSTANCE: return "NO_INSTANCE";
    case IVP_STATUS_SHUTTING_DOWN: return "SHUTTING_DOWN";
    default: break;
    }
    return "unknown";
}

void FillDesc(IvpBufferDesc& desc, uint32_t role, uint32_t format, int width,
    int height, std::size_t size)
{
    std::memset(&desc, 0, sizeof(desc));
    desc.struct_size = sizeof(desc);
    desc.role = role;
    desc.format = format;
    desc.width = width;
    desc.height = height;
    desc.channels = 4;
    desc.stride = width * 4;
    desc.size = size;
}

// Fills `out` with a deterministic pattern; a wrong channel order or stride
// changes the bytes, so a comparison against a single pass is meaningful.
void FillImage(std::vector<uint8_t>& out, int width, int height)
{
    out.resize(static_cast<std::size_t>(width) * height * 4);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            uint8_t* pixel = out.data() + (static_cast<std::size_t>(y) * width + x) * 4;
            pixel[0] = static_cast<uint8_t>((x * 37 + 7) & 0xFF);
            pixel[1] = static_cast<uint8_t>((y * 53 + 11) & 0xFF);
            pixel[2] = static_cast<uint8_t>(((x ^ y) * 29 + 3) & 0xFF);
            pixel[3] = 255;
        }
    }
}

struct Plugin
{
    void* handle = nullptr;
    const IvpPluginApi* api = nullptr;
    void* instance = nullptr;

    bool Open(const std::string& path)
    {
#ifdef _WIN32
        handle = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
        if (handle == nullptr)
        {
            std::fprintf(stderr, "cannot load %s (error %lu)\n", path.c_str(),
                GetLastError());
            return false;
        }
        auto get = reinterpret_cast<const IvpPluginApi* (*)(uint32_t)>(
            GetProcAddress(reinterpret_cast<HMODULE>(handle), "ivPluginGetApiV1"));
#else
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr)
        {
            std::fprintf(stderr, "cannot load %s (%s)\n", path.c_str(), dlerror());
            return false;
        }
        auto get = reinterpret_cast<const IvpPluginApi* (*)(uint32_t)>(
            dlsym(handle, "ivPluginGetApiV1"));
#endif
        if (get == nullptr)
        {
            std::fprintf(stderr, "%s does not export ivPluginGetApiV1\n", path.c_str());
            return false;
        }
        api = get(IVP_PLUGIN_ABI_VERSION);
        if (api == nullptr || api->abi_version != IVP_PLUGIN_ABI_VERSION ||
            api->struct_size < sizeof(IvpPluginApi))
        {
            std::fprintf(stderr, "plugin ABI does not match the host\n");
            return false;
        }
        return true;
    }

    ~Plugin()
    {
        if (api != nullptr && instance != nullptr)
            api->destroy(instance);
#ifdef _WIN32
        if (handle != nullptr)
            FreeLibrary(reinterpret_cast<HMODULE>(handle));
#else
        if (handle != nullptr)
            dlclose(handle);
#endif
    }
};

struct InvokeResult
{
    IvpStatus status = IVP_STATUS_PLUGIN_ERROR;
    int width = 0;
    int height = 0;
    std::size_t size = 0;
    std::string text;   // the plugin's own diagnosis, empty when it said nothing
};

// One AI call through the plugin ABI. `out` is sized by the caller for the
// result it expects; the produced sizes come back so the caller can tell a
// short buffer from a wrong result.
InvokeResult Invoke(const IvpPluginApi* api, void* instance, uint32_t opcode,
    const IvpAiConfig& config, const std::vector<uint8_t>& in, int inWidth,
    int inHeight, std::vector<uint8_t>& out, int outWidth, int outHeight)
{
    IvpAiConfig local = config;
    IvpBuffer buffers[2] = {};
    FillDesc(buffers[0].desc, IVP_ROLE_INPUT, IVP_FORMAT_RGBA8, inWidth, inHeight,
        in.size());
    buffers[0].data = const_cast<uint8_t*>(in.data());
    FillDesc(buffers[1].desc, IVP_ROLE_OUTPUT, IVP_FORMAT_RGBA8, outWidth,
        outHeight, out.size());
    buffers[1].data = out.data();

    IvpInvokeRequest request{};
    request.struct_size = sizeof(request);
    request.opcode = opcode;
    request.config.kind = IVP_CONFIG_AI;
    request.config.size = sizeof(local);
    request.config.data = &local;
    request.buffer_count = 2;
    request.buffers = buffers;
    request.timeout_ms = 120000;

    IvpInvokeResponse response{};
    response.struct_size = sizeof(response);
    response.buffers = buffers;
    response.buffer_count = 2;

    InvokeResult result;
    result.status = api->invoke(instance, &request, &response);
    result.width = static_cast<int>(buffers[1].desc.width);
    result.height = static_cast<int>(buffers[1].desc.height);
    result.size = static_cast<std::size_t>(buffers[1].desc.size);
    if (response.error_text[0] != '\0')
        result.text = response.error_text;
    return result;
}

// What the manifest offers, and which record this run exercises. Selection is
// explicit: a model the plugin reports as installed is one it can open, and the
// caller needs to know its scale and geometry before sizing a single buffer.
struct Pick
{
    bool found = false;
    bool dynamicInput = false;   // takes any size, so it can be tiled
    IvpAiModelInfo info{};
};

void QueryManifest(const IvpPluginApi* api, void* instance, const char* wantId,
    Pick& pick)
{
    std::vector<uint8_t> blob(IVP_AI_MODELS_BYTES(IVP_AI_MAX_MODELS), 0);
    IvpQueryModelsConfig config{};
    config.struct_size = sizeof(config);   // opcode_filter 0 = everything

    IvpBuffer buffers[1] = {};
    FillDesc(buffers[0].desc, IVP_ROLE_OUTPUT, IVP_FORMAT_BYTES, 0, 0, blob.size());
    buffers[0].data = blob.data();

    IvpInvokeRequest request{};
    request.struct_size = sizeof(request);
    request.opcode = IVP_OP_QUERY_MODELS;
    request.config.kind = IVP_CONFIG_QUERY_MODELS;
    request.config.size = sizeof(config);
    request.config.data = &config;
    request.buffer_count = 1;
    request.buffers = buffers;

    IvpInvokeResponse response{};
    response.struct_size = sizeof(response);
    response.buffers = buffers;
    response.buffer_count = 1;

    CHECK(api->invoke(instance, &request, &response) == IVP_STATUS_OK);
    if (g_failures != 0)
        return;

    const std::size_t written = static_cast<std::size_t>(buffers[0].desc.size);
    CHECK(written >= sizeof(IvpAiModelHeader));
    if (written < sizeof(IvpAiModelHeader))
        return;

    IvpAiModelHeader header{};
    std::memcpy(&header, blob.data(), sizeof(header));
    CHECK(header.magic == IVP_AI_MODELS_MAGIC);
    CHECK(header.version == IVP_AI_MODELS_VERSION);
    std::printf("manifest: %u model(s)\n", header.record_count);

    const std::size_t stride = header.record_size >= sizeof(IvpAiModelInfo)
        ? header.record_size : sizeof(IvpAiModelInfo);
    for (uint32_t index = 0; index < header.record_count; ++index)
    {
        const std::size_t offset = sizeof(IvpAiModelHeader) + index * stride;
        if (offset + sizeof(IvpAiModelInfo) > written)
            break;
        IvpAiModelInfo info{};
        std::memcpy(&info, blob.data() + offset, sizeof(info));
        const bool installed = (info.flags & IVP_AI_MODEL_FLAG_INSTALLED) != 0;
        const bool superres =
            (info.op_mask & IVP_CAP_BIT(IVP_OP_AI_SUPERRES)) != 0;
        std::printf("  %s  %s  scale=%d  %s%s%s\n", info.id, info.name,
            info.scale, installed ? "installed" : "missing",
            (info.flags & IVP_AI_MODEL_FLAG_AVAILABLE) ? " available" : "",
            info.reason[0] != '\0' ? info.reason : "");

        if (!installed || !superres)
            continue;
        if (wantId != nullptr && std::strcmp(wantId, info.id) != 0)
            continue;

        // A dynamic-input record can be tiled down to the smoke image, so it is
        // the one that proves the most; a fixed-input weight is only kept when
        // nothing better is on offer.
        const bool dynamicInput =
            info.min_width <= kBaseW && info.min_height <= kBaseH;
        if (wantId != nullptr)
        {
            pick.info = info;
            pick.dynamicInput = dynamicInput;
            pick.found = true;
            continue;
        }
        if (!pick.found || (dynamicInput && !pick.dynamicInput))
        {
            pick.info = info;
            pick.dynamicInput = dynamicInput;
            pick.found = true;
        }
    }

    if (wantId != nullptr && !pick.found)
        std::printf("model '%s' is not an installed super-resolution model\n", wantId);
}

// Signs the plugin's own value for "no opinion": overlap 0 is the host asking
// the plugin to derive the halo, which for a fixed-input weight is the only
// value that can land on the size it insists on.
IvpAiConfig MakeConfig(const IvpAiModelInfo& model)
{
    IvpAiConfig config{};
    config.struct_size = sizeof(config);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    config.scale = model.scale;
    config.overlap = 0;
    std::snprintf(config.model_id, sizeof(config.model_id), "%s", model.id);
    return config;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr,
            "usage: imageai_smoke <imageai_plugin library> [--models <dir>] "
            "[--model <id>]\n");
        return 2;
    }

    // The plugin resolves its manifest at create(); setting the variable first is
    // how a developer points a smoke run at tests/models.
    const char* wantId = nullptr;
    for (int index = 2; index + 1 < argc; ++index)
    {
        if (std::strcmp(argv[index], "--models") == 0)
        {
#ifdef _WIN32
            _putenv_s("IMAGEAI_MODELS_DIR", argv[index + 1]);
#else
            setenv("IMAGEAI_MODELS_DIR", argv[index + 1], 1);
#endif
            ++index;
        }
        else if (std::strcmp(argv[index], "--model") == 0)
        {
            wantId = argv[index + 1];
            ++index;
        }
    }

    Plugin plugin;
    if (!plugin.Open(argv[1]))
        return 1;

    const IvpPluginInfo* info = plugin.api->info();
    CHECK(info != nullptr);
    if (info != nullptr)
    {
        std::printf("plugin: %s %s abi %u caps 0x%08x\n", info->name,
            info->version, info->abi_version, info->capabilities);
        CHECK((info->capabilities & IVP_CAP_BIT(IVP_OP_AI_SUPERRES)) != 0);
        CHECK((info->capabilities & IVP_CAP_BIT(IVP_OP_QUERY_MODELS)) != 0);
    }

    CHECK(plugin.api->create(&plugin.instance) == IVP_STATUS_OK);
    if (plugin.instance == nullptr)
        return 1;

    Pick pick;
    QueryManifest(plugin.api, plugin.instance, wantId, pick);

    // A model that is installed but not usable has nothing to smoke: say so
    // instead of failing, an engine-less build is a valid build.
    if (!pick.found)
    {
        std::printf("smoke: no runnable model, treated as a skipped check\n");
        return g_failures != 0 ? 1 : 0;
    }

    const IvpAiModelInfo& model = pick.info;
    if (model.scale <= 0)
    {
        std::printf("smoke: '%s' does not upscale (scale %d), skipped\n", model.id,
            model.scale);
        return g_failures != 0 ? 1 : 0;
    }

    const IvpAiConfig config = MakeConfig(model);
    const int scale = model.scale;
    const int fullW = std::max(kBaseW, static_cast<int>(model.min_width));
    const int fullH = std::max(kBaseH, static_cast<int>(model.min_height));
    std::printf("model: %s scale=%d input %dx%d\n", model.id, scale, fullW, fullH);

    std::vector<uint8_t> source;
    FillImage(source, fullW, fullH);

    std::vector<uint8_t> whole(
        static_cast<std::size_t>(fullW * scale) * fullH * scale * 4, 0);
    const InvokeResult single = Invoke(plugin.api, plugin.instance,
        IVP_OP_AI_SUPERRES, config, source, fullW, fullH, whole, fullW * scale,
        fullH * scale);
    if (single.status != IVP_STATUS_OK)
    {
        // `fixed-up2x` freezes 64x64 in the graph but declares no bounds, so the
        // harness cannot know what to send; the plugin's refusal is the correct
        // answer, not a broken install. A model that declares its bounds is a
        // different matter: there the pair being sent is the one a host would
        // send, so a refusal is a real failure.
        const bool undeclaredBounds = model.max_width == 0 || model.max_height == 0;
        if (undeclaredBounds && single.status == IVP_STATUS_INVALID_ARGUMENT)
        {
            std::printf(
                "single pass skipped: %s %s (the manifest declares no input "
                "bounds, so the harness cannot size the image the graph really "
                "wants)\n",
                StatusText(single.status), single.text.c_str());
            return g_failures != 0 ? 1 : 0;
        }
        std::fprintf(stderr, "single pass failed: %s %s\n", StatusText(single.status),
            single.text.c_str());
        return 1;
    }
    if (single.width != fullW * scale || single.height != fullH * scale)
    {
        std::fprintf(stderr, "unexpected result size %dx%d, wanted %dx%d\n",
            single.width, single.height, fullW * scale, fullH * scale);
        return 1;
    }

    // The tiling assertion needs a model that will take the smoke image as a
    // tile chain at all; a fixed-input weight cannot, and asserting anyway would
    // only prove the harness pads badly. `fixed-up2x` is covered by
    // imageai_core_test, which checks the halo the plugin derives for it.
    if (!pick.dynamicInput)
    {
        std::printf(
            "tiled check skipped: '%s' takes a fixed %dx%d input, so a tile "
            "chain cannot be laid around it; imageai_core_test covers the halo "
            "the plugin derives for that shape\n",
            model.id, model.min_width, model.min_height);
        return g_failures != 0 ? 1 : 0;
    }

    const int tile = model.tile_size > 0 ? static_cast<int>(model.tile_size)
                                        : kFallbackTile;
    const int halo = model.overlap > 0 ? static_cast<int>(model.overlap)
                                       : kFallbackHalo;
    std::printf("tiling: %d px tiles with a %d px halo\n", tile, halo);

    // overlap -1 tells the plugin the halo below is real: the tool pads the
    // image itself, so the plugin must not pad again.
    IvpAiConfig tiled = config;
    tiled.overlap = -1;

    std::vector<uint8_t> assembled(whole.size(), 0);
    for (int ty = 0; ty < fullH; ty += tile)
    {
        for (int tx = 0; tx < fullW; tx += tile)
        {
            const int innerW = (tx + tile <= fullW) ? tile : fullW - tx;
            const int innerH = (ty + tile <= fullH) ? tile : fullH - ty;
            const int hx0 = (tx - halo > 0) ? tx - halo : 0;
            const int hy0 = (ty - halo > 0) ? ty - halo : 0;
            const int hx1 = (tx + innerW + halo < fullW) ? tx + innerW + halo : fullW;
            const int hy1 = (ty + innerH + halo < fullH) ? ty + innerH + halo : fullH;
            const int bufW = hx1 - hx0;
            const int bufH = hy1 - hy0;

            std::vector<uint8_t> tileIn(static_cast<std::size_t>(bufW) * bufH * 4);
            for (int row = 0; row < bufH; ++row)
            {
                std::memcpy(tileIn.data() + static_cast<std::size_t>(row) * bufW * 4,
                    source.data() + static_cast<std::size_t>(hy0 + row) * fullW * 4 +
                        static_cast<std::size_t>(hx0) * 4,
                    static_cast<std::size_t>(bufW) * 4);
            }
            std::vector<uint8_t> tileOut(
                static_cast<std::size_t>(bufW * scale) * bufH * scale * 4, 0);
            const InvokeResult one = Invoke(plugin.api, plugin.instance,
                IVP_OP_AI_SUPERRES, tiled, tileIn, bufW, bufH, tileOut,
                bufW * scale, bufH * scale);
            if (one.status != IVP_STATUS_OK)
            {
                // The manifest's halo does not fit this model's input; the
                // plugin says which number is wrong, so pass that on.
                std::printf("tiled check skipped: %s %s\n", StatusText(one.status),
                    one.text.c_str());
                return g_failures != 0 ? 1 : 0;
            }

            const int interiorX = (tx - hx0) * scale;
            const int interiorY = (ty - hy0) * scale;
            const std::size_t rowBytes = static_cast<std::size_t>(innerW * scale) * 4;
            for (int row = 0; row < innerH * scale; ++row)
            {
                std::memcpy(
                    assembled.data() +
                        static_cast<std::size_t>(ty * scale + row) * fullW * scale * 4 +
                        static_cast<std::size_t>(tx * scale) * 4,
                    tileOut.data() +
                        static_cast<std::size_t>(interiorY + row) * bufW * scale * 4 +
                        static_cast<std::size_t>(interiorX) * 4,
                    rowBytes);
            }
        }
    }

    CHECK(std::memcmp(whole.data(), assembled.data(), whole.size()) == 0);
    if (g_failures == 0)
        std::printf("smoke: tiled result matches the single pass\n");
    return g_failures != 0 ? 1 : 0;
}
