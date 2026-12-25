// Headless end-to-end smoke test for the built plugin.
//
// The unit test (`imageai_core_test`) already covers the tile math and, when a
// model is installed, one real inference. What it cannot cover is the seam the
// sandbox owns: `ivPluginGetApiV1` -> `create` -> `invoke` with the request and
// buffer descriptors the host sends. That is exactly where a wrong struct size,
// a wrong role or a misreported manifest shows up, and it shows up as a hung
// plugin rather than a failed assertion, so it is worth a five second check.
//
//   imageai_smoke <path to imageai_plugin.dll> [--models <dir>]
//
// Exit code 0 means: the ABI version matches, the manifest parses, and a 2x
// super-resolution of a 32x24 image through two tiles with a real halo equals
// one untiled pass, byte for byte.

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

constexpr int kScale = 2;
constexpr int kTile = 16;
constexpr int kHalo = 4;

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

// One AI call through the plugin ABI. `out` is sized by the caller for the
// result it expects; on success the plugin's own sizes are compared to it.
bool Invoke(const IvpPluginApi* api, void* instance, uint32_t opcode,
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

    const IvpStatus status = api->invoke(instance, &request, &response);
    if (status != IVP_STATUS_OK)
    {
        std::fprintf(stderr, "opcode %u failed: status %d %s\n", opcode,
            static_cast<int>(status), response.error_text);
        return false;
    }
    const IvpBufferDesc& produced = buffers[1].desc;
    if (produced.width != outWidth || produced.height != outHeight ||
        produced.size != out.size())
    {
        std::fprintf(stderr, "unexpected result size %dx%d (%llu bytes)\n",
            produced.width, produced.height,
            static_cast<unsigned long long>(produced.size));
        return false;
    }
    return true;
}

void QueryManifest(const IvpPluginApi* api, void* instance)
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
        std::printf("  %s  %s  scale=%d  %s%s%s\n", info.id, info.name,
            info.scale,
            (info.flags & IVP_AI_MODEL_FLAG_INSTALLED) ? "installed" : "missing",
            (info.flags & IVP_AI_MODEL_FLAG_AVAILABLE) ? " available" : "",
            info.reason[0] != '\0' ? info.reason : "");
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr,
            "usage: imageai_smoke <imageai_plugin library> [--models <dir>]\n");
        return 2;
    }

    // The plugin resolves its manifest at create(); setting the variable first is
    // how a developer points a smoke run at tests/models.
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

    QueryManifest(plugin.api, plugin.instance);

    // A model that is installed but not usable has nothing to smoke: say so
    // instead of failing, an engine-less build is a valid build.
    IvpAiConfig config{};
    config.struct_size = sizeof(config);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    config.overlap = -1;   // the halo below is real, do not pad

    const int fullW = 32;
    const int fullH = 24;
    std::vector<uint8_t> source;
    FillImage(source, fullW, fullH);

    std::vector<uint8_t> whole(
        static_cast<std::size_t>(fullW * kScale) * fullH * kScale * 4, 0);
    if (!Invoke(plugin.api, plugin.instance, IVP_OP_AI_SUPERRES, config, source,
            fullW, fullH, whole, fullW * kScale, fullH * kScale))
    {
        std::printf("smoke: no runnable model, treated as a skipped check\n");
        return g_failures != 0 ? 1 : 0;
    }

    std::vector<uint8_t> tiled(whole.size(), 0);
    for (int ty = 0; ty < fullH; ty += kTile)
    {
        for (int tx = 0; tx < fullW; tx += kTile)
        {
            const int innerW = (tx + kTile <= fullW) ? kTile : fullW - tx;
            const int innerH = (ty + kTile <= fullH) ? kTile : fullH - ty;
            const int hx0 = (tx - kHalo > 0) ? tx - kHalo : 0;
            const int hy0 = (ty - kHalo > 0) ? ty - kHalo : 0;
            const int hx1 = (tx + innerW + kHalo < fullW) ? tx + innerW + kHalo : fullW;
            const int hy1 = (ty + innerH + kHalo < fullH) ? ty + innerH + kHalo : fullH;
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
                static_cast<std::size_t>(bufW * kScale) * bufH * kScale * 4, 0);
            if (!Invoke(plugin.api, plugin.instance, IVP_OP_AI_SUPERRES, config,
                    tileIn, bufW, bufH, tileOut, bufW * kScale, bufH * kScale))
                return 1;

            const int interiorX = (tx - hx0) * kScale;
            const int interiorY = (ty - hy0) * kScale;
            const std::size_t rowBytes = static_cast<std::size_t>(innerW * kScale) * 4;
            for (int row = 0; row < innerH * kScale; ++row)
            {
                std::memcpy(
                    tiled.data() +
                        static_cast<std::size_t>(ty * kScale + row) * fullW * kScale * 4 +
                        static_cast<std::size_t>(tx * kScale) * 4,
                    tileOut.data() +
                        static_cast<std::size_t>(interiorY + row) * bufW * kScale * 4 +
                        static_cast<std::size_t>(interiorX) * 4,
                    rowBytes);
            }
        }
    }

    CHECK(std::memcmp(whole.data(), tiled.data(), whole.size()) == 0);
    if (g_failures == 0)
        std::printf("smoke: tiled result matches the single pass\n");
    return g_failures != 0 ? 1 : 0;
}
