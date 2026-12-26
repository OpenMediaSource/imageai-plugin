// Headless tests for the plugin core: manifest parsing and serialization, the
// tile padding/crop math and the perf snapshot.
//
// No sandbox, no GPU and no inference engine are involved on purpose: the parts
// that are easy to get wrong (a half-written manifest record, a crop offset that
// drifts by the padding, a min/max that disagrees with the sample it came from)
// are exactly the parts that must be checked without one.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ai_backend.h"
#include "ai_ops.h"
#include "imageplugin/ai.h"
#include "imageplugin/perf.h"
#include "model_registry.h"
#include "perf_registry.h"
#include "plugin_paths.h"

namespace {

namespace fs = std::filesystem;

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

// Nearest-neighbour stand-in for a real engine: enough to prove the padding and
// cropping put every output pixel back on the source pixel it came from.
class NearestBackend final : public ImageAI::AiBackend
{
public:
    IvpStatus Run(const ImageAI::TileRequest& request, std::string& error) override
    {
        if (request.in == nullptr || request.out == nullptr || request.scale < 1)
        {
            error = "bad tile";
            return IVP_STATUS_INVALID_ARGUMENT;
        }
        for (int y = 0; y < request.outHeight; ++y)
        {
            const int sourceY = y / request.scale;
            for (int x = 0; x < request.outWidth; ++x)
            {
                const int sourceX = x / request.scale;
                const uint8_t* source = request.in +
                    static_cast<std::size_t>(sourceY) * request.inStride +
                    static_cast<std::size_t>(sourceX) * 4;
                uint8_t* destination = request.out +
                    static_cast<std::size_t>(y) * request.outStride +
                    static_cast<std::size_t>(x) * 4;
                std::memcpy(destination, source, 4);
            }
        }
        return IVP_STATUS_OK;
    }

    void Reset() override {}

    uint32_t SupportedBackends() const override { return 1u << IVP_AI_BACKEND_CPU; }
};

fs::path MakeFixture(bool withWeights)
{
    const fs::path dir = fs::temp_directory_path() / "imageai-core-test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir / "weights", ec);

    std::ofstream conf(dir / "models.conf");
    conf << "# test fixture\n"
            "[real-esrgan-x4]\n"
            "name = Real-ESRGAN x4plus\n"
            "version = 1.0.0\n"
            "ops = superres\n"
            "backends = dml,cpu\n"
            "scale = 4\n"
            "tile = 128\n"
            "overlap = 16\n"
            "vram_mb = 512\n"
            "weights = weights/rr.onnx\n"
            "license = BSD-3-Clause\n"
            "sha256 = 0123456789abcdef\n";
    conf.close();

    if (withWeights)
    {
        std::ofstream weights(dir / "weights" / "rr.onnx", std::ios::binary);
        const char payload[4096] = {};
        weights.write(payload, sizeof(payload));
    }
    return dir;
}

void TestRegistryParsing()
{
    const fs::path dir = MakeFixture(true);
    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(dir.u8string(), error));
    CHECK(error.empty());
    CHECK(registry.All().size() == 1);

    const ImageAI::ModelSpec* model = registry.Find("real-esrgan-x4");
    CHECK(model != nullptr);
    if (model != nullptr)
    {
        CHECK(model->installed);
        CHECK(model->scale == 4);
        CHECK(model->overlap == 16);
        CHECK(model->tileSize == 128);
        CHECK(model->weightBytes == 4096);
        CHECK(model->vramBytes == 512ull * 1024ull * 1024ull);
        CHECK((model->opMask & IVP_CAP_AI_SUPERRES) != 0);
        CHECK((model->opMask & IVP_CAP_AI_DENOISE) == 0);
        CHECK((model->backendMask & (1u << IVP_AI_BACKEND_DML)) != 0);
        CHECK((model->backendMask & (1u << IVP_AI_BACKEND_CPU)) != 0);
        CHECK(model->license == "BSD-3-Clause");
    }
    CHECK(registry.FindForOp(IVP_OP_AI_SUPERRES) == model);
    CHECK(registry.FindForOp(IVP_OP_AI_DENOISE) == nullptr);
    CHECK(registry.Find("nope") == nullptr);
}

void TestMissingWeights()
{
    const fs::path dir = MakeFixture(false);
    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(dir.u8string(), error));
    const ImageAI::ModelSpec* model = registry.Find("real-esrgan-x4");
    CHECK(model != nullptr);
    if (model != nullptr)
    {
        CHECK(!model->installed);
        CHECK(!model->reason.empty());
    }
}

void TestManifestSerialization()
{
    const fs::path dir = MakeFixture(true);
    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(dir.u8string(), error));

    std::vector<uint8_t> blob(IVP_AI_MODELS_BYTES(4), 0);

    // No engine and unavailable models hidden: a header-only manifest.
    std::size_t written = registry.Serialize(blob.data(), blob.size(), 0, false,
        IVP_CAP_AI_SUPERRES, 0);
    CHECK(written == sizeof(IvpAiModelHeader));
    const IvpAiModelHeader* header =
        reinterpret_cast<const IvpAiModelHeader*>(blob.data());
    CHECK(header->magic == IVP_AI_MODELS_MAGIC);
    CHECK(header->version == IVP_AI_MODELS_VERSION);
    CHECK(header->record_size == sizeof(IvpAiModelInfo));
    CHECK(header->record_count == 0);

    // Same, but reporting why: installed yet not runnable.
    written = registry.Serialize(blob.data(), blob.size(), 0, true,
        IVP_CAP_AI_SUPERRES, 0);
    CHECK(written == sizeof(IvpAiModelHeader) + sizeof(IvpAiModelInfo));
    header = reinterpret_cast<const IvpAiModelHeader*>(blob.data());
    CHECK(header->record_count == 1);
    const IvpAiModelInfo* info = reinterpret_cast<const IvpAiModelInfo*>(
        blob.data() + sizeof(IvpAiModelHeader));
    CHECK((info->flags & IVP_AI_MODEL_FLAG_INSTALLED) != 0);
    CHECK((info->flags & IVP_AI_MODEL_FLAG_AVAILABLE) == 0);
    CHECK(std::strcmp(info->reason, "no supported inference backend in this build") == 0);
    CHECK(std::strcmp(info->id, "real-esrgan-x4") == 0);

    // CPU engine present: now it is callable and the reason is cleared.
    written = registry.Serialize(blob.data(), blob.size(), 0, false,
        IVP_CAP_AI_SUPERRES, 1u << IVP_AI_BACKEND_CPU);
    CHECK(written == sizeof(IvpAiModelHeader) + sizeof(IvpAiModelInfo));
    header = reinterpret_cast<const IvpAiModelHeader*>(blob.data());
    CHECK(header->record_count == 1);
    info = reinterpret_cast<const IvpAiModelInfo*>(
        blob.data() + sizeof(IvpAiModelHeader));
    CHECK((info->flags & IVP_AI_MODEL_FLAG_AVAILABLE) != 0);
    CHECK(info->reason[0] == '\0');

    // A buffer that fits the header but not one more record yields the header
    // only: a truncated record must never be emitted.
    std::vector<uint8_t> tiny(sizeof(IvpAiModelHeader) + sizeof(IvpAiModelInfo) - 1, 0);
    written = registry.Serialize(tiny.data(), tiny.size(), 0, true,
        IVP_CAP_AI_SUPERRES, 1u << IVP_AI_BACKEND_CPU);
    CHECK(written == sizeof(IvpAiModelHeader));

    // An opcode filter that matches nothing still yields a valid header.
    written = registry.Serialize(blob.data(), blob.size(), IVP_OP_AI_DENOISE, true,
        IVP_CAP_AI_SUPERRES, 1u << IVP_AI_BACKEND_CPU);
    header = reinterpret_cast<const IvpAiModelHeader*>(blob.data());
    CHECK(header->record_count == 0);
}

void TestConfigValidation()
{
    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;

    IvpConfigBlob blob{ IVP_CONFIG_AI, sizeof(IvpAiConfig), &config };
    IvpAiConfig parsed{};
    std::string error;
    CHECK(ImageAI::ParseAiConfig(blob, parsed, error) == IVP_STATUS_OK);

    config.enabled = 0;
    CHECK(ImageAI::ParseAiConfig(blob, parsed, error) == IVP_STATUS_INVALID_ARGUMENT);
    config.enabled = 1;

    blob.kind = IVP_CONFIG_SCALE;
    CHECK(ImageAI::ParseAiConfig(blob, parsed, error) == IVP_STATUS_INVALID_ARGUMENT);
    blob.kind = IVP_CONFIG_AI;

    blob.size = sizeof(IvpAiConfig) - 1;
    CHECK(ImageAI::ParseAiConfig(blob, parsed, error) == IVP_STATUS_INVALID_ARGUMENT);
}

void TestTilePaddingAndCrop()
{
    NearestBackend backend;
    ImageAI::ModelSpec model;
    model.id = "fixture";
    model.scale = 2;
    model.overlap = 1;

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.scale = 2;
    config.overlap = 1;

    const uint8_t input[16] = {
        10, 20, 30, 255,
        40, 50, 60, 255,
        70, 80, 90, 255,
        100, 110, 120, 255,
    };
    uint8_t output[64] = {};

    std::string error;
    const IvpStatus status = ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, model,
        backend, input, 2, 2, 8, output, 16, error);
    CHECK(status == IVP_STATUS_OK);
    CHECK(error.empty());

    // Each source pixel must become exactly its own 2x2 block: if the crop
    // offset were off by the padding, the whole grid would shift.
    for (int y = 0; y < 4; ++y)
    {
        for (int x = 0; x < 4; ++x)
        {
            const int sourceIndex = ((y / 2) * 2 + (x / 2)) * 4;
            const int targetIndex = y * 16 + x * 4;
            CHECK(output[targetIndex + 0] == input[sourceIndex + 0]);
            CHECK(output[targetIndex + 1] == input[sourceIndex + 1]);
            CHECK(output[targetIndex + 2] == input[sourceIndex + 2]);
            CHECK(output[targetIndex + 3] == input[sourceIndex + 3]);
        }
    }

    // Overlap is clamped to leave interior pixels on a 3x3 tile.
    CHECK(ImageAI::ResolveOverlap(config, model, 3, 3) == 1);
    // A scale that disagrees with the model is rejected instead of silently
    // producing a differently sized image.
    config.scale = 3;
    CHECK(ImageAI::ResolveScale(IVP_OP_AI_SUPERRES, config, model, error) == 0);

    // A 1:1 op ignores the scale and keeps the tile size.
    config.scale = 4;
    CHECK(ImageAI::ResolveScale(IVP_OP_AI_DENOISE, config, model, error) == 1);
}

void TestPerfSnapshot()
{
    ImageAI::PerfRegistry perf;
    const uint64_t start = perf.NowUs();
    perf.Record(IVP_OP_AI_SUPERRES, start, 1200, true);
    perf.Record(IVP_OP_AI_SUPERRES, start, 800, false);
    perf.Record(IVP_OP_QUERY_MODELS, start, 40, true);

    std::vector<uint8_t> blob(IVP_PERF_SNAPSHOT_BYTES, 0);
    const std::size_t written = perf.Serialize(blob.data(), blob.size(), 0, 0);
    CHECK(written == sizeof(IvpPerfHeader) + 2 * sizeof(IvpPerfRecord));

    const IvpPerfHeader* header = reinterpret_cast<const IvpPerfHeader*>(blob.data());
    CHECK(header->magic == IVP_PERF_MAGIC);
    CHECK(header->record_size == sizeof(IvpPerfRecord));
    CHECK(header->record_count == 2);
    CHECK(header->total_calls == 3);
    CHECK(header->sample_count == 0);

    const IvpPerfRecord* first = reinterpret_cast<const IvpPerfRecord*>(
        blob.data() + sizeof(IvpPerfHeader));
    CHECK(first->opcode == IVP_OP_AI_SUPERRES);
    CHECK(first->count == 2);
    CHECK(first->failures == 1);
    CHECK(first->last_us == 800.0);
    CHECK(first->min_us == 800.0);
    CHECK(first->max_us == 1200.0);
    CHECK(first->total_us == 2000.0);
    CHECK(std::strcmp(first->name, "ai.superres") == 0);

    // Filtering keeps the header and only the requested record.
    const std::size_t filtered = perf.Serialize(blob.data(), blob.size(),
        IVP_OP_QUERY_MODELS, 0);
    CHECK(filtered == sizeof(IvpPerfHeader) + sizeof(IvpPerfRecord));
    header = reinterpret_cast<const IvpPerfHeader*>(blob.data());
    CHECK(header->record_count == 1);
}

// Real-engine acceptance test. Skipped (with a message, not a failure) when this
// build has no engine or no model is installed, because weights are distributed
// separately from the plugin -- `python tools/make_test_model.py` produces the
// fixture the test looks for.
//
// It exists because the two failure modes that matter cannot be seen in the
// padding math alone: a tensor layout mix-up (RGBA vs RGB, NCHW vs NHWC) and a
// tiling seam. Both show up here as a wrong pixel.
void TestOrtAcceptance()
{
#ifdef IMAGEAI_WITH_ORT
    std::string error;
    ImageAI::ModelRegistry registry;
    const std::string dir = ImageAI::ModelsDirectory();
    if (!registry.LoadFromDirectory(dir, error))
    {
        std::printf("skipping ORT acceptance: %s (%s)\n", error.c_str(), dir.c_str());
        return;
    }
    const ImageAI::ModelSpec* model = registry.FindForOp(IVP_OP_AI_SUPERRES);
    if (model == nullptr || !model->installed)
    {
        std::printf("skipping ORT acceptance: no superres model in %s\n", dir.c_str());
        return;
    }

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    const uint32_t backends = backend->SupportedBackends();
    if ((backends & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::printf("skipping ORT acceptance: cpu backend unavailable\n");
        return;
    }

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    // -1: the caller supplies real halo pixels, so the plugin must not pad.
    config.overlap = -1;
    CHECK(ImageAI::ResolveOverlap(config, *model, 16, 16) == 0);

    // 1. One 8x8 tile. A nearest model must reproduce every input pixel as a
    // 2x2 block, which fails loudly if channels or strides are swapped.
    const int srcW = 8;
    const int srcH = 8;
    const int scale = 2;
    std::vector<uint8_t> source(static_cast<std::size_t>(srcW) * srcH * 4);
    for (int y = 0; y < srcH; ++y)
    {
        for (int x = 0; x < srcW; ++x)
        {
            uint8_t* pixel = source.data() +
                (static_cast<std::size_t>(y) * srcW + x) * 4;
            pixel[0] = static_cast<uint8_t>(x * 16 + 1);
            pixel[1] = static_cast<uint8_t>(y * 16 + 2);
            pixel[2] = static_cast<uint8_t>((x + y) * 8 + 3);
            pixel[3] = 255;
        }
    }
    const int outW = srcW * scale;
    const int outH = srcH * scale;
    std::vector<uint8_t> tileOutput(static_cast<std::size_t>(outW) * outH * 4);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend,
        source.data(), srcW, srcH, srcW * 4, tileOutput.data(), outW * 4,
        error) == IVP_STATUS_OK);
    if (!error.empty())
        std::printf("ORT acceptance error: %s\n", error.c_str());

    for (int y = 0; y < outH; ++y)
    {
        for (int x = 0; x < outW; ++x)
        {
            const uint8_t* expect = source.data() +
                (static_cast<std::size_t>(y / scale) * srcW + (x / scale)) * 4;
            const uint8_t* actual = tileOutput.data() +
                (static_cast<std::size_t>(y) * outW + x) * 4;
            CHECK(std::memcmp(expect, actual, 3) == 0);
        }
    }

    // 2. Tiling seam check, using the contract the host follows: interior tiles
    // of 8x8 with a 2px halo cut from real neighbours, overlap sent as -1, and
    // only the interior copied back. The result must equal one untiled pass.
    const int fullW = 24;
    const int fullH = 18;
    std::vector<uint8_t> full(static_cast<std::size_t>(fullW) * fullH * 4);
    for (int y = 0; y < fullH; ++y)
    {
        for (int x = 0; x < fullW; ++x)
        {
            uint8_t* pixel = full.data() + (static_cast<std::size_t>(y) * fullW + x) * 4;
            pixel[0] = static_cast<uint8_t>((x * 37) & 0xFF);
            pixel[1] = static_cast<uint8_t>((y * 53) & 0xFF);
            pixel[2] = static_cast<uint8_t>(((x ^ y) * 11) & 0xFF);
            pixel[3] = 255;
        }
    }

    std::vector<uint8_t> whole(static_cast<std::size_t>(fullW) * scale *
        fullH * scale * 4);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend,
        full.data(), fullW, fullH, fullW * 4, whole.data(), fullW * scale * 4,
        error) == IVP_STATUS_OK);

    std::vector<uint8_t> tiled(whole.size(), 0);
    const int tile = 8;
    const int halo = 2;
    for (int ty = 0; ty < fullH; ty += tile)
    {
        for (int tx = 0; tx < fullW; tx += tile)
        {
            const int innerW = std::min(tile, fullW - tx);
            const int innerH = std::min(tile, fullH - ty);
            const int hx0 = std::max(0, tx - halo);
            const int hy0 = std::max(0, ty - halo);
            const int hx1 = std::min(fullW, tx + innerW + halo);
            const int hy1 = std::min(fullH, ty + innerH + halo);
            const int bufW = hx1 - hx0;
            const int bufH = hy1 - hy0;

            std::vector<uint8_t> tileIn(static_cast<std::size_t>(bufW) * bufH * 4);
            for (int row = 0; row < bufH; ++row)
            {
                std::memcpy(tileIn.data() + static_cast<std::size_t>(row) * bufW * 4,
                    full.data() + static_cast<std::size_t>(hy0 + row) * fullW * 4 +
                        static_cast<std::size_t>(hx0) * 4,
                    static_cast<std::size_t>(bufW) * 4);
            }
            const int bufOutW = bufW * scale;
            std::vector<uint8_t> tileOut(
                static_cast<std::size_t>(bufOutW) * bufH * scale * 4);
            error.clear();
            CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend,
                tileIn.data(), bufW, bufH, bufW * 4, tileOut.data(),
                bufOutW * 4, error) == IVP_STATUS_OK);

            const int interiorX = (tx - hx0) * scale;
            const int interiorY = (ty - hy0) * scale;
            for (int row = 0; row < innerH * scale; ++row)
            {
                std::memcpy(
                    tiled.data() +
                        static_cast<std::size_t>(ty * scale + row) * fullW * scale * 4 +
                        static_cast<std::size_t>(tx * scale) * 4,
                    tileOut.data() +
                        static_cast<std::size_t>(interiorY + row) * bufOutW * 4 +
                        static_cast<std::size_t>(interiorX) * 4,
                    static_cast<std::size_t>(innerW * scale) * 4);
            }
        }
    }
    CHECK(std::memcmp(whole.data(), tiled.data(), whole.size()) == 0);

    // 3. A host that reports a VRAM budget must not change the pixels, only the
    // number of sessions the backend keeps alive.
    IvpAiConfig budgeted = config;
    budgeted.max_vram_mb = 1;
    std::vector<uint8_t> budgetedOutput(whole.size(), 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, budgeted, *model, *backend,
        full.data(), fullW, fullH, fullW * 4, budgetedOutput.data(),
        fullW * scale * 4, error) == IVP_STATUS_OK);
    CHECK(std::memcmp(whole.data(), budgetedOutput.data(), whole.size()) == 0);
    std::printf("ORT acceptance: model %s ok\n", model->id.c_str());
#else
    std::printf("skipping ORT acceptance: built without an inference engine\n");
#endif
}

// The other half of the AI contract: a 1:1 model with no scale factor that reads
// a neighbourhood instead of copying a pixel. `denoise-gauss3` is a normalized
// 3x3 Gaussian, so the three checks below stack up: a flat tile proves the
// channel and stride handling does not shift or rescale, a checkerboard proves
// the weights are really in the graph, and the tiled pass proves the host's halo
// contract (interior tiles cut from real pixels, overlap sent as -1) leaves no
// seam.
void TestOrtDenoise()
{
#ifdef IMAGEAI_WITH_ORT
    std::string error;
    ImageAI::ModelRegistry registry;
    const std::string dir = ImageAI::ModelsDirectory();
    if (!registry.LoadFromDirectory(dir, error))
    {
        std::printf("skipping ORT denoise: %s (%s)\n", error.c_str(), dir.c_str());
        return;
    }
    const ImageAI::ModelSpec* model = registry.FindForOp(IVP_OP_AI_DENOISE);
    if (model == nullptr || !model->installed)
    {
        std::printf("skipping ORT denoise: no denoise model in %s\n", dir.c_str());
        return;
    }

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    const uint32_t backends = backend->SupportedBackends();
    if ((backends & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::printf("skipping ORT denoise: cpu backend unavailable\n");
        return;
    }

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    // -1: real halo pixels come from the caller, the plugin must not pad again.
    config.overlap = -1;

    // 1. A flat tile survives a normalized filter byte for byte.
    const int flat = 8;
    std::vector<uint8_t> flatTile(static_cast<std::size_t>(flat) * flat * 4);
    for (int y = 0; y < flat; ++y)
    {
        for (int x = 0; x < flat; ++x)
        {
            uint8_t* pixel = flatTile.data() +
                (static_cast<std::size_t>(y) * flat + x) * 4;
            pixel[0] = 77;
            pixel[1] = 128;
            pixel[2] = 201;
            pixel[3] = 255;
        }
    }
    std::vector<uint8_t> flatOut(flatTile.size(), 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_DENOISE, config, *model, *backend,
        flatTile.data(), flat, flat, flat * 4, flatOut.data(), flat * 4,
        error) == IVP_STATUS_OK);
    if (!error.empty())
        std::printf("ORT denoise error: %s\n", error.c_str());
    for (std::size_t k = 0; k < flatTile.size(); k += 4)
    {
        CHECK(std::memcmp(flatTile.data() + k, flatOut.data() + k, 3) == 0);
        CHECK(flatOut[k + 3] == 255);
    }

    // 2. A checkerboard must come back smoothed: the centre of a 4:5 black/white
    // neighbourhood is neither 0 nor 255 if the kernel is in the graph.
    std::vector<uint8_t> checker(flatTile.size(), 0);
    for (int y = 0; y < flat; ++y)
    {
        for (int x = 0; x < flat; ++x)
        {
            const uint8_t value = ((x + y) % 2 == 0) ? 0 : 255;
            uint8_t* pixel = checker.data() +
                (static_cast<std::size_t>(y) * flat + x) * 4;
            pixel[0] = value;
            pixel[1] = value;
            pixel[2] = value;
            pixel[3] = 255;
        }
    }
    std::vector<uint8_t> checkerOut(checker.size(), 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_DENOISE, config, *model, *backend,
        checker.data(), flat, flat, flat * 4, checkerOut.data(), flat * 4,
        error) == IVP_STATUS_OK);
    const std::size_t centre =
        (static_cast<std::size_t>(flat / 2) * flat + flat / 2) * 4;
    CHECK(checkerOut[centre] > 0 && checkerOut[centre] < 255);

    // 3. Same seam contract as the upscaler, but with scale 1: 24x18 image,
    // 8x8 interior tiles, 2px real halo, only the interior copied back.
    const int fullW = 24;
    const int fullH = 18;
    std::vector<uint8_t> full(static_cast<std::size_t>(fullW) * fullH * 4);
    for (int y = 0; y < fullH; ++y)
    {
        for (int x = 0; x < fullW; ++x)
        {
            uint8_t* pixel = full.data() +
                (static_cast<std::size_t>(y) * fullW + x) * 4;
            pixel[0] = static_cast<uint8_t>((x * 37) & 0xFF);
            pixel[1] = static_cast<uint8_t>((y * 53) & 0xFF);
            pixel[2] = static_cast<uint8_t>(((x ^ y) * 11) & 0xFF);
            pixel[3] = 255;
        }
    }

    std::vector<uint8_t> whole(full.size(), 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_DENOISE, config, *model, *backend,
        full.data(), fullW, fullH, fullW * 4, whole.data(), fullW * 4,
        error) == IVP_STATUS_OK);

    std::vector<uint8_t> tiled(whole.size(), 0);
    const int tile = 8;
    const int halo = 2;
    for (int ty = 0; ty < fullH; ty += tile)
    {
        for (int tx = 0; tx < fullW; tx += tile)
        {
            const int innerW = std::min(tile, fullW - tx);
            const int innerH = std::min(tile, fullH - ty);
            const int hx0 = std::max(0, tx - halo);
            const int hy0 = std::max(0, ty - halo);
            const int hx1 = std::min(fullW, tx + innerW + halo);
            const int hy1 = std::min(fullH, ty + innerH + halo);
            const int bufW = hx1 - hx0;
            const int bufH = hy1 - hy0;

            std::vector<uint8_t> tileIn(static_cast<std::size_t>(bufW) * bufH * 4);
            for (int row = 0; row < bufH; ++row)
            {
                std::memcpy(tileIn.data() + static_cast<std::size_t>(row) * bufW * 4,
                    full.data() + static_cast<std::size_t>(hy0 + row) * fullW * 4 +
                        static_cast<std::size_t>(hx0) * 4,
                    static_cast<std::size_t>(bufW) * 4);
            }
            std::vector<uint8_t> tileOut(tileIn.size(), 0);
            error.clear();
            CHECK(ImageAI::RunTile(IVP_OP_AI_DENOISE, config, *model, *backend,
                tileIn.data(), bufW, bufH, bufW * 4, tileOut.data(), bufW * 4,
                error) == IVP_STATUS_OK);

            for (int row = 0; row < innerH; ++row)
            {
                std::memcpy(
                    tiled.data() +
                        static_cast<std::size_t>(ty + row) * fullW * 4 +
                        static_cast<std::size_t>(tx) * 4,
                    tileOut.data() +
                        static_cast<std::size_t>(ty - hy0 + row) * bufW * 4 +
                        static_cast<std::size_t>(tx - hx0) * 4,
                    static_cast<std::size_t>(innerW) * 4);
            }
        }
    }
    CHECK(std::memcmp(whole.data(), tiled.data(), whole.size()) == 0);
    std::printf("ORT denoise: model %s ok\n", model->id.c_str());
#else
    std::printf("skipping ORT denoise: built without an inference engine\n");
#endif
}

} // namespace

int main()
{
    TestRegistryParsing();
    TestMissingWeights();
    TestManifestSerialization();
    TestConfigValidation();
    TestTilePaddingAndCrop();
    TestPerfSnapshot();
    TestOrtAcceptance();
    TestOrtDenoise();

    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("imageai_core_test: all checks passed\n");
    return 0;
}
