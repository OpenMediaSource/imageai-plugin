// Headless tests for the plugin core: manifest parsing and serialization, the
// tile padding/crop math and the perf snapshot.
//
// No sandbox, no GPU and no inference engine are involved on purpose: the parts
// that are easy to get wrong (a half-written manifest record, a crop offset that
// drifts by the padding, a min/max that disagrees with the sample it came from)
// are exactly the parts that must be checked without one.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
#include "sha256.h"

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

fs::path MakeFixture(bool withWeights, const std::string& sha256 = std::string())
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
            "license = BSD-3-Clause\n";
    if (!sha256.empty())
        conf << "sha256 = " << sha256 << "\n";
    conf.close();

    if (withWeights)
    {
        std::ofstream weights(dir / "weights" / "rr.onnx", std::ios::binary);
        const char payload[4096] = {};
        weights.write(payload, sizeof(payload));
    }
    return dir;
}

// A hash implementation that is stable but wrong would pass every "same file,
// same digest" check, so the published FIPS 180-4 vectors are the only real
// anchor here. The registry case is the one that matters: a single flipped digit
// must mark the model unusable rather than let a truncated download advertise
// itself as installed.
void TestSha256()
{
    CHECK(ImageAI::Sha256Hex("", 0) ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(ImageAI::Sha256Hex("abc", 3) ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const std::vector<uint8_t> zeros(4096, 0);
    const std::string expected = ImageAI::Sha256Hex(zeros.data(), zeros.size());

    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(MakeFixture(true, expected).u8string(), error));
    const ImageAI::ModelSpec* model = registry.Find("real-esrgan-x4");
    CHECK(model != nullptr);
    if (model != nullptr)
    {
        CHECK(model->installed);
        CHECK(model->reason.empty());
    }

    std::string wrong = expected;
    wrong[0] = wrong[0] == '0' ? '1' : '0';
    ImageAI::ModelRegistry badRegistry;
    CHECK(badRegistry.LoadFromDirectory(MakeFixture(true, wrong).u8string(), error));
    const ImageAI::ModelSpec* bad = badRegistry.Find("real-esrgan-x4");
    CHECK(bad != nullptr);
    if (bad != nullptr)
    {
        CHECK(!bad->installed);
        CHECK(bad->reason.find("sha256") != std::string::npos);
    }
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

    // CPU engine present: the model is callable, and because the manifest also
    // declared dml the reported mask is trimmed to what this build runs and the
    // reason names the trim instead of silently pretending GPU support exists.
    written = registry.Serialize(blob.data(), blob.size(), 0, false,
        IVP_CAP_AI_SUPERRES, 1u << IVP_AI_BACKEND_CPU);
    CHECK(written == sizeof(IvpAiModelHeader) + sizeof(IvpAiModelInfo));
    header = reinterpret_cast<const IvpAiModelHeader*>(blob.data());
    CHECK(header->record_count == 1);
    info = reinterpret_cast<const IvpAiModelInfo*>(
        blob.data() + sizeof(IvpAiModelHeader));
    CHECK((info->flags & IVP_AI_MODEL_FLAG_AVAILABLE) != 0);
    CHECK((info->flags & IVP_AI_MODEL_FLAG_GPU_PREFERRED) == 0);
    CHECK(info->backend_mask == (1u << IVP_AI_BACKEND_CPU));
    CHECK(std::strcmp(info->reason, "manifest declares cpu,dml; this build runs cpu") == 0);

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

    // The manifest's size window is applied to the padded footprint, and it is
    // refused before any buffer is allocated: a weight file exported for larger
    // patches must not be fed a 2x2 tile and left to misbehave inside the runtime.
    config.scale = 2;
    config.overlap = -1;  // no padding: the tile stays 2x2
    ImageAI::ModelSpec limited = model;
    limited.minWidth = 8;
    limited.minHeight = 8;
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, limited, backend, input, 2, 2,
        8, output, 16, error) == IVP_STATUS_INVALID_ARGUMENT);
    CHECK(error.find("minimum") != std::string::npos);

    // The other end of the window, so "max 0 = unlimited" is not the only path
    // that is ever exercised.
    ImageAI::ModelSpec capped = model;
    capped.maxWidth = 1;
    capped.maxHeight = 1;
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, capped, backend, input, 2, 2,
        8, output, 16, error) == IVP_STATUS_INVALID_ARGUMENT);
    CHECK(error.find("maximum") != std::string::npos);

    // Padding counts towards the window: a 6x6 tile with a 1px pad is 8x8, which
    // meets a minimum of 8. The clamp keeps a *small* tile unpadded on purpose
    // (there would be no interior pixels left), so this has to be a tile with room.
    std::vector<uint8_t> sixInput(6 * 6 * 4, 40);
    std::vector<uint8_t> sixOutput(12 * 12 * 4, 0);
    ImageAI::ModelSpec padded = model;
    padded.minWidth = 8;
    padded.minHeight = 8;
    config.overlap = 1;
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, padded, backend,
        sixInput.data(), 6, 6, 24, sixOutput.data(), 48, error) == IVP_STATUS_OK);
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
    // Named rather than "first superres model": `tests/models` also carries a
    // fixed-64x64 export, which cannot serve the 8x8 and 24x18 tiles below.
    const ImageAI::ModelSpec* model = registry.Find("tile-up2x");
    if (model == nullptr || !model->installed)
    {
        std::printf("skipping ORT acceptance: no tile-up2x model in %s\n", dir.c_str());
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

    // 4. `warmup` must not move a single pixel: it only pays the session build on
    // a pass whose result is discarded. A fresh backend forces a new session,
    // which is exactly the case the flag exists for.
    {
        std::unique_ptr<ImageAI::AiBackend> warmBackend = ImageAI::CreateAiBackend();
        IvpAiConfig warm = config;
        warm.warmup = 1;
        std::vector<uint8_t> warmOutput(tileOutput.size(), 0);
        error.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, warm, *model, *warmBackend,
            source.data(), srcW, srcH, srcW * 4, warmOutput.data(), outW * 4,
            error) == IVP_STATUS_OK);
        CHECK(std::memcmp(warmOutput.data(), tileOutput.data(), tileOutput.size()) == 0);
    }

    // 5. Whatever this runtime does not carry is refused by name. Nothing is
    // silently downgraded to the CPU: a user who asked for the GPU would read a
    // slower result as a regression with no explanation.
    std::printf("ORT acceptance: model %s ok, backends 0x%x\n", model->id.c_str(),
        backends);
    if ((backends & (1u << IVP_AI_BACKEND_DML)) != 0)
    {
        // This runtime carries DirectML, so the provider path is exercised for
        // real rather than only being refused.
        IvpAiConfig dml = config;
        dml.backend = IVP_AI_BACKEND_DML;
        dml.warmup = 1;
        std::vector<uint8_t> dmlOutput(tileOutput.size(), 0);
        error.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, dml, *model, *backend,
            source.data(), srcW, srcH, srcW * 4, dmlOutput.data(), outW * 4,
            error) == IVP_STATUS_OK);
        if (!error.empty())
            std::printf("DirectML error: %s\n", error.c_str());
        // §8.8: CPU and GPU results are not promised to be bit-identical. A
        // nearest-neighbour Resize has no arithmetic to differ on, so one level of
        // rounding slack still proves the provider ran and wrote the whole tile.
        int worst = 0;
        for (std::size_t k = 0; k < dmlOutput.size(); ++k)
        {
            if (k % 4 == 3)
                continue;
            worst = std::max(worst, std::abs(static_cast<int>(dmlOutput[k]) -
                static_cast<int>(tileOutput[k])));
        }
        CHECK(worst <= 1);
    }
    else
    {
        IvpAiConfig dml = config;
        dml.backend = IVP_AI_BACKEND_DML;
        error.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, dml, *model, *backend,
            source.data(), srcW, srcH, srcW * 4, tileOutput.data(), outW * 4,
            error) == IVP_STATUS_UNSUPPORTED);
        CHECK(error.find("DirectML") != std::string::npos);

        IvpAiConfig fp16 = config;
        fp16.precision = IVP_AI_PRECISION_FP16;
        error.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, fp16, *model, *backend,
            source.data(), srcW, srcH, srcW * 4, tileOutput.data(), outW * 4,
            error) == IVP_STATUS_UNSUPPORTED);

        // AUTO means "the fastest provider this build has" (the SDK's wording).
        // On a runtime without DirectML that is the CPU path, byte for byte.
        IvpAiConfig automatic = config;
        automatic.backend = IVP_AI_BACKEND_AUTO;
        std::vector<uint8_t> autoOutput(tileOutput.size(), 0);
        error.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, automatic, *model, *backend,
            source.data(), srcW, srcH, srcW * 4, autoOutput.data(), outW * 4,
            error) == IVP_STATUS_OK);
        CHECK(std::memcmp(autoOutput.data(), tileOutput.data(), tileOutput.size()) == 0);
    }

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

// The budget pair from the host's side, on a real runtime: the plan the host asked
// for is refused, `FittedTile` answers with a smaller one, and walking that smaller
// plan has to produce the same bytes as one untiled pass. `TestFittedTile` proves
// the arithmetic with a fake backend; the part it cannot prove is that the tile it
// hands back is a tile the graph will actually run and that the seam math still
// closes - shrinking a plan is where an off-by-one in the halo becomes visible.
// `budget-up2x` is the fixture with a declared footprint, so the budget bites.
void TestOrtShrink()
{
#ifdef IMAGEAI_WITH_ORT
    std::string error;
    ImageAI::ModelRegistry registry;
    const std::string dir = ImageAI::ModelsDirectory();
    if (!registry.LoadFromDirectory(dir, error))
    {
        std::printf("skipping ORT shrink: %s (%s)\n", error.c_str(), dir.c_str());
        return;
    }
    const ImageAI::ModelSpec* model = registry.Find("budget-up2x");
    if (model == nullptr || !model->installed)
    {
        std::printf("skipping ORT shrink: no budget-up2x model in %s\n", dir.c_str());
        return;
    }

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    if ((backend->SupportedBackends() & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::printf("skipping ORT shrink: cpu backend unavailable\n");
        return;
    }

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    // 0: the halo is the plugin's to derive from the manifest (4 px), which is the
    // mode `FittedTile` answers for - its number is the interior, and the padded
    // canvas it measured stays inside the budget. A host that sends `-1` supplies
    // the halo itself, so there the answer is the whole buffer it may hand in.
    config.overlap = 0;
    config.max_vram_mb = 16;

    const int scale = 2;
    const int declared = static_cast<int>(model->tileSize);
    CHECK(declared == 64);

    // The manifest's own tile does not fit a 16 MB budget, and the refusal names the
    // number instead of failing inside the runtime.
    std::vector<uint8_t> declaredIn(static_cast<std::size_t>(declared) * declared * 4, 40);
    std::vector<uint8_t> declaredOut(
        static_cast<std::size_t>(declared * scale) * (declared * scale) * 4, 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend,
        declaredIn.data(), declared, declared, declared * 4, declaredOut.data(),
        declared * scale * 4, error) == IVP_STATUS_OUT_OF_MEMORY);
    CHECK(error.find("budget") != std::string::npos);

    // The answer is a quarter of the footprint, i.e. half the side: 72 * sqrt(1/4).
    std::string note;
    const int fitted = ImageAI::FittedTile(config, *model, *backend, declared, note);
    CHECK(fitted > 0);
    CHECK(fitted < declared);
    CHECK(note.find("shrinks") != std::string::npos);
    if (fitted <= 0)
        return;

    const int fullW = 80;
    const int fullH = 60;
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

    // One untiled pass under no budget: this is the answer the tiled pass must match.
    std::vector<uint8_t> whole(static_cast<std::size_t>(fullW * scale) *
        (fullH * scale) * 4, 0);
    IvpAiConfig wholeConfig = config;
    wholeConfig.max_vram_mb = 0;
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, wholeConfig, *model, *backend,
        full.data(), fullW, fullH, fullW * 4, whole.data(), fullW * scale * 4,
        error) == IVP_STATUS_OK);

    // Walk the plan the budget allowed: interior tiles of `fitted` and only the
    // interior copied back. The halo is not this test's to supply - the plugin pads
    // each tile by the 4 px the manifest declares, which is exactly the padding
    // `FittedTile` sized the plan against.
    std::vector<uint8_t> tiled(whole.size(), 0);
    int tiles = 0;
    for (int ty = 0; ty < fullH; ty += fitted)
    {
        for (int tx = 0; tx < fullW; tx += fitted)
        {
            const int innerW = std::min(fitted, fullW - tx);
            const int innerH = std::min(fitted, fullH - ty);

            std::vector<uint8_t> tileIn(static_cast<std::size_t>(innerW) * innerH * 4);
            for (int row = 0; row < innerH; ++row)
            {
                std::memcpy(tileIn.data() + static_cast<std::size_t>(row) * innerW * 4,
                    full.data() + static_cast<std::size_t>(ty + row) * fullW * 4 +
                        static_cast<std::size_t>(tx) * 4,
                    static_cast<std::size_t>(innerW) * 4);
            }
            const int bufOutW = innerW * scale;
            std::vector<uint8_t> tileOut(
                static_cast<std::size_t>(bufOutW) * innerH * scale * 4);
            error.clear();
            CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend,
                tileIn.data(), innerW, innerH, innerW * 4, tileOut.data(),
                bufOutW * 4, error) == IVP_STATUS_OK);

            for (int row = 0; row < innerH * scale; ++row)
            {
                std::memcpy(
                    tiled.data() +
                        static_cast<std::size_t>(ty * scale + row) * fullW * scale * 4 +
                        static_cast<std::size_t>(tx * scale) * 4,
                    tileOut.data() + static_cast<std::size_t>(row) * bufOutW * 4,
                    static_cast<std::size_t>(innerW * scale) * 4);
            }
            ++tiles;
        }
    }
    CHECK(tiles > 1);  // otherwise "tiled" proves nothing about the seam
    CHECK(std::memcmp(whole.data(), tiled.data(), whole.size()) == 0);
    std::printf("ORT shrink: %dx%d plan -> tile %d in %d tiles, %d bytes identical\n",
        fullW, fullH, fitted, tiles, static_cast<int>(whole.size()));
#else
    std::printf("skipping ORT shrink: built without an inference engine\n");
#endif
}

// A weight file whose exporter froze the input size is the normal case for a real
// super-resolution model (Real-ESRGAN ships as 1x3x224x224 and nothing else), and
// it turns the manifest's `overlap` into a hint: the padded canvas has to land
// exactly on the frozen size, so the halo follows from the tile. `fixed-up2x` is
// deliberately mis-declared (tile 48, overlap 4 -> 56) so this proves the plugin
// derives 8 from the model, reports a conflict when the caller names a halo, and
// refuses a tile shape the frozen input cannot have come from.
void TestFixedShapeHalo()
{
#ifdef IMAGEAI_WITH_ORT
    std::string error;
    ImageAI::ModelRegistry registry;
    const std::string dir = ImageAI::ModelsDirectory();
    if (!registry.LoadFromDirectory(dir, error))
    {
        std::printf("skipping fixed-shape halo: %s (%s)\n", error.c_str(), dir.c_str());
        return;
    }
    const ImageAI::ModelSpec* model = registry.Find("fixed-up2x");
    if (model == nullptr || !model->installed)
    {
        std::printf("skipping fixed-shape halo: no fixed-up2x model in %s\n", dir.c_str());
        return;
    }

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    if ((backend->SupportedBackends() & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::printf("skipping fixed-shape halo: cpu backend unavailable\n");
        return;
    }

    // 1. The backend can say what was baked in without running anything.
    ImageAI::TileRequest probe;
    probe.backend = IVP_AI_BACKEND_CPU;
    probe.modelId = model->id;
    probe.weights = model->weights;
    int fixedWidth = 0;
    int fixedHeight = 0;
    backend->InputSize(probe, fixedWidth, fixedHeight);
    CHECK(fixedWidth == 64);
    CHECK(fixedHeight == 64);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    // 0 is "the plugin decides", which is the only value that may be overruled by
    // the model; the manifest's 4 is what the next check has to beat.
    config.overlap = 0;

    uint32_t halo = 0;
    error.clear();
    CHECK(ImageAI::ResolveHalo(config, *model, *backend, 48, 48, halo, error) ==
        IVP_STATUS_OK);
    CHECK(halo == 8);

    // 2. A named halo that misses the frozen size is reported, never overruled.
    IvpAiConfig named = config;
    named.overlap = 4;
    uint32_t ignored = 0;
    error.clear();
    CHECK(ImageAI::ResolveHalo(named, *model, *backend, 48, 48, ignored, error) ==
        IVP_STATUS_INVALID_ARGUMENT);
    CHECK(error.find("fixed input 64x64") != std::string::npos);

    // 3. A tile shape the frozen input cannot have come from is refused up front.
    error.clear();
    CHECK(ImageAI::ResolveHalo(config, *model, *backend, 64, 32, ignored, error) ==
        IVP_STATUS_INVALID_ARGUMENT);
    CHECK(error.find("fixed input 64x64") != std::string::npos);

    // 4. And the legal geometry really runs: a nearest 2x through a 48x48 tile
    // must reproduce the input as 2x2 blocks, which only happens if the derived
    // halo made the engine see exactly 64x64.
    const int srcW = 48;
    const int srcH = 48;
    const int scale = 2;
    std::vector<uint8_t> source(static_cast<std::size_t>(srcW) * srcH * 4);
    for (int y = 0; y < srcH; ++y)
    {
        for (int x = 0; x < srcW; ++x)
        {
            uint8_t* pixel = source.data() + (static_cast<std::size_t>(y) * srcW + x) * 4;
            pixel[0] = static_cast<uint8_t>(x * 5 + 1);
            pixel[1] = static_cast<uint8_t>(y * 5 + 2);
            pixel[2] = static_cast<uint8_t>((x + y) * 2 + 3);
            pixel[3] = 255;
        }
    }
    const int outW = srcW * scale;
    const int outH = srcH * scale;
    std::vector<uint8_t> tileOutput(static_cast<std::size_t>(outW) * outH * 4, 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *model, *backend, source.data(),
        srcW, srcH, srcW * 4, tileOutput.data(), outW * 4, error) == IVP_STATUS_OK);
    if (!error.empty())
        std::printf("fixed-shape halo error: %s\n", error.c_str());

    int mismatches = 0;
    for (int y = 0; y < outH; ++y)
    {
        for (int x = 0; x < outW; ++x)
        {
            const uint8_t* expect = source.data() +
                (static_cast<std::size_t>(y / scale) * srcW + (x / scale)) * 4;
            const uint8_t* actual = tileOutput.data() +
                (static_cast<std::size_t>(y) * outW + x) * 4;
            if (std::memcmp(expect, actual, 3) != 0)
                ++mismatches;
        }
    }
    CHECK(mismatches == 0);

    // 5. The same tile with the wrong halo fails instead of being coerced: the
    // caller named that number, so the only honest outcome is an error.
    error.clear();
    std::vector<uint8_t> ignoredOutput(tileOutput.size(), 0);
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, named, *model, *backend, source.data(),
        srcW, srcH, srcW * 4, ignoredOutput.data(), outW * 4, error) ==
        IVP_STATUS_INVALID_ARGUMENT);

    std::printf("fixed-shape halo: model %s ok\n", model->id.c_str());
#else
    std::printf("skipping fixed-shape halo: built without an inference engine\n");
#endif
}

// A budget that is smaller than the model's own estimate must shrink the tile it
// is willing to run, not just the number of sessions, because a single tile's
// activations are what actually overruns the card. The manifest's `vram_mb` is
// measured at the declared `tile`, so the two numbers are the calibration pair and
// the estimate below is a square-root law between them - no constant is invented.
void TestBudgetedTile()
{
    NearestBackend backend;

    // 512 MB at tile 128 with a 4 KB weight file: the activations are essentially
    // the whole budget, so a quarter of the budget must allow half the side.
    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(MakeFixture(true).u8string(), error));
    const ImageAI::ModelSpec* fixture = registry.Find("real-esrgan-x4");
    CHECK(fixture != nullptr);
    if (fixture == nullptr)
        return;
    CHECK(fixture->tileSize == 128);
    CHECK(fixture->vramBytes == 512ull * 1024ull * 1024ull);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.max_vram_mb = 0;
    CHECK(ImageAI::BudgetedTileLimit(config, *fixture) == 0);

    // A budget at or above the declared footprint has nothing to add: the model
    // asked for its own tile and the session estimate already governs it.
    config.max_vram_mb = 512;
    CHECK(ImageAI::BudgetedTileLimit(config, *fixture) == 0);
    config.max_vram_mb = 4096;
    CHECK(ImageAI::BudgetedTileLimit(config, *fixture) == 0);

    // A quarter of the budget: the estimate is declared at the padded canvas the
    // tile runs at (128 + 2 * 16 = 160), so a quarter buys 160 * sqrt(1/4) = 80.
    config.max_vram_mb = 128;
    const int quarter = ImageAI::BudgetedTileLimit(config, *fixture);
    CHECK(quarter >= 76 && quarter <= 80);

    // A manifest that declares no estimate leaves every request alone: this is what
    // keeps the shipped fixtures (vram_mb = 0) and real manifest-less trees working.
    ImageAI::ModelSpec silent = *fixture;
    silent.vramBytes = 0;
    config.max_vram_mb = 1;
    CHECK(ImageAI::BudgetedTileLimit(config, silent) == 0);

    // An unresolved weight path counts as zero bytes rather than as an error: the
    // host may ask about a model it has not downloaded yet.
    ImageAI::ModelSpec unresolved = *fixture;
    unresolved.weights = "no-such-directory/rr.onnx";
    config.max_vram_mb = 128;
    CHECK(ImageAI::BudgetedTileLimit(config, unresolved) >= 60);

    // The refusal happens before a buffer is allocated and names the largest canvas
    // that would fit, because a caller has no other way to learn the number. An 8x8
    // tile clamps its halo to 3 px, so the padded footprint is 14x14 while a 3 MB
    // budget sustains only 12x12 (160 * sqrt(3 MB / 512 MB)).
    config.max_vram_mb = 3;
    config.scale = 4;
    config.overlap = 16;
    std::vector<uint8_t> input(8 * 8 * 4, 90);
    // The buffer has to hold the *scaled* result: a successful 4x run writes 32
    // rows of 32 pixels, and sizing it for the 8x8 interior used to overflow the
    // heap right after the run it was checking.
    std::vector<uint8_t> output(static_cast<std::size_t>(8 * 4) * (8 * 4 * 4), 0);
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *fixture, backend,
        input.data(), 8, 8, 8 * 4, output.data(), 8 * 4 * 4, error) ==
        IVP_STATUS_OUT_OF_MEMORY);
    CHECK(error.find("budget") != std::string::npos);
    CHECK(error.find("largest tile") != std::string::npos);

    // The same tile under a budget that carries it runs normally: the check must
    // not be a blanket refusal of small tiles on small cards.
    config.max_vram_mb = 512;
    error.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *fixture, backend,
        input.data(), 8, 8, 8 * 4, output.data(), 8 * 4 * 4, error) == IVP_STATUS_OK);
}

// A backend that reports a frozen input size and nothing else, so the fixed-canvas
// branch of FittedTile is reachable without an inference engine: that branch is
// the one that must not hand back a smaller tile, because the canvas is what the
// engine will accept, not the interior.
class FixedInputBackend final : public ImageAI::AiBackend
{
public:
    explicit FixedInputBackend(int side) : side_(side) {}

    IvpStatus Run(const ImageAI::TileRequest& request, std::string& error) override
    {
        if (request.in == nullptr || request.out == nullptr || request.scale < 1)
        {
            error = "bad tile";
            return IVP_STATUS_INVALID_ARGUMENT;
        }
        for (int y = 0; y < request.outHeight; ++y)
        {
            for (int x = 0; x < request.outWidth; ++x)
            {
                const uint8_t* source = request.in +
                    static_cast<std::size_t>(y / request.scale) * request.inStride +
                    static_cast<std::size_t>(x / request.scale) * 4;
                std::memcpy(request.out + static_cast<std::size_t>(y) * request.outStride +
                        static_cast<std::size_t>(x) * 4, source, 4);
            }
        }
        return IVP_STATUS_OK;
    }

    void Reset() override {}

    uint32_t SupportedBackends() const override { return 1u << IVP_AI_BACKEND_CPU; }

    void InputSize(const ImageAI::TileRequest&, int& width, int& height) override
    {
        width = side_;
        height = side_;
    }

private:
    int side_;
};

// §22's boundary table is arithmetic, not a measurement, so it can be pinned with no
// weights on disk: hand BudgetedTileLimit the reference shape that table was written
// against (a 200 declared tile with a 12 halo, 2048 MB measured at that padded 224
// canvas, a 64 MiB weight file) and the four documented budgets must come back as they
// were written down - 2048 accepted, then 156 / 106 / 70. Scaling from the bare 200
// instead of the padded 224 would answer 139 / 95 / 62, which is the fixed-shape
// under-count this test exists to keep out. The manifest's own figure has since been
// re-measured to 1024 MB (§24.8), which changes every row of the table by the same
// factor and none of the arithmetic under test.
void TestBudgetedCanvasBasis()
{
    // Only the weight file's *size* enters the estimate (it is subtracted from the
    // budget), so an empty file of the right length stands in for the 67 MB ONNX.
    std::error_code failed;
    const std::filesystem::path anchor =
        std::filesystem::temp_directory_path(failed) / "imageai-budget-anchor.onnx";
    CHECK(!failed);
    if (failed)
        return;
    {
        std::ofstream create(anchor, std::ios::binary);
        CHECK(create.good());
    }
    std::filesystem::resize_file(anchor, 64ull * 1024ull * 1024ull, failed);
    CHECK(!failed);

    ImageAI::ModelSpec model{};
    model.id = "budget-anchor";
    model.weights = anchor.string();
    model.scale = 4;
    model.tileSize = 200;
    model.overlap = 12;
    model.vramBytes = 2048ull * 1024ull * 1024ull;
    model.minWidth = model.maxWidth = 224;
    model.minHeight = model.maxHeight = 224;

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.scale = 4;
    config.overlap = 12;

    config.max_vram_mb = 2048;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 0);
    config.max_vram_mb = 1024;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 156);
    config.max_vram_mb = 512;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 106);
    config.max_vram_mb = 256;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 70);

    // The same 256 MB answer has to reach FittedTile as "no smaller tile": a fixed
    // 224 canvas cannot grow smaller, so it must name the canvas and the budget one
    // pass needs (2048 MB) rather than hand back a 46 px tile the engine would refuse.
    FixedInputBackend backend(224);
    std::string note;
    CHECK(ImageAI::FittedTile(config, model, backend, 200, note) == 0);
    CHECK(note.find("fixed at 224x224") != std::string::npos);
    CHECK(note.find("about 2048 MB") != std::string::npos);

    failed.clear();
    std::filesystem::remove(anchor, failed);
    std::printf("budget anchor: 2048 accepted, 1024 -> 156, 512 -> 106, 256 -> 70,"
                " fixed 224 canvas refuses to shrink\n");
}

// The one shape where the budget has no shrink to offer: fixed canvas *and* a
// declared footprint. Mirrors `[budget-fixed-up2x]` in `tools/make_test_model.py`
// (tile 56 + halo 4 on a frozen 64 canvas), so the `no fit` row the tool prints and
// the number this test asserts come from the same entry. The footprint is fiction in
// the same way `budget-up2x`'s is; only its ratio to the budget is load-bearing.
void TestBudgetedFixedFixture()
{
    const fs::path dir = MakeFixture(true);
    ImageAI::ModelSpec model{};
    model.id = "budget-fixed-up2x";
    model.weights = (dir / "weights" / "rr.onnx").string();
    model.scale = 2;
    model.tileSize = 56;
    model.overlap = 4;
    model.vramBytes = 16ull * 1024ull * 1024ull;
    model.minWidth = model.maxWidth = 64;
    model.minHeight = model.maxHeight = 64;

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.scale = 2;
    config.overlap = 0;  // the frozen input decides the halo: 56 + 2*4 = 64

    // The declared footprint carries its own canvas, so nothing is added there.
    config.max_vram_mb = 16;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 0);
    // A quarter of it sustains half the side (64 * sqrt(1/4) = 32) - and that is
    // exactly the case a fixed export has nothing to give back.
    config.max_vram_mb = 4;
    CHECK(ImageAI::BudgetedTileLimit(config, model) == 32);

    FixedInputBackend backend(64);
    std::string note;
    CHECK(ImageAI::FittedTile(config, model, backend, 56, note) == 0);
    CHECK(note.find("fixed at 64x64") != std::string::npos);
    CHECK(note.find("no smaller tile to run") != std::string::npos);
    CHECK(note.find("about 16 MB") != std::string::npos);
    std::printf("budget no-fit: 4 MB sustains 32x32, fixed 64 canvas refuses to shrink\n");
}

// The host side of the budget: `RunTile` refuses a tile and names the largest that
// fits, and FittedTile is that number applied. The cases below are the ones where
// there is a number to give and the ones where there is not - a fixed canvas, a
// minimum tile, a halo that alone overruns.
void TestFittedTile()
{
    NearestBackend backend;
    ImageAI::ModelRegistry registry;
    std::string error;
    CHECK(registry.LoadFromDirectory(MakeFixture(true).u8string(), error));
    const ImageAI::ModelSpec* fixture = registry.Find("real-esrgan-x4");
    CHECK(fixture != nullptr);
    if (fixture == nullptr)
        return;

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.overlap = 0;  // the halo is the plugin's to derive, as the tool leaves it
    std::string note;

    // No budget: nothing to answer, the caller's plan stands.
    config.max_vram_mb = 0;
    CHECK(ImageAI::FittedTile(config, *fixture, backend, 128, note) == 0);

    // 512 MB carries the declared 160x160 canvas (tile 128, halo 16): the tile the
    // caller asked for is the tile it runs.
    config.max_vram_mb = 512;
    note.clear();
    CHECK(ImageAI::FittedTile(config, *fixture, backend, 128, note) == 0);
    CHECK(note.empty());

    // A quarter of the estimate halves the side: the budget sustains an 80x80 canvas,
    // so the answer is that canvas minus the halo it needs, and RunTile then accepts
    // it - the two halves of the host's check-then-shrink pair.
    config.max_vram_mb = 128;
    note.clear();
    const int fitted = ImageAI::FittedTile(config, *fixture, backend, 128, note);
    CHECK(fitted > 0);
    CHECK(note.find("shrinks") != std::string::npos);
    if (fitted > 0)
    {
        uint32_t halo = 0;
        std::string why;
        CHECK(ImageAI::ResolveHalo(config, *fixture, backend, fitted, fitted, halo, why) ==
            IVP_STATUS_OK);
        CHECK(fitted + static_cast<int>(halo) * 2 <= 80);

        std::vector<uint8_t> input(static_cast<std::size_t>(fitted) * fitted * 4, 90);
        std::vector<uint8_t> output(
            static_cast<std::size_t>(fitted) * 4 * fitted * 4 * 4, 0);
        why.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, *fixture, backend,
            input.data(), fitted, fitted, fitted * 4, output.data(), fitted * 4 * 4,
            why) == IVP_STATUS_OK);
    }

    // A fixed 224 canvas cannot shrink: every smaller tile pads back out to 224, so
    // the honest answer is "no tile", and the note says which canvas is too big.
    FixedInputBackend fixedBackend(224);
    ImageAI::ModelSpec fixed = *fixture;
    fixed.tileSize = 200;
    fixed.overlap = 12;
    fixed.minWidth = 0;
    fixed.maxWidth = 0;
    fixed.minHeight = 0;
    fixed.maxHeight = 0;
    config.max_vram_mb = 64;
    note.clear();
    CHECK(ImageAI::FittedTile(config, fixed, fixedBackend, 200, note) == 0);
    CHECK(note.find("fixed") != std::string::npos);

    // A minimum tile above what the budget allows has nowhere to shrink to either.
    ImageAI::ModelSpec floored = *fixture;
    floored.minWidth = 224;
    floored.minHeight = 224;
    config.max_vram_mb = 128;
    note.clear();
    CHECK(ImageAI::FittedTile(config, floored, backend, 512, note) == 0);
    CHECK(note.find("minimum") != std::string::npos);

    // An unusable plan is left to the run to explain: the note carries the halo
    // error rather than a shrink nobody can execute.
    ImageAI::ModelSpec broken = *fixture;
    IvpAiConfig named = config;
    named.overlap = 999;  // cannot be reached at any tile this budget sustains
    note.clear();
    CHECK(ImageAI::FittedTile(named, broken, backend, 8, note) == 0);
}

// A dynamic-shape export can still insist on an aligned canvas: Swin2SR pads to its
// 8 px window internally and then un-patches at the size it was handed, so a canvas
// off the grid dies deep inside the graph with a reshape error. The plugin refuses
// such a tile up front instead, and a budget that shrinks the plan has to hand back
// a tile that still lands on the grid.
void TestAlignedCanvas()
{
    NearestBackend backend;
    ImageAI::ModelSpec model;
    model.id = "aligned-up2x";
    model.name = model.id;
    model.scale = 2;
    model.overlap = 8;
    model.tileSize = 128;
    model.align = 8;
    model.vramBytes = 512ull * 1024ull * 1024ull;
    model.opMask = IVP_CAP_AI_SUPERRES;
    model.backendMask = 1u << IVP_AI_BACKEND_CPU;
    model.installed = true;

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.overlap = 0;
    config.max_vram_mb = 0;

    // 88 + 2x8 = 104 = 13 x 8: on the grid, so the run is admitted.
    std::vector<uint8_t> okInput(88 * 88 * 4, 70);
    std::vector<uint8_t> okOutput(88 * 4 * 88 * 4 * 4, 0);
    std::string why;
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, model, backend, okInput.data(), 88,
        88, 88 * 4, okOutput.data(), 88 * 4 * 4, why) == IVP_STATUS_OK);

    // 83 + 2x8 = 99: refused by name before anything is allocated, and the message
    // carries the nearest canvas that would work.
    std::vector<uint8_t> badInput(83 * 83 * 4, 70);
    std::vector<uint8_t> badOutput(83 * 4 * 83 * 4 * 4, 0);
    why.clear();
    CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, model, backend, badInput.data(), 83,
        83, 83 * 4, badOutput.data(), 83 * 4 * 4, why) == IVP_STATUS_INVALID_ARGUMENT);
    CHECK(why.find("8 px alignment") != std::string::npos);
    CHECK(why.find("96x96") != std::string::npos);

    // A 42 MB budget sustains a 41x41 canvas, which is off the grid: the answer has to
    // be the largest tile that lands on it (24 + 2x8 = 40), not the 25 the limit allows.
    config.max_vram_mb = 42;
    const int limit = ImageAI::BudgetedTileLimit(config, model);
    CHECK(limit == 41);
    std::string note;
    const int fitted = ImageAI::FittedTile(config, model, backend, 128, note);
    CHECK(fitted == 24);
    CHECK(note.find("aligned") != std::string::npos);
    if (fitted > 0)
    {
        uint32_t halo = 0;
        why.clear();
        CHECK(ImageAI::ResolveHalo(config, model, backend, fitted, fitted, halo, why) ==
            IVP_STATUS_OK);
        CHECK(fitted + static_cast<int>(halo) * 2 <= limit);
        CHECK((fitted + static_cast<int>(halo) * 2) % model.align == 0);

        std::vector<uint8_t> input(static_cast<std::size_t>(fitted) * fitted * 4, 70);
        std::vector<uint8_t> output(
            static_cast<std::size_t>(fitted) * 4 * fitted * 4 * 4, 0);
        why.clear();
        CHECK(ImageAI::RunTile(IVP_OP_AI_SUPERRES, config, model, backend, input.data(),
            fitted, fitted, fitted * 4, output.data(), fitted * 4 * 4, why) ==
            IVP_STATUS_OK);
    }

    // A grid coarser than the halo it needs has no tile at all, and says so instead of
    // offering one the run would refuse.
    ImageAI::ModelSpec coarse = model;
    coarse.align = 96;
    note.clear();
    CHECK(ImageAI::FittedTile(config, coarse, backend, 128, note) == 0);
    CHECK(note.find("aligned") != std::string::npos);
}

} // namespace

int main()
{
    TestRegistryParsing();
    TestMissingWeights();
    TestSha256();
    TestManifestSerialization();
    TestConfigValidation();
    TestTilePaddingAndCrop();
    TestPerfSnapshot();
    TestOrtAcceptance();
    TestOrtDenoise();
    TestOrtShrink();
    TestFixedShapeHalo();
    TestBudgetedTile();
    TestBudgetedCanvasBasis();
    TestBudgetedFixedFixture();
    TestFittedTile();
    TestAlignedCanvas();

    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("imageai_core_test: all checks passed\n");
    return 0;
}
