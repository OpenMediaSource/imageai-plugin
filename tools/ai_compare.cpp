// ai_compare: runs one AI op over a real photograph and prints the numbers worth
// keeping.
//
// The unit test and the smoke test work on synthetic tiles, because a pipeline
// bug has to show up as a wrong pixel rather than as "looks about right". The
// other question - does the shipped weight actually remove noise, and does the
// tiled pass leave a seam on real content - needs a photo, so this tool reads
// one, optionally adds deterministic noise, and drives the same
// ImageAI::RunTile the plugin calls.
//
// PPM (P6) keeps it dependency-free; convert with ffmpeg:
//   ffmpeg -i photo.jpg -pix_fmt rgb24 photo.ppm
//   ffmpeg -i denoise-compare.ppm denoise-compare.png
//
// Usage:
//   ai_compare --in photo.ppm [--out DIR] [--op denoise|superres|restore]
//              [--model ID] [--tile N] [--halo N] [--noise SIGMA] [--seed N]
//              [--backend cpu|dml|auto]
//   ai_compare --in photo.ppm --scan-halo [--tile N] [--model ID]
//   ai_compare --in photo.ppm --all-models [--backend ...]
//
// --noise adds Gaussian noise (sigma in 8-bit levels, deterministic per --seed)
// and then compares the result against the *clean* source, so the printed PSNR
// pair is "noisy vs clean" and "denoised vs clean": the second must be higher.
// Without --noise the run only checks tiling and timing.
//
// --scan-halo answers "how much halo does this weight actually need?": it walks
// the halo from 0 upwards and stops at the first value whose tiled pass matches
// the untiled one byte for byte. That number is what belongs in the manifest's
// `overlap`, and guessing it too high pays for pixels nobody reads.
//
// --all-models is the same check for every installed model and every op it
// declares, as one table: the per-model seam guarantee, in one command.

#include <algorithm>
#include <chrono>
#include <cmath>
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
#include "model_registry.h"
#include "plugin_paths.h"

namespace {

namespace fs = std::filesystem;

struct Image
{
    int width = 0;
    int height = 0;
    std::vector<unsigned char> rgba;  // 4 bytes per pixel

    unsigned char* row(int y) { return rgba.data() + static_cast<std::size_t>(y) * width * 4; }
    const unsigned char* row(int y) const
    {
        return rgba.data() + static_cast<std::size_t>(y) * width * 4;
    }
};

// P6 only: comments allowed, maxval must be 255. Enough for a photo round trip
// and small enough to read in one go.
bool ReadPpm(const std::string& path, Image& image, std::string& error)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open " + path;
        return false;
    }
    std::string magic;
    file >> magic;
    if (magic != "P6")
    {
        error = "only binary PPM (P6) is supported, got " + magic;
        return false;
    }
    auto nextToken = [&file]() -> std::string {
        std::string token;
        while (file)
        {
            const int c = file.peek();
            if (c == '#')
            {
                std::string ignored;
                std::getline(file, ignored);
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
            {
                file.get();
                continue;
            }
            break;
        }
        file >> token;
        return token;
    };
    const int width = std::atoi(nextToken().c_str());
    const int height = std::atoi(nextToken().c_str());
    const int maxval = std::atoi(nextToken().c_str());
    if (width <= 0 || height <= 0 || maxval != 255)
    {
        error = "bad PPM header (size or maxval)";
        return false;
    }
    file.get();  // the single whitespace after maxval
    std::vector<unsigned char> rgb(static_cast<std::size_t>(width) * height * 3);
    file.read(reinterpret_cast<char*>(rgb.data()),
        static_cast<std::streamsize>(rgb.size()));
    if (!file)
    {
        error = "truncated PPM payload";
        return false;
    }

    image.width = width;
    image.height = height;
    image.rgba.resize(static_cast<std::size_t>(width) * height * 4);
    for (std::size_t k = 0; k < static_cast<std::size_t>(width) * height; ++k)
    {
        image.rgba[k * 4 + 0] = rgb[k * 3 + 0];
        image.rgba[k * 4 + 1] = rgb[k * 3 + 1];
        image.rgba[k * 4 + 2] = rgb[k * 3 + 2];
        image.rgba[k * 4 + 3] = 255;
    }
    return true;
}

bool WritePpm(const std::string& path, const Image& image, std::string& error)
{
    std::ofstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot write " + path;
        return false;
    }
    file << "P6\n" << image.width << " " << image.height << "\n255\n";
    std::vector<unsigned char> rgb(static_cast<std::size_t>(image.width) *
        image.height * 3);
    for (std::size_t k = 0; k < static_cast<std::size_t>(image.width) * image.height;
         ++k)
    {
        rgb[k * 3 + 0] = image.rgba[k * 4 + 0];
        rgb[k * 3 + 1] = image.rgba[k * 4 + 1];
        rgb[k * 3 + 2] = image.rgba[k * 4 + 2];
    }
    file.write(reinterpret_cast<const char*>(rgb.data()),
        static_cast<std::streamsize>(rgb.size()));
    return file.good();
}

// Deterministic noise: xorshift32 + Box-Muller. A statistical library would be
// a dependency for two lines of math, and the seed is what makes a run
// repeatable.
struct Noise
{
    unsigned int state = 0x9e3779b9u;

    explicit Noise(unsigned int seed) : state(seed != 0 ? seed : 0x9e3779b9u) {}

    unsigned int Next()
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    double Gaussian()
    {
        double u1 = (Next() + 1.0) / 4294967297.0;
        double u2 = (Next() + 1.0) / 4294967297.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

void AddNoise(Image& image, double sigma, unsigned int seed)
{
    Noise noise(seed);
    for (std::size_t k = 0; k < static_cast<std::size_t>(image.width) * image.height;
         ++k)
    {
        for (int c = 0; c < 3; ++c)
        {
            const double value = image.rgba[k * 4 + c] + noise.Gaussian() * sigma;
            image.rgba[k * 4 + c] = static_cast<unsigned char>(
                std::clamp(value, 0.0, 255.0) + 0.5);
        }
    }
}

// Nearest-neighbour enlargement, so a source panel can sit next to a
// super-resolved one without inventing detail that the model did not produce.
void UpscaleNearest(const Image& source, int scale, Image& destination)
{
    destination.width = source.width * scale;
    destination.height = source.height * scale;
    destination.rgba.resize(static_cast<std::size_t>(destination.width) *
        destination.height * 4);
    for (int y = 0; y < destination.height; ++y)
    {
        const unsigned char* sourceRow = source.row(y / scale);
        unsigned char* row = destination.row(y);
        for (int x = 0; x < destination.width; ++x)
            std::memcpy(row + static_cast<std::size_t>(x) * 4,
                sourceRow + static_cast<std::size_t>(x / scale) * 4, 4);
    }
}

// Three panels side by side: clean, input (noisy), result.
bool WriteTriptych(const std::string& path, const Image& clean,
    const Image& input, const Image& result, std::string& error)
{
    const int panelWidth = result.width;
    const int panelHeight = result.height;
    const int gap = 4;
    Image sheet;
    sheet.width = panelWidth * 3 + gap * 2;
    sheet.height = panelHeight;
    sheet.rgba.assign(static_cast<std::size_t>(sheet.width) * sheet.height * 4, 0);
    for (std::size_t k = 0; k < static_cast<std::size_t>(sheet.width) * sheet.height;
         ++k)
        sheet.rgba[k * 4 + 3] = 255;

    const Image* panels[3] = { &clean, &input, &result };
    for (int panel = 0; panel < 3; ++panel)
    {
        const Image& source = *panels[panel];
        if (source.width != panelWidth || source.height != panelHeight)
        {
            error = "panel size mismatch";
            return false;
        }
        for (int y = 0; y < panelHeight; ++y)
        {
            std::memcpy(sheet.row(y) +
                    static_cast<std::size_t>(panel * (panelWidth + gap)) * 4,
                source.row(y), static_cast<std::size_t>(panelWidth) * 4);
        }
    }
    return WritePpm(path, sheet, error);
}

double Psnr(const Image& reference, const Image& candidate)
{
    if (reference.width != candidate.width || reference.height != candidate.height)
        return 0.0;
    double sum = 0.0;
    const std::size_t pixels =
        static_cast<std::size_t>(reference.width) * reference.height;
    for (std::size_t k = 0; k < pixels; ++k)
    {
        for (int c = 0; c < 3; ++c)
        {
            const double delta = static_cast<double>(reference.rgba[k * 4 + c]) -
                static_cast<double>(candidate.rgba[k * 4 + c]);
            sum += delta * delta;
        }
    }
    const double mse = sum / (static_cast<double>(pixels) * 3.0);
    if (mse <= 0.0)
        return 99.0;
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

struct Counts
{
    std::size_t bytes = 0;
    std::size_t firstDifference = 0;
};

Counts ComparePixels(const Image& reference, const Image& candidate)
{
    Counts counts;
    const std::size_t common = std::min(reference.rgba.size(), candidate.rgba.size());
    for (std::size_t k = 0; k < common; ++k)
    {
        if (reference.rgba[k] == candidate.rgba[k])
            continue;
        if (counts.bytes == 0)
            counts.firstDifference = k;
        ++counts.bytes;
    }
    return counts;
}

int ScaleOf(uint32_t opcode, const ImageAI::ModelSpec& model)
{
    if (opcode != IVP_OP_AI_SUPERRES)
        return 1;
    return model.scale > 0 ? model.scale : 2;
}

// One invoke over the whole image: the reference every tiled pass is measured
// against. A model whose receptive field is wider than the image still has to
// produce something, which is why this is not bounded by the tile size.
bool RunWhole(uint32_t opcode, const IvpAiConfig& config,
    const ImageAI::ModelSpec& model, ImageAI::AiBackend& backend, const Image& input,
    int scale, Image& out, double& milliseconds, std::string& error)
{
    out.width = input.width * scale;
    out.height = input.height * scale;
    out.rgba.assign(static_cast<std::size_t>(out.width) * out.height * 4, 0);
    const auto start = std::chrono::steady_clock::now();
    const IvpStatus status = ImageAI::RunTile(opcode, config, model, backend,
        input.rgba.data(), input.width, input.height, input.width * 4, out.rgba.data(),
        out.width * 4, error);
    milliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return status == IVP_STATUS_OK;
}

// The host's contract, reproduced exactly: interior tiles with `halo` real pixels
// cut from the source, `overlap = -1` so the plugin does not pad again, and only
// the interior of each result copied back.
bool RunTiled(uint32_t opcode, const IvpAiConfig& config,
    const ImageAI::ModelSpec& model, ImageAI::AiBackend& backend, const Image& input,
    int scale, int tile, int halo, Image& out, int& tiles, double& tileMilliseconds,
    std::string& error)
{
    out.width = input.width * scale;
    out.height = input.height * scale;
    out.rgba.assign(static_cast<std::size_t>(out.width) * out.height * 4, 0);
    tiles = 0;
    double total = 0.0;

    for (int ty = 0; ty < input.height; ty += tile)
    {
        const int th = std::min(tile, input.height - ty);
        for (int tx = 0; tx < input.width; tx += tile)
        {
            const int tw = std::min(tile, input.width - tx);
            const int hx0 = std::max(0, tx - halo);
            const int hy0 = std::max(0, ty - halo);
            const int hw = std::min(input.width, tx + tw + halo) - hx0;
            const int hh = std::min(input.height, ty + th + halo) - hy0;

            std::vector<unsigned char> in(static_cast<std::size_t>(hw) * hh * 4);
            for (int y = 0; y < hh; ++y)
                std::memcpy(in.data() + static_cast<std::size_t>(y) * hw * 4,
                    input.row(hy0 + y) + static_cast<std::size_t>(hx0) * 4,
                    static_cast<std::size_t>(hw) * 4);

            const int outW = hw * scale;
            const int outH = hh * scale;
            std::vector<unsigned char> tileOut(static_cast<std::size_t>(outW) * outH * 4);
            error.clear();
            const auto tileStart = std::chrono::steady_clock::now();
            const IvpStatus status = ImageAI::RunTile(opcode, config, model, backend,
                in.data(), hw, hh, hw * 4, tileOut.data(), outW * 4, error);
            if (status != IVP_STATUS_OK)
            {
                error = "tile (" + std::to_string(tx) + "," + std::to_string(ty) +
                    ") failed: " + error;
                return false;
            }
            total += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tileStart).count();
            ++tiles;

            const int srcX = (tx - hx0) * scale;
            const int srcY = (ty - hy0) * scale;
            for (int y = 0; y < th * scale; ++y)
                std::memcpy(out.row(ty * scale + y) +
                        static_cast<std::size_t>(tx * scale) * 4,
                    tileOut.data() + (static_cast<std::size_t>(srcY + y) * outW + srcX) * 4,
                    static_cast<std::size_t>(tw * scale) * 4);
        }
    }
    tileMilliseconds = total;
    return true;
}

struct Options
{
    std::string in;
    std::string out = ".";
    std::string op = "denoise";
    std::string model;
    std::string backend = "cpu";
    int tile = 0;
    int halo = -1;
    double sigma = 0.0;
    unsigned int seed = 1;
    bool scanHalo = false;
    bool allModels = false;
};

bool IsKnownOp(const std::string& op)
{
    return op == "denoise" || op == "superres" || op == "restore";
}

bool ParseArgs(int argc, char** argv, Options& options)
{
    for (int i = 1; i < argc; ++i)
    {
        const bool hasNext = (i + 1 < argc);
        if (std::strcmp(argv[i], "--in") == 0 && hasNext)
            options.in = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && hasNext)
            options.out = argv[++i];
        else if (std::strcmp(argv[i], "--op") == 0 && hasNext)
            options.op = argv[++i];
        else if (std::strcmp(argv[i], "--model") == 0 && hasNext)
            options.model = argv[++i];
        else if (std::strcmp(argv[i], "--backend") == 0 && hasNext)
            options.backend = argv[++i];
        else if (std::strcmp(argv[i], "--tile") == 0 && hasNext)
            options.tile = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--halo") == 0 && hasNext)
            options.halo = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--noise") == 0 && hasNext)
            options.sigma = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && hasNext)
            options.seed = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--scan-halo") == 0)
            options.scanHalo = true;
        else if (std::strcmp(argv[i], "--all-models") == 0)
            options.allModels = true;
        else
        {
            std::fprintf(stderr, "ai_compare: unknown argument %s\n", argv[i]);
            return false;
        }
    }
    if (options.in.empty())
    {
        std::fprintf(stderr, "ai_compare: --in <photo.ppm> is required\n");
        return false;
    }
    if (!IsKnownOp(options.op))
    {
        std::fprintf(stderr, "ai_compare: --op must be denoise, superres or restore\n");
        return false;
    }
    if (options.backend != "cpu" && options.backend != "dml" && options.backend != "auto")
    {
        std::fprintf(stderr, "ai_compare: --backend must be cpu, dml or auto\n");
        return false;
    }
    return true;
}

int32_t BackendValue(const std::string& name)
{
    if (name == "dml")
        return IVP_AI_BACKEND_DML;
    if (name == "auto")
        return IVP_AI_BACKEND_AUTO;
    return IVP_AI_BACKEND_CPU;
}

uint32_t OpcodeOf(const std::string& op)
{
    if (op == "superres")
        return IVP_OP_AI_SUPERRES;
    if (op == "restore")
        return IVP_OP_AI_RESTORE;
    return IVP_OP_AI_DENOISE;
}

// The tile and halo a run should use: the caller's choice, else the manifest's,
// else the plugin's own defaults.
void ResolvePlan(const Options& options, const ImageAI::ModelSpec& model,
    const Image& input, int& tile, int& halo)
{
    tile = options.tile > 0 ? options.tile
        : (model.tileSize > 0 ? static_cast<int>(model.tileSize) : 256);
    if (tile > input.width)
        tile = input.width;
    if (tile > input.height)
        tile = input.height;
    halo = options.halo >= 0 ? options.halo : static_cast<int>(model.overlap);
    if (halo > tile / 2)
        halo = tile / 2;
    if (halo < 0)
        halo = 0;
}

// How much halo the weight really needs. Zero is a legitimate answer for a model
// that only reads its own pixel, so the scan starts there instead of at one.
int ScanHalo(uint32_t opcode, const IvpAiConfig& config,
    const ImageAI::ModelSpec& model, ImageAI::AiBackend& backend, const Image& input,
    int scale, int tile, int maxHalo, const Image& whole, std::string& error)
{
    for (int halo = 0; halo <= maxHalo; ++halo)
    {
        Image tiled;
        int tiles = 0;
        double tileMs = 0.0;
        if (!RunTiled(opcode, config, model, backend, input, scale, tile, halo, tiled,
                tiles, tileMs, error))
        {
            std::fprintf(stderr, "ai_compare: %s\n", error.c_str());
            return -1;
        }
        const Counts counts = ComparePixels(whole, tiled);
        std::printf("  halo %2d: %d tile(s), %llu byte(s) differ%s\n", halo, tiles,
            static_cast<unsigned long long>(counts.bytes),
            counts.bytes == 0 ? "  <- seamless" : "");
        if (counts.bytes == 0)
            return halo;
    }
    return -1;
}

} // namespace

int main(int argc, char** argv)
{
    Options options;
    if (!ParseArgs(argc, argv, options))
        return 2;

    std::string error;
    Image clean;
    if (!ReadPpm(options.in, clean, error))
    {
        std::fprintf(stderr, "ai_compare: %s\n", error.c_str());
        return 2;
    }

    ImageAI::ModelRegistry registry;
    const std::string models = ImageAI::ModelsDirectory();
    if (!registry.LoadFromDirectory(models, error))
    {
        std::fprintf(stderr, "ai_compare: %s (%s)\n", error.c_str(), models.c_str());
        return 3;
    }

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    const uint32_t backends = backend->SupportedBackends();
    if ((backends & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::fprintf(stderr, "ai_compare: this build has no cpu backend\n");
        return 3;
    }

    Image input = clean;
    if (options.sigma > 0.0)
        AddNoise(input, options.sigma, options.seed);

    // --- every model, every op it declares, one table -----------------------
    if (options.allModels)
    {
        std::printf("image    : %s %dx%d\n", options.in.c_str(), clean.width, clean.height);
        std::printf("backends : 0x%x (requested %s)\n", backends, options.backend.c_str());
        std::printf("%-24s %-9s %5s %6s %5s %5s %8s %8s %s\n", "model", "op", "scale",
            "tile", "halo", "tiles", "whole_ms", "tile_ms", "tiling");
        int failures = 0;
        int rows = 0;
        for (const ImageAI::ModelSpec& model : registry.All())
        {
            if (!model.installed)
                continue;
            const uint32_t ops[3] = { IVP_OP_AI_SUPERRES, IVP_OP_AI_RESTORE,
                IVP_OP_AI_DENOISE };
            const char* const names[3] = { "superres", "restore", "denoise" };
            for (int k = 0; k < 3; ++k)
            {
                if ((model.opMask & IVP_CAP_BIT(ops[k])) == 0)
                    continue;
                ImageAI::ModelSpec local = model;
                error.clear();
                const int scale = ScaleOf(ops[k], local);
                if (ops[k] == IVP_OP_AI_SUPERRES && scale <= 0)
                {
                    std::printf("%-24s %-9s (no scale in the manifest)\n",
                        local.id.c_str(), names[k]);
                    ++failures;
                    continue;
                }
                int tile = 0;
                int halo = 0;
                ResolvePlan(options, local, input, tile, halo);

                IvpAiConfig config{};
                config.struct_size = sizeof(IvpAiConfig);
                config.enabled = 1;
                config.backend = BackendValue(options.backend);
                config.scale = ops[k] == IVP_OP_AI_SUPERRES ? scale : 0;
                config.overlap = -1;

                Image whole;
                double wholeMs = 0.0;
                if (!RunWhole(ops[k], config, local, *backend, input, scale, whole,
                        wholeMs, error))
                {
                    std::printf("%-24s %-9s failed: %s\n", local.id.c_str(), names[k],
                        error.c_str());
                    ++failures;
                    continue;
                }
                Image tiled;
                int tiles = 0;
                double tileMs = 0.0;
                if (!RunTiled(ops[k], config, local, *backend, input, scale, tile, halo,
                        tiled, tiles, tileMs, error))
                {
                    std::printf("%-24s %-9s failed: %s\n", local.id.c_str(), names[k],
                        error.c_str());
                    ++failures;
                    continue;
                }
                const Counts counts = ComparePixels(whole, tiled);
                std::printf("%-24s %-9s %5d %6d %5d %5d %8.2f %8.2f %s\n",
                    local.id.c_str(), names[k], scale, tile, halo, tiles, wholeMs,
                    tiles > 0 ? tileMs / tiles : 0.0,
                    counts.bytes == 0 ? "exact" : "differs");
                ++rows;
                if (counts.bytes != 0)
                    ++failures;
            }
        }
        std::printf("summary  : %d row(s), %d failure(s)\n", rows, failures);
        return failures == 0 ? 0 : 6;
    }

    // --- one model, halo scan ------------------------------------------------
    if (options.scanHalo)
    {
        const uint32_t opcode = OpcodeOf(options.op);
        const ImageAI::ModelSpec* model = nullptr;
        for (const ImageAI::ModelSpec& candidate : registry.All())
        {
            if (!candidate.installed || (candidate.opMask & IVP_CAP_BIT(opcode)) == 0)
                continue;
            if (!options.model.empty() && candidate.id != options.model)
                continue;
            model = &candidate;
            break;
        }
        if (model == nullptr)
        {
            std::fprintf(stderr, "ai_compare: no usable model for %s in %s\n",
                options.op.c_str(), models.c_str());
            return 3;
        }

        const int scale = ScaleOf(opcode, *model);
        int tile = 0;
        int halo = 0;
        ResolvePlan(options, *model, input, tile, halo);
        // The scan owns the halo, so the manifest's value is only the upper bound
        // it is allowed to search.
        const int maxHalo = std::max<int>(halo, std::min(tile / 2, 16));

        IvpAiConfig config{};
        config.struct_size = sizeof(IvpAiConfig);
        config.enabled = 1;
        config.backend = BackendValue(options.backend);
        config.scale = opcode == IVP_OP_AI_SUPERRES ? scale : 0;
        config.overlap = -1;

        std::printf("image    : %s %dx%d\n", options.in.c_str(), clean.width, clean.height);
        std::printf("model    : %s scale=%d tile=%d, searching halo 0..%d\n",
            model->id.c_str(), scale, tile, maxHalo);

        Image whole;
        double wholeMs = 0.0;
        if (!RunWhole(opcode, config, *model, *backend, input, scale, whole, wholeMs,
                error))
        {
            std::fprintf(stderr, "ai_compare: whole-image run failed: %s\n", error.c_str());
            return 4;
        }
        std::printf("reference: whole %8.2f ms\n", wholeMs);

        const int found = ScanHalo(opcode, config, *model, *backend, input, scale, tile,
            maxHalo, whole, error);
        if (found < 0)
        {
            std::fprintf(stderr,
                "ai_compare: no halo up to %d makes the tiled pass exact; the manifest "
                "`overlap` is too small or the model has global context\n", maxHalo);
            return 6;
        }
        std::printf("result   : %s needs halo %d at tile %d\n", model->id.c_str(), found,
            tile);
        return 0;
    }

    // --- one model, one op: the recorded baseline ----------------------------
    const uint32_t opcode = OpcodeOf(options.op);
    const ImageAI::ModelSpec* model = nullptr;
    for (const ImageAI::ModelSpec& candidate : registry.All())
    {
        if (!candidate.installed || (candidate.opMask & IVP_CAP_BIT(opcode)) == 0)
            continue;
        if (!options.model.empty() && candidate.id != options.model)
            continue;
        model = &candidate;
        break;
    }
    if (model == nullptr)
    {
        std::fprintf(stderr, "ai_compare: no usable model for %s in %s\n",
            options.op.c_str(), models.c_str());
        return 3;
    }

    const int scale = ScaleOf(opcode, *model);
    int tile = 0;
    int halo = 0;
    ResolvePlan(options, *model, input, tile, halo);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = BackendValue(options.backend);
    config.precision = IVP_AI_PRECISION_AUTO;
    config.scale = opcode == IVP_OP_AI_SUPERRES ? scale : 0;
    // The halo below is cut from real pixels, so the plugin must not pad again.
    config.overlap = -1;

    std::printf("image    : %s %dx%d\n", options.in.c_str(), clean.width, clean.height);
    std::printf("model    : %s scale=%d tile=%d halo=%d (%s)\n", model->id.c_str(),
        model->scale, static_cast<int>(model->tileSize), static_cast<int>(model->overlap),
        model->license.c_str());
    std::printf("plan     : op %s, tile %d, halo %d, backend %s%s\n", options.op.c_str(),
        tile, halo, options.backend.c_str(),
        options.sigma > 0.0 ? ", noisy input" : ", clean input");
    if (options.sigma > 0.0)
        std::printf("noise    : sigma %.1f, seed %u\n", options.sigma, options.seed);

    Image whole;
    double wholeMs = 0.0;
    if (!RunWhole(opcode, config, *model, *backend, input, scale, whole, wholeMs, error))
    {
        std::fprintf(stderr, "ai_compare: whole-image run failed: %s\n", error.c_str());
        return 4;
    }

    Image tiled;
    int tiles = 0;
    double tileMs = 0.0;
    if (!RunTiled(opcode, config, *model, *backend, input, scale, tile, halo, tiled,
            tiles, tileMs, error))
    {
        std::fprintf(stderr, "ai_compare: %s\n", error.c_str());
        return 4;
    }
    const Counts counts = ComparePixels(whole, tiled);

    std::printf("timing   : whole %8.2f ms, tiled %8.2f ms in %d tile(s) "
        "(%.2f ms/tile)\n", wholeMs, tileMs, tiles,
        tiles > 0 ? tileMs / tiles : 0.0);
    if (counts.bytes == 0)
        std::printf("tiling   : tiled == whole, byte exact (%llu bytes)\n",
            static_cast<unsigned long long>(whole.rgba.size()));
    else
        std::printf("tiling   : %llu of %llu byte(s) differ, first at %llu\n",
            static_cast<unsigned long long>(counts.bytes),
            static_cast<unsigned long long>(whole.rgba.size()),
            static_cast<unsigned long long>(counts.firstDifference));

    if (options.sigma > 0.0 && scale == 1)
        std::printf("psnr     : noisy %.2f dB -> result %.2f dB (vs clean)\n",
            Psnr(clean, input), Psnr(clean, whole));

    std::error_code code;
    fs::create_directories(options.out, code);
    const fs::path dir(options.out);
    const std::string prefix = options.op;
    Image sheetClean;
    if (scale > 1)
        UpscaleNearest(clean, scale, sheetClean);
    else
        sheetClean = clean;
    Image sheetInput;
    if (scale > 1)
        UpscaleNearest(input, scale, sheetInput);
    else
        sheetInput = input;

    bool written = true;
    written = written && WritePpm((dir / (prefix + "-input.ppm")).string(), input, error);
    written = written && WritePpm((dir / (prefix + "-result.ppm")).string(), whole, error);
    written = written && WriteTriptych((dir / (prefix + "-compare.ppm")).string(),
        sheetClean, sheetInput, whole, error);
    if (!written)
    {
        std::fprintf(stderr, "ai_compare: %s\n", error.c_str());
        return 5;
    }
    std::printf("wrote    : %s, %s, %s\n",
        (dir / (prefix + "-input.ppm")).string().c_str(),
        (dir / (prefix + "-result.ppm")).string().c_str(),
        (dir / (prefix + "-compare.ppm")).string().c_str());
    return counts.bytes == 0 ? 0 : 6;
}
