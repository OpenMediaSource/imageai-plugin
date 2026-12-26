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
//   ai_compare --in photo.ppm [--out DIR] [--op denoise|superres] [--model ID]
//              [--tile N] [--halo N] [--noise SIGMA] [--seed N]
//
// --noise adds Gaussian noise (sigma in 8-bit levels, deterministic per --seed)
// and then compares the result against the *clean* source, so the printed PSNR
// pair is "noisy vs clean" and "denoised vs clean": the second must be higher.
// Without --noise the run only checks tiling and timing.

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

struct Options
{
    std::string in;
    std::string out = ".";
    std::string op = "denoise";
    std::string model;
    int tile = 0;
    int halo = -1;
    double sigma = 0.0;
    unsigned int seed = 1;
};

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
        else if (std::strcmp(argv[i], "--tile") == 0 && hasNext)
            options.tile = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--halo") == 0 && hasNext)
            options.halo = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--noise") == 0 && hasNext)
            options.sigma = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && hasNext)
            options.seed = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 10));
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
    if (options.op != "denoise" && options.op != "superres")
    {
        std::fprintf(stderr, "ai_compare: --op must be denoise or superres\n");
        return false;
    }
    return true;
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
    const uint32_t opcode =
        options.op == "denoise" ? IVP_OP_AI_DENOISE : IVP_OP_AI_SUPERRES;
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

    std::unique_ptr<ImageAI::AiBackend> backend = ImageAI::CreateAiBackend();
    if ((backend->SupportedBackends() & (1u << IVP_AI_BACKEND_CPU)) == 0)
    {
        std::fprintf(stderr, "ai_compare: this build has no cpu backend\n");
        return 3;
    }

    const int scale = options.op == "superres"
        ? (model->scale > 0 ? model->scale : 2) : 1;
    int tile = options.tile > 0 ? options.tile
        : (model->tileSize > 0 ? static_cast<int>(model->tileSize) : 256);
    if (tile > clean.width)
        tile = clean.width;
    if (tile > clean.height)
        tile = clean.height;
    int halo = options.halo >= 0 ? options.halo : static_cast<int>(model->overlap);
    if (halo > tile / 2)
        halo = tile / 2;
    if (halo < 0)
        halo = 0;

    Image input = clean;
    if (options.sigma > 0.0)
        AddNoise(input, options.sigma, options.seed);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = IVP_AI_BACKEND_CPU;
    config.precision = IVP_AI_PRECISION_AUTO;
    config.scale = options.op == "superres" ? scale : 0;
    // The halo below is cut from real pixels, so the plugin must not pad again.
    config.overlap = -1;

    std::printf("image    : %s %dx%d\n", options.in.c_str(), clean.width, clean.height);
    std::printf("model    : %s scale=%d tile=%d halo=%d (%s)\n", model->id.c_str(),
        model->scale, static_cast<int>(model->tileSize), static_cast<int>(model->overlap),
        model->license.c_str());
    std::printf("plan     : op %s, tile %d, halo %d%s\n", options.op.c_str(), tile,
        halo, options.sigma > 0.0 ? ", noisy input" : ", clean input");
    if (options.sigma > 0.0)
        std::printf("noise    : sigma %.1f, seed %u\n", options.sigma, options.seed);

    // 1. One invoke over the whole image: the reference the tiled pass must match.
    Image whole;
    whole.width = input.width * scale;
    whole.height = input.height * scale;
    whole.rgba.assign(static_cast<std::size_t>(whole.width) * whole.height * 4, 0);
    error.clear();
    const auto wholeStart = std::chrono::steady_clock::now();
    if (ImageAI::RunTile(opcode, config, *model, *backend, input.rgba.data(),
            input.width, input.height, input.width * 4, whole.rgba.data(),
            whole.width * 4, error) != IVP_STATUS_OK)
    {
        std::fprintf(stderr, "ai_compare: whole-image run failed: %s\n", error.c_str());
        return 4;
    }
    const double wholeMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wholeStart).count();

    // 2. Same image tile by tile, halo cut from the source, interior copied back
    // exactly the way ai_job does it.
    Image tiled = whole;
    std::fill(tiled.rgba.begin(), tiled.rgba.end(), 0);
    int tiles = 0;
    double tileMs = 0.0;
    const auto tiledStart = std::chrono::steady_clock::now();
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
            std::vector<unsigned char> out(static_cast<std::size_t>(outW) * outH * 4);
            error.clear();
            const auto tileStart = std::chrono::steady_clock::now();
            if (ImageAI::RunTile(opcode, config, *model, *backend, in.data(), hw, hh,
                    hw * 4, out.data(), outW * 4, error) != IVP_STATUS_OK)
            {
                std::fprintf(stderr, "ai_compare: tile (%d,%d) failed: %s\n", tx, ty,
                    error.c_str());
                return 4;
            }
            tileMs += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tileStart).count();
            ++tiles;

            const int srcX = (tx - hx0) * scale;
            const int srcY = (ty - hy0) * scale;
            for (int y = 0; y < th * scale; ++y)
                std::memcpy(tiled.row(ty * scale + y) +
                        static_cast<std::size_t>(tx * scale) * 4,
                    out.data() + (static_cast<std::size_t>(srcY + y) * outW + srcX) * 4,
                    static_cast<std::size_t>(tw * scale) * 4);
        }
    }
    const double tiledMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tiledStart).count();

    std::size_t firstDiff = 0;
    std::size_t diffs = 0;
    for (std::size_t k = 0; k < whole.rgba.size(); ++k)
    {
        if (whole.rgba[k] == tiled.rgba[k])
            continue;
        if (diffs == 0)
            firstDiff = k;
        ++diffs;
    }

    std::printf("timing   : whole %8.2f ms, tiled %8.2f ms in %d tile(s) "
        "(%.2f ms/tile)\n", wholeMs, tiledMs, tiles,
        tiles > 0 ? tileMs / tiles : 0.0);
    if (diffs == 0)
        std::printf("tiling   : tiled == whole, byte exact (%llu bytes)\n",
            static_cast<unsigned long long>(whole.rgba.size()));
    else
        std::printf("tiling   : %llu of %llu byte(s) differ, first at %llu\n",
            static_cast<unsigned long long>(diffs),
            static_cast<unsigned long long>(whole.rgba.size()),
            static_cast<unsigned long long>(firstDiff));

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
    return diffs == 0 ? 0 : 6;
}
