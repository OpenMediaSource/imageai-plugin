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
//              [--model ID] [--tile N] [--halo N] [--vram MB] [--noise SIGMA]
//              [--seed N] [--backend cpu|dml|auto] [--gt truth.ppm]
//              [--max-step N] [--no-whole]
//   ai_compare --in photo.ppm --scan-halo [--tile N] [--model ID] [--max-step N]
//   ai_compare --in photo.ppm --all-models [--backend ...]
//   ai_compare --synth 96x64 --all-models [--vram MB]
//   ai_compare --self-test
//
// --synth WxH replaces --in with a deterministic gradient-and-checker pattern. It
// exists for ctest: the all-models table is where the budget column and its shrunk
// plan show up, and gating it should not require committing a photograph.
//
// --noise adds Gaussian noise (sigma in 8-bit levels, deterministic per --seed)
// and then compares the result against the *clean* source, so the printed PSNR
// pair is "noisy vs clean" and "denoised vs clean": the second must be higher.
// Without --noise the run only checks tiling and timing.
//
// A super-resolution run prints PSNR and SSIM against the truth, next to nearest
// and bicubic computed from the same input - a model that cannot beat bicubic has
// no reason to ship. Truth comes from --gt, or, when there is none, from closing
// the loop: the source is box-downscaled by the model's factor, and the original
// becomes the answer. That number is comparable to any published table; --gt is
// there for the case where a real degradation pair exists.
//
// --scan-halo answers "how much halo does this weight actually need?": it walks
// the halo from 0 upwards and stops at the first value whose tiled pass matches
// the untiled one byte for byte. That number is what belongs in the manifest's
// `overlap`, and guessing it too high pays for pixels nobody reads.
//
// --max-step N relaxes what "matches" means, for weights that cannot be byte
// exact: 8-bit quantisation makes a 1:1 denoising pass differ from the whole one
// by rounding. The comparison then also prints the worst and mean difference in
// 8-bit steps, and a run whose worst step is within N exits 0 instead of 6, so a
// seam threshold can be a ctest instead of a number read off a screenshot. It
// applies to --scan-halo too, where it finds the first halo that is good enough.
//
// --inset N narrows the comparison to the interior: the N-pixel band along each
// border is excluded. That band is exactly where the tiler's replicated padding
// lands, so with `--inset` equal to the halo the reported difference is seam, not
// "the model saw mirrored edges". Without it a single-tile run reports padding as
// if it were a seam (SCUNet: worst 19 step at 128x128 with one tile, 0.5 at 512
// with sixteen).
//
// --no-whole drops the reference pass and keeps only the tiled one. The two
// numbers it costs are the seam comparison and the "tiled vs whole" timing ratio;
// the two it buys are the runs where the whole image cannot be handed to the
// model at all: an attention model at 4K and a 4x export whose output buffer
// alone would be gigabytes. Nothing is judged in that mode, so it exits 0 and
// says `n/a (--no-whole)` instead of claiming a pass.
//
// --all-models is the same check for every installed model and every op it
// declares, as one table: the per-model seam guarantee, in one command. Add
// --vram and the table grows one `budget` column - `64->28` when the plan had to
// be cut, `no fit` when the model cannot be shrunk at all - so which weights
// survive a small card is one glance instead of one run per candidate.
//
// A single-model run also prints `peak`: this process's working-set high-water mark
// with its scope in words. With `--no-whole` that is the tile cost and the manifest
// line next to it says how much headroom `vram_mb` leaves; with the reference pass
// included it is that pass, and the line says so rather than letting a whole-image
// peak be copied into a per-tile estimate.
//
// --vram MB is the host's budget, and it caps the tile: the manifest's `vram_mb`
// is the model's estimate at its own `tile`, so the activations scale with area and
// a smaller budget yields a smaller tile. The plugin refuses a tile above that
// limit (with the largest that would fit) instead of letting the runtime run out;
// this tool, standing in for the host, takes the answer and shrinks the tile
// instead of failing - the same pixels, in more tiles - and prints the shrink.
// Only when there is nothing to shrink to (a fixed-shape canvas, a minimum tile
// above the budget) does the run end on the plugin's refusal.
//
// Quality is reported as four numbers, not one. PSNR and SSIM say "how close to
// the truth"; MS-SSIM and GMSD say "how much of the structure survived", and
// they are the ones a perceptual model is judged on - Real-ESRGAN is expected to
// lose PSNR to bicubic and win MS-SSIM/GMSD, and a table that only had the first
// two would report that as a plain regression.
//
// --self-test checks those four metrics against synthetic inputs whose answer is
// known (identity, graded blur, exact round trip, undersized image) and needs
// neither a photograph nor a model: a metric that is only plausible will end up
// in a decision, so it has to be able to fail.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <psapi.h>
#endif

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

// A deterministic pattern for the runs that need *an* image but not a photograph:
// ctest drives the all-models table from it, so the budget column and the `no fit`
// row are gated without committing a PPM. The content is a diagonal gradient plus a
// fixed-offset checker, so a tiling seam or a transposed axis shows up in the byte
// counts instead of hiding inside flat grey.
Image SynthImage(int width, int height)
{
    Image image;
    image.width = std::max(1, width);
    image.height = std::max(1, height);
    image.rgba.resize(static_cast<std::size_t>(image.width) * image.height * 4);
    for (int y = 0; y < image.height; ++y)
    {
        unsigned char* pixel = image.row(y);
        for (int x = 0; x < image.width; ++x, pixel += 4)
        {
            const int check = ((x / 8) + (y / 8)) & 1;
            pixel[0] = static_cast<unsigned char>((x * 255 / image.width) ^ (check ? 0x40 : 0));
            pixel[1] = static_cast<unsigned char>((y * 255 / image.height) ^ (check ? 0x40 : 0));
            pixel[2] = static_cast<unsigned char>(((x + y) * 255 / (image.width + image.height)));
            pixel[3] = 255;
        }
    }
    return image;
}

// The manifest's `vram_mb` is a measurement, not an inheritance, and the number
// that belongs there is this process's peak working set from a tiled-only run.
// Reading it from outside used to work - a PowerShell loop that started the tool,
// refreshed the process object every 200 ms and kept the largest
// `PeakWorkingSet64` - but that loop has to be written per machine, and its first
// version reported 5 MB because the process object it polled was the snapshot
// taken at start: a wrong number that still looks like a measurement. So the tool
// reads its own high-water mark and prints it with the scope attached, because a
// peak that includes the whole-image pass is not the tile cost.
std::size_t PeakWorkingSetBytes()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) == 0)
        return 0;
    return static_cast<std::size_t>(counters.PeakWorkingSetSize);
#elif defined(__linux__)
    // VmHWM is the same high-water mark, in kB, and reading it costs one file.
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key)
    {
        if (key != "VmHWM:")
            continue;
        std::size_t kilobytes = 0;
        status >> kilobytes;
        return kilobytes * 1024;
    }
    return 0;
#else
    return 0;
#endif
}

// The input is either a file or, when `--synth` was given, the generated pattern.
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

// Separable Gaussian blur, borders clamped. Only the self-test uses it, to turn
// a sharp reference into a graded series of degradations whose metric ordering
// is known in advance.
void Blur(Image& image, double sigma)
{
    const int radius = std::max(1, static_cast<int>(std::ceil(sigma * 3.0)));
    std::vector<double> kernel(static_cast<std::size_t>(radius) * 2 + 1);
    double total = 0.0;
    for (int k = -radius; k <= radius; ++k)
    {
        const double weight = std::exp(-(k * k) / (2.0 * sigma * sigma));
        kernel[static_cast<std::size_t>(k + radius)] = weight;
        total += weight;
    }
    for (double& weight : kernel)
        weight /= total;

    Image temporary = image;
    for (int y = 0; y < image.height; ++y)
    {
        for (int x = 0; x < image.width; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                double sum = 0.0;
                for (int k = -radius; k <= radius; ++k)
                {
                    const int sx = std::clamp(x + k, 0, image.width - 1);
                    sum += temporary.row(y)[static_cast<std::size_t>(sx) * 4 + c] *
                        kernel[static_cast<std::size_t>(k + radius)];
                }
                image.row(y)[static_cast<std::size_t>(x) * 4 + c] = static_cast<unsigned char>(
                    std::clamp(sum, 0.0, 255.0) + 0.5);
            }
        }
    }
    for (int y = 0; y < image.height; ++y)
    {
        for (int x = 0; x < image.width; ++x)
        {
            for (int c = 0; c < 3; ++c)
            {
                double sum = 0.0;
                for (int k = -radius; k <= radius; ++k)
                {
                    const int sy = std::clamp(y + k, 0, image.height - 1);
                    sum += temporary.row(sy)[static_cast<std::size_t>(x) * 4 + c] *
                        kernel[static_cast<std::size_t>(k + radius)];
                }
                image.row(y)[static_cast<std::size_t>(x) * 4 + c] = static_cast<unsigned char>(
                    std::clamp(sum, 0.0, 255.0) + 0.5);
            }
        }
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

// PSNR alone cannot judge an upscaler: a model that leaves edges soft scores
// better on MSE than one that restores them, because MSE rewards blur. SSIM
// compares local mean/variance/covariance instead, so structure that came back
// counts and structure that was smeared does not. Both are reported for that
// reason - a run where PSNR drops while SSIM rises is a real, expected outcome.
//
// All three metrics below work on luma only, as the SSIM literature does: a
// chroma shift is not what these numbers are about.
std::vector<double> LumaPlane(const Image& image)
{
    std::vector<double> plane(static_cast<std::size_t>(image.width) * image.height);
    for (std::size_t k = 0; k < plane.size(); ++k)
    {
        plane[k] = 0.299 * image.rgba[k * 4 + 0] +
            0.587 * image.rgba[k * 4 + 1] + 0.114 * image.rgba[k * 4 + 2];
    }
    return plane;
}

// Mean of the 8x8 / stride-4 SSIM terms over one plane. `ssim` is the canonical
// luminance x contrast-structure product; `cs` is the contrast-structure part
// alone, which MS-SSIM needs at every scale except the coarsest.
//
// Constants are the usual ones for 8-bit input (K1 = 0.01, K2 = 0.03, L = 255),
// and the window is clamped at the borders so small images still produce windows.
void PlaneTerms(const std::vector<double>& reference, const std::vector<double>& candidate,
    int width, int height, double& ssim, double& cs)
{
    constexpr int kWindow = 8;
    constexpr int kStride = 4;
    constexpr double kC1 = 6.5025;    // (0.01 * 255)^2
    constexpr double kC2 = 58.5225;   // (0.03 * 255)^2
    double ssimTotal = 0.0;
    double csTotal = 0.0;
    int windows = 0;
    for (int y0 = 0; y0 < height; y0 += kStride)
    {
        const int yBegin = std::min(y0, std::max(0, height - kWindow));
        const int yEnd = std::min(height, yBegin + kWindow);
        for (int x0 = 0; x0 < width; x0 += kStride)
        {
            const int xBegin = std::min(x0, std::max(0, width - kWindow));
            const int xEnd = std::min(width, xBegin + kWindow);
            double sumRef = 0.0;
            double sumCand = 0.0;
            double sumRefRef = 0.0;
            double sumCandCand = 0.0;
            double sumRefCand = 0.0;
            int count = 0;
            for (int y = yBegin; y < yEnd; ++y)
            {
                const std::size_t row = static_cast<std::size_t>(y) * width;
                for (int x = xBegin; x < xEnd; ++x)
                {
                    const double a = reference[row + x];
                    const double b = candidate[row + x];
                    sumRef += a;
                    sumCand += b;
                    sumRefRef += a * a;
                    sumCandCand += b * b;
                    sumRefCand += a * b;
                    ++count;
                }
            }
            if (count == 0)
                continue;
            const double n = static_cast<double>(count);
            const double meanRef = sumRef / n;
            const double meanCand = sumCand / n;
            const double varRef = sumRefRef / n - meanRef * meanRef;
            const double varCand = sumCandCand / n - meanCand * meanCand;
            const double covar = sumRefCand / n - meanRef * meanCand;
            const double luminance = (2.0 * meanRef * meanCand + kC1) /
                (meanRef * meanRef + meanCand * meanCand + kC1);
            const double structure = (2.0 * covar + kC2) / (varRef + varCand + kC2);
            if (!std::isfinite(luminance) || !std::isfinite(structure))
                continue;
            ssimTotal += luminance * structure;
            csTotal += structure;
            ++windows;
        }
    }
    ssim = windows > 0 ? ssimTotal / windows : 0.0;
    cs = windows > 0 ? csTotal / windows : 0.0;
}

double Ssim(const Image& reference, const Image& candidate)
{
    if (reference.width != candidate.width || reference.height != candidate.height)
        return 0.0;
    double ssim = 0.0;
    double cs = 0.0;
    PlaneTerms(LumaPlane(reference), LumaPlane(candidate), reference.width,
        reference.height, ssim, cs);
    return ssim;
}

// 2x2 mean, borders clamped: the reduction MS-SSIM applies between scales. Kept
// separate from BoxDownscale on purpose - that one works on RGBA for the closed
// loop, this one has to stay in the plane the metrics live in.
void HalvePlane(const std::vector<double>& source, int width, int height,
    std::vector<double>& destination, int& destinationWidth, int& destinationHeight)
{
    destinationWidth = std::max(1, width / 2);
    destinationHeight = std::max(1, height / 2);
    destination.assign(static_cast<std::size_t>(destinationWidth) * destinationHeight, 0.0);
    for (int y = 0; y < destinationHeight; ++y)
    {
        for (int x = 0; x < destinationWidth; ++x)
        {
            double sum = 0.0;
            int count = 0;
            for (int dy = 0; dy < 2; ++dy)
            {
                const int sy = std::min(height - 1, y * 2 + dy);
                for (int dx = 0; dx < 2; ++dx)
                {
                    const int sx = std::min(width - 1, x * 2 + dx);
                    sum += source[static_cast<std::size_t>(sy) * width + sx];
                    ++count;
                }
            }
            destination[static_cast<std::size_t>(y) * destinationWidth + x] = sum / count;
        }
    }
}

// A metric that could not be computed is not a zero: it prints as n/a so nobody
// reads "0.0000" as "this model destroyed the image".
//
// Rotating buffers so several values can share one printf call: a std::string
// passed through ... is undefined behaviour, and the table prints five at once.
const char* MetricText(double value, int decimals)
{
    static thread_local char buffers[8][32];
    static thread_local int slot = 0;
    slot = (slot + 1) % 8;
    char* buffer = buffers[slot];
    if (!std::isfinite(value))
        std::snprintf(buffer, sizeof(buffers[0]), "%s", "n/a");
    else
        std::snprintf(buffer, sizeof(buffers[0]), decimals == 2 ? "%.2f" : "%.4f", value);
    return buffer;
}

// MS-SSIM (Wang 2003): five scales, contrast-structure multiplied across the
// first four, luminance x contrast-structure at the coarsest. It exists here
// because single-scale SSIM is dominated by local mean/variance at one
// resolution, which is exactly the axis a super-resolution model moves along:
// texture it invents reads as structure at fine scale and as noise at coarse.
//
// A small image cannot supply five scales. Rather than pad and invent detail,
// the scales that exist are used and their weights renormalised; `scales` says
// how many were available so the number can be read with that in mind.
//
// Returns NaN when the input is smaller than one SSIM window, which is not a
// quality of zero and must not be printed as one.
double MsSsim(const Image& reference, const Image& candidate, int& scales)
{
    scales = 0;
    if (reference.width != candidate.width || reference.height != candidate.height)
        return std::numeric_limits<double>::quiet_NaN();
    // Below 32 px only two scales fit, and a 2-scale MS-SSIM is single-scale SSIM
    // wearing a different name. Reporting n/a is the honest answer.
    if (reference.width < 32 || reference.height < 32)
        return std::numeric_limits<double>::quiet_NaN();
    constexpr int kWindow = 8;
    constexpr double kWeights[5] = { 0.0448, 0.2856, 0.3001, 0.2363, 0.1333 };

    std::vector<double> refPlane = LumaPlane(reference);
    std::vector<double> candPlane = LumaPlane(candidate);
    int width = reference.width;
    int height = reference.height;

    std::vector<double> ssimAt;
    std::vector<double> csAt;
    while (scales < 5 && width >= kWindow && height >= kWindow)
    {
        double ssim = 0.0;
        double cs = 0.0;
        PlaneTerms(refPlane, candPlane, width, height, ssim, cs);
        ssimAt.push_back(ssim);
        csAt.push_back(cs);
        ++scales;
        if (scales == 5)
            break;
        std::vector<double> nextRef;
        std::vector<double> nextCand;
        int nextWidth = 0;
        int nextHeight = 0;
        HalvePlane(refPlane, width, height, nextRef, nextWidth, nextHeight);
        HalvePlane(candPlane, width, height, nextCand, nextWidth, nextHeight);
        refPlane.swap(nextRef);
        candPlane.swap(nextCand);
        width = nextWidth;
        height = nextHeight;
    }
    if (scales == 0)
        return std::numeric_limits<double>::quiet_NaN();

    double weightSum = 0.0;
    for (int k = 0; k < scales; ++k)
        weightSum += kWeights[k];
    double product = 1.0;
    for (int k = 0; k < scales; ++k)
    {
        const double term = k + 1 == scales ? ssimAt[k] : csAt[k];
        // A negative term has no real power; clamping keeps the product defined
        // instead of turning it into NaN, and only happens on noise-level input.
        product *= std::pow(std::max(term, 0.0), kWeights[k] / weightSum);
    }
    return product;
}

// Sobel magnitude, borders clamped.
std::vector<double> GradientMagnitude(const std::vector<double>& plane, int width, int height)
{
    std::vector<double> gradient(plane.size(), 0.0);
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(width - 1, x + 1);
            const int ym = std::max(0, y - 1);
            const int yp = std::min(height - 1, y + 1);
            const std::size_t rowM = static_cast<std::size_t>(ym) * width;
            const std::size_t row0 = static_cast<std::size_t>(y) * width;
            const std::size_t rowP = static_cast<std::size_t>(yp) * width;
            const double gx = (plane[rowM + xp] + 2.0 * plane[row0 + xp] + plane[rowP + xp]) -
                (plane[rowM + xm] + 2.0 * plane[row0 + xm] + plane[rowP + xm]);
            const double gy = (plane[rowP + xm] + 2.0 * plane[rowP + x] + plane[rowP + xp]) -
                (plane[rowM + xm] + 2.0 * plane[rowM + x] + plane[rowM + xp]);
            gradient[row0 + x] = std::sqrt(gx * gx + gy * gy);
        }
    }
    return gradient;
}

// GMSD (Xue 2014): compare gradient magnitudes instead of intensities, then
// report how much that similarity varies across the image. Lower is better - a
// model that restores edges gains on this axis while losing on PSNR, which is the
// whole point of adding it. The constant is the paper's T = 170 for 8-bit input.
double Gmsd(const Image& reference, const Image& candidate, double& mean)
{
    mean = 0.0;
    if (reference.width != candidate.width || reference.height != candidate.height)
        return std::numeric_limits<double>::quiet_NaN();
    if (reference.width < 3 || reference.height < 3)
        return std::numeric_limits<double>::quiet_NaN();
    constexpr double kT = 170.0;
    const std::vector<double> refGradient = GradientMagnitude(LumaPlane(reference),
        reference.width, reference.height);
    const std::vector<double> candGradient = GradientMagnitude(LumaPlane(candidate),
        reference.width, reference.height);
    double sum = 0.0;
    double sumSquares = 0.0;
    for (std::size_t k = 0; k < refGradient.size(); ++k)
    {
        const double a = refGradient[k];
        const double b = candGradient[k];
        const double similarity = (2.0 * a * b + kT) / (a * a + b * b + kT);
        sum += similarity;
        sumSquares += similarity * similarity;
    }
    const double n = static_cast<double>(refGradient.size());
    mean = sum / n;
    const double variance = std::max(0.0, sumSquares / n - mean * mean);
    return std::sqrt(variance);
}


// Top-left region copy. A factor that does not divide the source leaves a few
// rows or columns the closed loop cannot reproduce (240x135 shrunk by 4 is
// 60x33, which comes back as 240x132), and refusing to measure at all throws
// away a usable number over a rounding artefact. Comparing the overlap is honest
// as long as the crop is printed with it.
Image CropTopLeft(const Image& source, int width, int height)
{
    Image cropped;
    cropped.width = std::min(width, source.width);
    cropped.height = std::min(height, source.height);
    cropped.rgba.resize(static_cast<std::size_t>(cropped.width) * cropped.height * 4);
    for (int y = 0; y < cropped.height; ++y)
    {
        std::memcpy(cropped.row(y), source.row(y),
            static_cast<std::size_t>(cropped.width) * 4);
    }
    return cropped;
}

// The closed loop a super-resolution number needs: a model cannot be compared
// with the photograph it was given, because the photograph *is* the answer. So
// the source is shrunk by the model's own factor and the original becomes the
// truth - the same degradation every published super-resolution table uses, and
// the only one that is available without a dataset.
//
// Box averaging rather than a fancy kernel on purpose: it is what "the image the
// user has is a 2x-downscaled version of something sharper" actually looks like,
// and its spectral folding is what makes the task hard.
void BoxDownscale(const Image& source, int factor, Image& destination)
{
    if (factor <= 1)
    {
        destination = source;
        return;
    }
    destination.width = std::max(1, source.width / factor);
    destination.height = std::max(1, source.height / factor);
    destination.rgba.resize(static_cast<std::size_t>(destination.width) *
        destination.height * 4);
    for (int y = 0; y < destination.height; ++y)
    {
        unsigned char* row = destination.row(y);
        for (int x = 0; x < destination.width; ++x)
        {
            int sums[3] = { 0, 0, 0 };
            int count = 0;
            for (int dy = 0; dy < factor; ++dy)
            {
                const int sy = std::min(source.height - 1, y * factor + dy);
                const unsigned char* sourceRow = source.row(sy);
                for (int dx = 0; dx < factor; ++dx)
                {
                    const int sx = std::min(source.width - 1, x * factor + dx);
                    for (int c = 0; c < 3; ++c)
                        sums[c] += sourceRow[static_cast<std::size_t>(sx) * 4 + c];
                    ++count;
                }
            }
            for (int c = 0; c < 3; ++c)
                row[static_cast<std::size_t>(x) * 4 + c] =
                    static_cast<unsigned char>((sums[c] + count / 2) / std::max(1, count));
            row[static_cast<std::size_t>(x) * 4 + 3] = 255;
        }
    }
}

double CubicWeight(double distance)
{
    // Catmull-Rom (a = -0.5): the interpolation every image tool calls "bicubic".
    const double t = std::fabs(distance);
    if (t <= 1.0)
        return 1.5 * t * t * t - 2.5 * t * t + 1.0;
    if (t < 2.0)
        return -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0;
    return 0.0;
}

// The baseline an upscaler has to beat. Nearest is already here for the contact
// sheet; bicubic is what every viewer and every library does for free, so a
// model that cannot beat it has no reason to ship.
void BicubicUpscale(const Image& source, int scale, Image& destination)
{
    destination.width = source.width * scale;
    destination.height = source.height * scale;
    destination.rgba.resize(static_cast<std::size_t>(destination.width) *
        destination.height * 4);
    for (int y = 0; y < destination.height; ++y)
    {
        const double sourceY = (y + 0.5) / scale - 0.5;
        const int yBase = static_cast<int>(std::floor(sourceY));
        unsigned char* row = destination.row(y);
        for (int x = 0; x < destination.width; ++x)
        {
            const double sourceX = (x + 0.5) / scale - 0.5;
            const int xBase = static_cast<int>(std::floor(sourceX));
            double sums[3] = { 0.0, 0.0, 0.0 };
            double weightSum = 0.0;
            for (int j = -1; j <= 2; ++j)
            {
                const int sy = std::clamp(yBase + j, 0, source.height - 1);
                const double wy = CubicWeight(sourceY - (yBase + j));
                const unsigned char* sourceRow = source.row(sy);
                for (int i = -1; i <= 2; ++i)
                {
                    const int sx = std::clamp(xBase + i, 0, source.width - 1);
                    const double weight = wy * CubicWeight(sourceX - (xBase + i));
                    for (int c = 0; c < 3; ++c)
                        sums[c] += weight * sourceRow[static_cast<std::size_t>(sx) * 4 + c];
                    weightSum += weight;
                }
            }
            for (int c = 0; c < 3; ++c)
            {
                const double value = weightSum != 0.0 ? sums[c] / weightSum : 0.0;
                row[static_cast<std::size_t>(x) * 4 + c] = static_cast<unsigned char>(
                    std::clamp(value, 0.0, 255.0) + 0.5);
            }
            row[static_cast<std::size_t>(x) * 4 + 3] = 255;
        }
    }
}

struct Counts
{
    std::size_t bytes = 0;
    std::size_t firstDifference = 0;
    // Byte counters alone cannot answer "is this a seam or just rounding": a tiled
    // pass that is off by one step everywhere and one that is off by forty along a
    // seam both report "bytes differ". So the magnitude is kept too, as 8-bit steps
    // over every compared byte - `worstStep` is what a tolerance is set against,
    // `meanStep` is what §24.10 quotes next to it.
    int worstStep = 0;
    double meanStep = 0.0;
    std::size_t compared = 0;
};

Counts ComparePixels(const Image& reference, const Image& candidate)
{
    Counts counts;
    const std::size_t common = std::min(reference.rgba.size(), candidate.rgba.size());
    unsigned long long total = 0;
    for (std::size_t k = 0; k < common; ++k)
    {
        const int step = static_cast<int>(reference.rgba[k]) -
            static_cast<int>(candidate.rgba[k]);
        const int magnitude = step < 0 ? -step : step;
        total += static_cast<unsigned long long>(magnitude);
        if (magnitude > counts.worstStep)
            counts.worstStep = magnitude;
        if (step == 0)
            continue;
        if (counts.bytes == 0)
            counts.firstDifference = k;
        ++counts.bytes;
    }
    counts.compared = common;
    counts.meanStep = common == 0 ? 0.0
        : static_cast<double>(total) / static_cast<double>(common);
    return counts;
}

// The same comparison over the interior only: everything within `inset` pixels of
// a border is ignored. This exists because "whole vs tiled" mixes two different
// findings. The tiler pads every canvas with replicated edge pixels, so on an image
// with a single tile the whole difference is that padding (SCUNet at 128x128, one
// 192-wide canvas, reports a worst step of 19 without counting a single seam). With
// `inset` equal to the halo the comparison keeps every interior seam and drops the
// padded band, which is the only number that says whether the halo is enough.
Counts CompareInterior(const Image& reference, const Image& candidate, int inset)
{
    Counts counts;
    const int width = std::min(reference.width, candidate.width);
    const int height = std::min(reference.height, candidate.height);
    if (inset < 0 || inset * 2 >= width || inset * 2 >= height)
        return counts;
    unsigned long long total = 0;
    for (int y = inset; y < height - inset; ++y)
    {
        const unsigned char* a = reference.row(y) + static_cast<std::size_t>(inset) * 4;
        const unsigned char* b = candidate.row(y) + static_cast<std::size_t>(inset) * 4;
        const std::size_t bytes = static_cast<std::size_t>(width - inset * 2) * 4;
        for (std::size_t k = 0; k < bytes; ++k)
        {
            const int step = static_cast<int>(a[k]) - static_cast<int>(b[k]);
            const int magnitude = step < 0 ? -step : step;
            total += static_cast<unsigned long long>(magnitude);
            if (magnitude > counts.worstStep)
                counts.worstStep = magnitude;
            if (step == 0)
                continue;
            if (counts.bytes == 0)
                counts.firstDifference = static_cast<std::size_t>(y) * width * 4 +
                    static_cast<std::size_t>(inset) * 4 + k;
            ++counts.bytes;
        }
        counts.compared += bytes;
    }
    counts.meanStep = counts.compared == 0 ? 0.0
        : static_cast<double>(total) / static_cast<double>(counts.compared);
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

// The host's contract, reproduced: interior tiles of `tile` pixels with `halo`
// real pixels around them, `overlap = -1` so the plugin does not pad again, and
// only the interior of each result copied back.
//
// Every tile is assembled into a canvas of exactly (tile + 2*halo), with the
// pixels outside the image replicated - which is what the plugin's own padding
// does, and the only way to drive a fixed-shape export (Real-ESRGAN's ONNX takes
// 224x224 and nothing else) without a special case per model.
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

    const int canvasWidth = tile + halo * 2;
    const int canvasHeight = canvasWidth;

    for (int ty = 0; ty < input.height; ty += tile)
    {
        const int th = std::min(tile, input.height - ty);
        for (int tx = 0; tx < input.width; tx += tile)
        {
            const int tw = std::min(tile, input.width - tx);

            std::vector<unsigned char> in(
                static_cast<std::size_t>(canvasWidth) * canvasHeight * 4);
            for (int y = 0; y < canvasHeight; ++y)
            {
                const int sourceY = std::clamp(ty - halo + y, 0, input.height - 1);
                const unsigned char* sourceRow = input.row(sourceY);
                unsigned char* row = in.data() + static_cast<std::size_t>(y) * canvasWidth * 4;
                for (int x = 0; x < canvasWidth; ++x)
                {
                    const int sourceX = std::clamp(tx - halo + x, 0, input.width - 1);
                    std::memcpy(row + static_cast<std::size_t>(x) * 4,
                        sourceRow + static_cast<std::size_t>(sourceX) * 4, 4);
                }
            }

            const int outW = canvasWidth * scale;
            const int outH = canvasHeight * scale;
            std::vector<unsigned char> tileOut(static_cast<std::size_t>(outW) * outH * 4);
            error.clear();
            const auto tileStart = std::chrono::steady_clock::now();
            const IvpStatus status = ImageAI::RunTile(opcode, config, model, backend,
                in.data(), canvasWidth, canvasHeight, canvasWidth * 4, tileOut.data(),
                outW * 4, error);
            if (status != IVP_STATUS_OK)
            {
                error = "tile (" + std::to_string(tx) + "," + std::to_string(ty) +
                    ") failed: " + error;
                return false;
            }
            total += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tileStart).count();
            ++tiles;
            // A successful call can carry a reason: AUTO falling back from
            // DirectML to the CPU is the case. Printed once, because reading the
            // numbers below as GPU timings would be wrong.
            if (!error.empty() && tiles == 1)
                std::printf("note     : %s\n", error.c_str());

            const int srcX = halo * scale;
            const int srcY = halo * scale;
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
    std::string gt;
    int tile = 0;
    int halo = -1;
    int vram = 0;
    // -1 is "byte exact", the only verdict this tool had before denoise weights
    // existed. A quantised or 1:1 denoising weight never reproduces the whole pass
    // down to the last bit, so a run has to be able to say "worst step <= N is
    // acceptable here" and turn that into a pass - otherwise every such model ends
    // in exit 6 and cannot gate anything in ctest.
    int maxStep = -1;
    // 0 compares every pixel; N ignores the N-pixel band along each border, which
    // is where the tiler's own padding lives. Pair it with `halo` to make the seam
    // number mean "seams" instead of "seams plus replicated edges".
    int inset = 0;
    double sigma = 0.0;
    unsigned int seed = 1;
    bool scanHalo = false;
    bool allModels = false;
    bool fp16 = false;
    bool selfTest = false;
    // The reference pass is the yardstick, not the product: skip it when the whole
    // image does not fit anywhere (4K through an attention model, 4x through a
    // fixed 224 canvas) and run the tiled pass alone.
    bool noWhole = false;
    // `--synth WxH` stands in for `--in` when there is no photograph to read: the
    // ctest entries for the all-models table need a reproducible input, and a
    // committed PPM would be a second fixture to keep in step with the first.
    int synthWidth = 0;
    int synthHeight = 0;
};

bool ReadInput(const Options& options, Image& image, std::string& error)
{
    if (options.synthWidth > 0 && options.synthHeight > 0)
    {
        image = SynthImage(options.synthWidth, options.synthHeight);
        return true;
    }
    return ReadPpm(options.in, image, error);
}

const char* InputLabel(const Options& options)
{
    return (options.synthWidth > 0 && options.synthHeight > 0) ? "<synthetic>"
                                                              : options.in.c_str();
}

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
        else if (std::strcmp(argv[i], "--fp16") == 0)
            options.fp16 = true;
        else if (std::strcmp(argv[i], "--gt") == 0 && hasNext)
            options.gt = argv[++i];
        else if (std::strcmp(argv[i], "--tile") == 0 && hasNext)
            options.tile = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--halo") == 0 && hasNext)
            options.halo = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--vram") == 0 && hasNext)
            options.vram = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--max-step") == 0 && hasNext)
            options.maxStep = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--inset") == 0 && hasNext)
            options.inset = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--noise") == 0 && hasNext)
            options.sigma = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && hasNext)
            options.seed = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--scan-halo") == 0)
            options.scanHalo = true;
        else if (std::strcmp(argv[i], "--all-models") == 0)
            options.allModels = true;
        else if (std::strcmp(argv[i], "--no-whole") == 0)
            options.noWhole = true;
        else if (std::strcmp(argv[i], "--self-test") == 0)
            options.selfTest = true;
        else if (std::strcmp(argv[i], "--synth") == 0 && hasNext)
        {
            int width = 0;
            int height = 0;
            if (std::sscanf(argv[++i], "%dx%d", &width, &height) != 2 || width <= 0 ||
                height <= 0)
            {
                std::fprintf(stderr, "ai_compare: --synth needs WxH, for example 96x64\n");
                return false;
            }
            options.synthWidth = width;
            options.synthHeight = height;
        }
        else
        {
            std::fprintf(stderr, "ai_compare: unknown argument %s\n", argv[i]);
            return false;
        }
    }
    // The self-test needs no photograph and no model: it checks the metrics
    // themselves, so the usual required arguments do not apply to it.
    if (options.selfTest)
        return true;
    if (options.in.empty() && (options.synthWidth <= 0 || options.synthHeight <= 0))
    {
        std::fprintf(stderr, "ai_compare: --in <photo.ppm> or --synth WxH is required\n");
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
    if (options.maxStep < -1)
    {
        std::fprintf(stderr,
            "ai_compare: --max-step must be 0 or more; omit it to require a byte exact pass\n");
        return false;
    }
    if (options.inset < 0)
    {
        std::fprintf(stderr, "ai_compare: --inset must be 0 or more\n");
        return false;
    }
    // The scan's answer *is* "at which halo does the tiled pass equal the whole
    // one", so asking for it without a reference is a contradiction, not a
    // preference: reject it here rather than walk the halos and find nothing.
    if (options.noWhole && options.scanHalo)
    {
        std::fprintf(stderr,
            "ai_compare: --no-whole cannot be combined with --scan-halo, which needs "
            "the whole pass to compare against\n");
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

// The tile and halo the loop will use. The halo is asked from the plugin rather
// than read off the manifest, because a fixed-shape export dictates it: the padded
// canvas has to land exactly on the size that was baked in, and `overlap` in the
// manifest is only a hint there. `note` carries the plugin's refusal verbatim when
// the requested tile cannot reach that size at all, so the failure is printed
// before the run instead of surfacing as a runtime error.
//
// `budgetNote` is the other half of the same question: when `--vram` cannot carry
// the canvas this tile needs, the tile shrinks to the largest one that fits rather
// than the pass failing. That is the host's call - the plugin only reports the
// limit - and it stays visible, because a run that silently walks four times as
// many tiles is a different measurement from the one that was asked for.
void ResolvePlan(const Options& options, const ImageAI::ModelSpec& model,
    ImageAI::AiBackend& backend, int& tile, int& halo, std::string& note,
    std::string& budgetNote)
{
    tile = options.tile > 0 ? options.tile
        : (model.tileSize > 0 ? static_cast<int>(model.tileSize) : 256);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = BackendValue(options.backend);
    // 0 is "you decide", which is how the plugin is allowed to derive the halo;
    // an explicit --halo is passed through so a conflict is reported, not hidden.
    config.overlap = options.halo >= 0 ? options.halo : 0;
    config.max_vram_mb = options.vram;

    uint32_t resolved = 0;
    note.clear();
    budgetNote.clear();
    if (ImageAI::ResolveHalo(config, model, backend, tile, tile, resolved, note) !=
        IVP_STATUS_OK)
    {
        // Keep the manifest's number so the caller still sees a plan; the run that
        // follows will fail with the same reason and the note already says why.
        halo = options.halo >= 0 ? options.halo : static_cast<int>(model.overlap);
        return;
    }
    halo = static_cast<int>(resolved);

    const int fitted = ImageAI::FittedTile(config, model, backend, tile, budgetNote);
    if (fitted <= 0)
        return;  // fits, or nothing to shrink to: the plan stands

    const std::string reason = budgetNote;
    tile = fitted;
    // The smaller tile needs its own halo, which is not always the same number: a
    // clamped halo grows relative to the tile, a fixed-shape export grows to keep
    // its canvas. A failure here is the run's to explain.
    note.clear();
    if (ImageAI::ResolveHalo(config, model, backend, tile, tile, resolved, note) !=
        IVP_STATUS_OK)
    {
        budgetNote = reason + "; " + note;
        halo = options.halo >= 0 ? options.halo : static_cast<int>(model.overlap);
        return;
    }
    halo = static_cast<int>(resolved);
    budgetNote = reason;
}

// What the model itself says about its input, for the plan line. Zero means the
// exporter left it dynamic, which is the common case and needs no announcement.
void ModelInputSize(const Options& options, const ImageAI::ModelSpec& model,
    ImageAI::AiBackend& backend, int& width, int& height)
{
    ImageAI::TileRequest probe;
    probe.backend = BackendValue(options.backend);
    probe.modelId = model.id;
    probe.weights = model.weights;
    backend.InputSize(probe, width, height);
}

// How much halo the weight really needs. Zero is a legitimate answer for a model
// that only reads its own pixel, so the scan starts there instead of at one.
int ScanHalo(uint32_t opcode, const IvpAiConfig& config,
    const ImageAI::ModelSpec& model, ImageAI::AiBackend& backend, const Image& input,
    int scale, int tile, int maxHalo, int tolerance, int inset, const Image& whole,
    std::string& error)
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
        const Counts counts = inset > 0 ? CompareInterior(whole, tiled, inset)
                                        : ComparePixels(whole, tiled);
        // "Good enough" is byte exact by default; --max-step makes rounding-only
        // differences acceptable, which is the only way a 1:1 denoising weight can
        // have a halo number at all.
        const bool good = counts.bytes == 0 ||
            (tolerance >= 0 && counts.worstStep <= tolerance);
        std::printf("  halo %2d: %d tile(s), %llu byte(s) differ, worst %d step%s\n", halo,
            tiles, static_cast<unsigned long long>(counts.bytes), counts.worstStep,
            counts.bytes == 0 ? "  <- seamless"
                              : (good ? "  <- within tolerance" : ""));
        if (good)
            return halo;
    }
    return -1;
}

// Checks the metrics against inputs whose answer is known, because a metric that
// is merely plausible is worse than none: it will be quoted in a decision.
//
// Three properties, all of them falsifiable without a photograph or a model:
//   - identity scores full marks (PSNR infinite, SSIM/MS-SSIM 1, GMSD 0);
//   - a graded blur degrades every one of them monotonically;
//   - an image below one SSIM window reports MS-SSIM as unavailable, not as 0.
int SelfTest()
{
    int failures = 0;
    auto check = [&failures](const char* name, bool passed, const std::string& detail)
    {
        std::printf("  %-38s %s%s%s\n", name, passed ? "ok" : "FAIL",
            detail.empty() ? "" : "  ", detail.c_str());
        if (!passed)
            ++failures;
    };

    constexpr int kSize = 128;
    Image truth;
    truth.width = kSize;
    truth.height = kSize;
    truth.rgba.resize(static_cast<std::size_t>(kSize) * kSize * 4);
    for (int y = 0; y < kSize; ++y)
    {
        for (int x = 0; x < kSize; ++x)
        {
            // A grating for texture plus hard blocks for edges: the two things a
            // super-resolution model is judged on, in one image.
            const double grating = 128.0 + 56.0 * std::sin(x * 0.55) * std::cos(y * 0.41);
            const double block = ((x / 16) % 2 == (y / 16) % 2) ? 226.0 : 28.0;
            const double value = ((x / 32) % 2 == 0) ? grating : block;
            unsigned char* pixel = truth.row(y) + static_cast<std::size_t>(x) * 4;
            pixel[0] = static_cast<unsigned char>(std::clamp(value, 0.0, 255.0) + 0.5);
            pixel[1] = pixel[0];
            pixel[2] = pixel[0];
            pixel[3] = 255;
        }
    }

    int scales = 0;
    double gmsdMean = 0.0;
    const double identityPsnr = Psnr(truth, truth);
    const double identitySsim = Ssim(truth, truth);
    const double identityMs = MsSsim(truth, truth, scales);
    const double identityGmsd = Gmsd(truth, truth, gmsdMean);
    check("identity PSNR is infinite", !std::isfinite(identityPsnr) || identityPsnr > 60.0,
        "");
    check("identity SSIM is 1", std::abs(identitySsim - 1.0) < 1e-9,
        MetricText(identitySsim, 4));
    check("identity MS-SSIM is 1", std::abs(identityMs - 1.0) < 1e-9,
        MetricText(identityMs, 4));
    check("identity GMSD is 0", std::abs(identityGmsd) < 1e-12, MetricText(identityGmsd, 4));
    check("identity uses 5 scales", scales == 5, std::to_string(scales) + "/5");

    const double sigmas[3] = { 0.5, 1.0, 2.0 };
    double previousPsnr = identityPsnr;
    double previousSsim = identitySsim;
    double previousMs = identityMs;
    double previousGmsd = identityGmsd;
    bool psnrMonotone = true;
    bool ssimMonotone = true;
    bool msMonotone = true;
    bool gmsdMonotone = true;
    for (double sigma : sigmas)
    {
        Image candidate = truth;
        Blur(candidate, sigma);
        const double psnr = Psnr(truth, candidate);
        const double ssim = Ssim(truth, candidate);
        const double ms = MsSsim(truth, candidate, scales);
        const double gmsd = Gmsd(truth, candidate, gmsdMean);
        std::printf("  blur sigma %-4.1f %31s %8s %8s %8s %8s\n", sigma, "",
            MetricText(psnr, 2), MetricText(ssim, 4), MetricText(ms, 4),
            MetricText(gmsd, 4));
        psnrMonotone = psnrMonotone && psnr < previousPsnr;
        ssimMonotone = ssimMonotone && ssim < previousSsim;
        msMonotone = msMonotone && ms < previousMs;
        gmsdMonotone = gmsdMonotone && gmsd > previousGmsd;
        previousPsnr = psnr;
        previousSsim = ssim;
        previousMs = ms;
        previousGmsd = gmsd;
    }
    check("PSNR falls as blur rises", psnrMonotone, "");
    check("SSIM falls as blur rises", ssimMonotone, "");
    check("MS-SSIM falls as blur rises", msMonotone, "");
    check("GMSD rises as blur rises", gmsdMonotone, "");

    // The closed-loop fixture in its exact form: a source that is itself a nearest
    // enlargement survives box-downscale + nearest-upscale untouched. That is the
    // ceiling the real runs are read against, so it has to come back as full marks
    // rather than "almost".
    Image source;
    UpscaleNearest(truth, 2, source);
    Image downscaled;
    BoxDownscale(source, 2, downscaled);
    Image reopened;
    UpscaleNearest(downscaled, 2, reopened);
    check("nearest fixture round trips to PSNR 99",
        Psnr(source, reopened) > 60.0, MetricText(Psnr(source, reopened), 2));
    check("nearest fixture round trips to MS-SSIM 1",
        std::abs(MsSsim(source, reopened, scales) - 1.0) < 1e-9,
        MetricText(MsSsim(source, reopened, scales), 4));
    check("nearest fixture round trips to GMSD 0",
        std::abs(Gmsd(source, reopened, gmsdMean)) < 1e-12,
        MetricText(Gmsd(source, reopened, gmsdMean), 4));

    Image tiny;
    tiny.width = 16;
    tiny.height = 16;
    tiny.rgba.assign(static_cast<std::size_t>(16) * 16 * 4, 128);
    const double tinyMs = MsSsim(tiny, tiny, scales);
    check("small image reports MS-SSIM as n/a", !std::isfinite(tinyMs),
        "n/a at " + std::to_string(16) + " px");

    std::printf("self-test: %s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 5;
}

} // namespace

int main(int argc, char** argv)
{
    Options options;
    if (!ParseArgs(argc, argv, options))
        return 2;
    if (options.selfTest)
        return SelfTest();

    std::string error;
    Image clean;
    if (!ReadInput(options, clean, error))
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
        std::printf("image    : %s %dx%d\n", InputLabel(options), clean.width, clean.height);
        std::printf("backends : 0x%x (requested %s)\n", backends, options.backend.c_str());
        // The budget only earns a column when one was asked for: a default run has to
        // stay byte-identical to what it printed before `--vram` existed, and a column
        // of dashes is noise in every table that never sets a budget.
        const bool budgeted = options.vram > 0;
        if (budgeted)
            std::printf("vram     : %d MB budget\n", options.vram);
        if (budgeted)
            std::printf("%-24s %-9s %5s %6s %5s %10s %5s %8s %8s %6s %8s %s\n", "model",
                "op", "scale", "tile", "halo", "budget", "tiles", "whole_ms", "tile_ms",
                "worst", "mean", "tiling");
        else
            std::printf("%-24s %-9s %5s %6s %5s %5s %8s %8s %6s %8s %s\n", "model", "op",
                "scale", "tile", "halo", "tiles", "whole_ms", "tile_ms", "worst", "mean",
                "tiling");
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
                std::string planNote;
                std::string budgetNote;
                // Mirrors ResolvePlan's own default, so the shrink can be shown as
                // "asked for -> got" instead of only "got".
                const int requested = options.tile > 0 ? options.tile
                    : (local.tileSize > 0 ? static_cast<int>(local.tileSize) : 256);
                ResolvePlan(options, local, *backend, tile, halo, planNote, budgetNote);

                IvpAiConfig config{};
                config.struct_size = sizeof(IvpAiConfig);
                config.enabled = 1;
                config.backend = BackendValue(options.backend);
                config.scale = ops[k] == IVP_OP_AI_SUPERRES ? scale : 0;
                config.overlap = -1;
                config.max_vram_mb = options.vram;

                // A fixed-shape export has no whole-image reference; the row still
                // belongs in the table, marked so nobody reads "n/a" as a pass. The
                // reference itself is deliberately run without the budget: it is the
                // yardstick the tiled pass is compared against, and a budget that
                // covers one tile of a plan cannot also cover the whole image.
                IvpAiConfig wholeConfig = config;
                wholeConfig.max_vram_mb = 0;
                Image whole;
                double wholeMs = 0.0;
                const bool haveWhole = !options.noWhole &&
                    RunWhole(ops[k], wholeConfig, local, *backend, input, scale, whole,
                        wholeMs, error);
                Image tiled;
                int tiles = 0;
                double tileMs = 0.0;
                // The one column the budget adds: a number pair means the plan was cut
                // to fit, "fits" means it did not have to be, and "no fit" means this
                // model cannot shrink at all. Computed before the run so a failure
                // after a successful shrink is still reported as a shrink: the DML
                // build without the EP shrinks to 28 and then fails to load, and
                // calling that "no fit" would contradict the tile next to it.
                std::string budgetCell = "-";
                if (budgeted)
                    budgetCell = tile != requested
                        ? std::to_string(requested) + "->" + std::to_string(tile)
                        : (budgetNote.empty() ? "fits" : "no fit");
                if (!RunTiled(ops[k], config, local, *backend, input, scale, tile, halo,
                        tiled, tiles, tileMs, error))
                {
                    // A budgeted table keeps the row shape so the `budget` column stays
                    // scannable; the two lines under it carry the reason and the
                    // plugin's own text. A plan that did fit but still failed is not a
                    // budget answer, so that cell degrades to "?".
                    if (budgeted)
                    {
                        std::printf("%-24s %-9s %5d %6d %5d %10s %5s %8s %8s %6s %8s %s\n",
                            local.id.c_str(), names[k], scale, tile, halo,
                            budgetCell == "fits" ? "?" : budgetCell.c_str(), "-", "-", "-",
                            "-", "-", "not run");
                        if (!budgetNote.empty())
                            std::printf("  budget   : %s\n", budgetNote.c_str());
                        std::printf("  error    : %s\n", error.c_str());
                        ++rows;
                    }
                    else
                        std::printf("%-24s %-9s failed: %s\n", local.id.c_str(), names[k],
                            error.c_str());
                    ++failures;
                    continue;
                }
                const Counts counts = haveWhole
                    ? (options.inset > 0 ? CompareInterior(whole, tiled, options.inset)
                                         : ComparePixels(whole, tiled))
                    : Counts{};
                // The magnitude is in the table for the same reason it exists in the
                // single-model run: "differs" alone cannot separate an 8-bit rounding
                // difference from a torn seam, and this table is the one people read
                // when deciding whether anything shipped badly.
                const std::string worst = haveWhole ? std::to_string(counts.worstStep)
                                                    : std::string("-");
                std::string mean = "-";
                if (haveWhole)
                {
                    char text[16];
                    std::snprintf(text, sizeof(text), "%.3f", counts.meanStep);
                    mean = text;
                }
                std::string tiling = "n/a (fixed shape)";
                if (options.noWhole)
                    tiling = "n/a (--no-whole)";
                else if (haveWhole)
                    tiling = counts.bytes == 0 ? "exact"
                        : (options.maxStep >= 0 && counts.worstStep <= options.maxStep
                                  ? "within --max-step"
                                  : "differs");
                if (budgeted)
                    std::printf("%-24s %-9s %5d %6d %5d %10s %5d %8.2f %8.2f %6s %8s %s\n",
                        local.id.c_str(), names[k], scale, tile, halo, budgetCell.c_str(),
                        tiles, wholeMs, tiles > 0 ? tileMs / tiles : 0.0, worst.c_str(),
                        mean.c_str(), tiling.c_str());
                else
                    std::printf("%-24s %-9s %5d %6d %5d %5d %8.2f %8.2f %6s %8s %s\n",
                        local.id.c_str(), names[k], scale, tile, halo, tiles, wholeMs,
                        tiles > 0 ? tileMs / tiles : 0.0, worst.c_str(), mean.c_str(),
                        tiling.c_str());
                if (!budgetNote.empty())
                    std::printf("  budget   : %s\n", budgetNote.c_str());
                ++rows;
                if (counts.bytes != 0 &&
                    !(options.maxStep >= 0 && counts.worstStep <= options.maxStep))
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
        std::string planNote;
        std::string budgetNote;
        ResolvePlan(options, *model, *backend, tile, halo, planNote, budgetNote);
        // The scan owns the halo, so the manifest's value is only the upper bound
        // it is allowed to search.
        const int maxHalo = std::max<int>(halo, std::min(tile / 2, 16));

        IvpAiConfig config{};
        config.struct_size = sizeof(IvpAiConfig);
        config.enabled = 1;
        config.backend = BackendValue(options.backend);
        config.scale = opcode == IVP_OP_AI_SUPERRES ? scale : 0;
        config.overlap = -1;
        config.max_vram_mb = options.vram;

        std::printf("image    : %s %dx%d\n", InputLabel(options), clean.width, clean.height);
        std::printf("model    : %s scale=%d tile=%d, searching halo 0..%d\n",
            model->id.c_str(), scale, tile, maxHalo);
        if (!budgetNote.empty())
            std::printf("budget   : %s\n", budgetNote.c_str());

        Image whole;
        double wholeMs = 0.0;
        if (!RunWhole(opcode, config, *model, *backend, input, scale, whole, wholeMs,
                error))
        {
            // The scan needs a reference to call "seamless". A fixed-shape export
            // cannot be given the whole image, and shrinking the tile to grow the
            // halo changes the canvas it will accept - so there is no scan for it.
            std::fprintf(stderr,
                "ai_compare: cannot scan this model: %s\n"
                "            a fixed-shape export needs tile + 2*halo to stay "
                "constant, so compare two halo values by hand instead\n",
                error.c_str());
            return 4;
        }
        std::printf("reference: whole %8.2f ms\n", wholeMs);

        const int found = ScanHalo(opcode, config, *model, *backend, input, scale, tile,
            maxHalo, options.maxStep, options.inset, whole, error);
        if (found < 0)
        {
            std::fprintf(stderr,
                "ai_compare: no halo up to %d brings the tiled pass %s; the manifest "
                "`overlap` is too small or the model has global context\n", maxHalo,
                options.maxStep >= 0 ? "within the --max-step tolerance"
                                     : "to a byte exact match");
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

    // Super-resolution needs a reference at the *output* size, and the photograph
    // the model is handed cannot be it. Two ways to get one: the caller supplies
    // it with --gt, or the loop closes itself - shrink the source by the model's
    // factor, hand that over, and let the original be the truth. The second one
    // is the only option without a dataset, and it is what the published tables
    // use, so it is the default.
    Image degenerated;
    Image suppliedTruth;
    const Image* truth = nullptr;
    bool closedLoop = false;
    if (!options.gt.empty())
    {
        if (!ReadPpm(options.gt, suppliedTruth, error))
        {
            std::fprintf(stderr, "ai_compare: --gt %s\n", error.c_str());
            return 2;
        }
        truth = &suppliedTruth;
    }
    else if (opcode == IVP_OP_AI_SUPERRES && options.sigma == 0.0 && scale > 1)
    {
        BoxDownscale(clean, scale, degenerated);
        input = degenerated;
        truth = &clean;
        closedLoop = true;
    }

    std::string planNote;
    std::string budgetNote;
    ResolvePlan(options, *model, *backend, tile, halo, planNote, budgetNote);

    IvpAiConfig config{};
    config.struct_size = sizeof(IvpAiConfig);
    config.enabled = 1;
    config.backend = BackendValue(options.backend);
    config.precision = options.fp16 ? IVP_AI_PRECISION_FP16 : IVP_AI_PRECISION_AUTO;
    config.scale = opcode == IVP_OP_AI_SUPERRES ? scale : 0;
    // The halo below is cut from real pixels, so the plugin must not pad again.
    config.overlap = -1;
    config.max_vram_mb = options.vram;

    std::printf("image    : %s %dx%d\n", InputLabel(options), clean.width, clean.height);
    std::printf("model    : %s scale=%d tile=%d halo=%d (%s)\n", model->id.c_str(),
        model->scale, static_cast<int>(model->tileSize), static_cast<int>(model->overlap),
        model->license.c_str());
    if (closedLoop)
        std::printf("input    : closed loop, %dx%d downscaled %dx from %s\n",
            input.width, input.height, scale, InputLabel(options));
    std::printf("plan     : op %s, tile %d, halo %d, backend %s%s%s\n", options.op.c_str(),
        tile, halo, options.backend.c_str(),
        options.fp16 ? ", fp16" : "",
        options.sigma > 0.0 ? ", noisy input" : ", clean input");
    // Announced only when there is something to announce: a dynamic export has no
    // constraint, and printing "0x0" would look like a failed query. "derived" is
    // claimed only when the derivation succeeded, because a halo kept from the
    // manifest is a weaker statement and must not borrow that wording.
    int fixedWidth = 0;
    int fixedHeight = 0;
    ModelInputSize(options, *model, *backend, fixedWidth, fixedHeight);
    if (fixedWidth > 0 && fixedHeight > 0)
    {
        const std::string canvas = std::to_string(tile + halo * 2) + "x" +
            std::to_string(tile + halo * 2);
        std::printf("fixed    : model input is %dx%d baked in; %s\n", fixedWidth,
            fixedHeight,
            planNote.empty()
                ? ("padded canvas " + canvas + ", halo " + std::to_string(halo) +
                    " derived from it").c_str()
                : ("padded canvas " + canvas + ", halo " + std::to_string(halo) +
                    " kept from the manifest").c_str());
    }
    if (!planNote.empty())
        std::printf("plan note: %s\n", planNote.c_str());
    // A budget is a constraint the caller had to state, so it is reported the same
    // way the manifest's own constraints are: as the tile it leaves room for. No
    // budget means no line, which keeps the familiar output unchanged.
    if (options.vram > 0)
    {
        const int limit = ImageAI::BudgetedTileLimit(config, *model);
        const std::string allows = limit > 0
            ? std::to_string(limit) + "x" + std::to_string(limit)
            : std::string("whatever the model's own estimate fits");
        std::printf("vram     : %d MB budget, tile up to %s\n", options.vram,
            allows.c_str());
        // The shrink is announced with the reason, so the tile printed above is
        // never read as the one that was asked for.
        if (!budgetNote.empty())
            std::printf("budget   : %s\n", budgetNote.c_str());
    }
    if (options.sigma > 0.0)
        std::printf("noise    : sigma %.1f, seed %u\n", options.sigma, options.seed);
    if (options.inset > 0)
        std::printf("inset    : comparing the interior only, %d px band along each border "
            "excluded (that band is the tiler's own padding)\n", options.inset);

    // A fixed-shape export cannot be handed the whole image, so there is nothing
    // to compare the tiled pass against; that is a property of the weight, not a
    // failure of the run, and the quality numbers below still stand.
    Image whole;
    double wholeMs = 0.0;
    const bool haveWhole = !options.noWhole &&
        RunWhole(opcode, config, *model, *backend, input, scale, whole, wholeMs, error);
    if (options.noWhole)
    {
        std::printf("whole    : skipped (--no-whole); the tiled pass is the result\n");
    }
    else if (!haveWhole)
    {
        std::printf("whole    : not possible (%s)\n", error.c_str());
        std::printf("           fixed-size input; the tiled pass is the result\n");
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
    const Image& result = haveWhole ? whole : tiled;
    const Counts counts = haveWhole
        ? (options.inset > 0 ? CompareInterior(whole, tiled, options.inset)
                             : ComparePixels(whole, tiled))
        : Counts{};

    if (haveWhole)
        std::printf("timing   : whole %8.2f ms, tiled %8.2f ms in %d tile(s) "
            "(%.2f ms/tile)\n", wholeMs, tileMs, tiles,
            tiles > 0 ? tileMs / tiles : 0.0);
    else
        std::printf("timing   : %d tile(s), %8.2f ms total (%.2f ms/tile)\n", tiles,
            tileMs, tiles > 0 ? tileMs / tiles : 0.0);
    if (!haveWhole)
        ;
    else if (counts.bytes == 0)
        std::printf("tiling   : tiled == whole, byte exact (%llu byte(s) compared)\n",
            static_cast<unsigned long long>(
                counts.compared > 0 ? counts.compared : whole.rgba.size()));
    else
        std::printf("tiling   : %llu of %llu byte(s) differ, first at %llu, worst %d step, "
            "mean %.3f step\n",
            static_cast<unsigned long long>(counts.bytes),
            static_cast<unsigned long long>(
                counts.compared > 0 ? counts.compared : whole.rgba.size()),
            static_cast<unsigned long long>(counts.firstDifference), counts.worstStep,
            counts.meanStep);
    // The verdict below the numbers, because "exit 6" on its own reads like a
    // failure while a denoising weight can be perfectly fine at one step.
    if (haveWhole && counts.bytes != 0 && options.maxStep >= 0)
        std::printf("seam     : %s (worst %d step vs --max-step %d)\n",
            counts.worstStep <= options.maxStep ? "within tolerance" : "above tolerance",
            counts.worstStep, options.maxStep);

    // The number `vram_mb` is calibrated from, printed with its scope attached: the
    // high-water mark covers everything the process has done, so a run that also
    // ran the whole-image pass is reporting that pass, not the tile cost. Only
    // `--no-whole` gives a peak made of tiling alone - that is the one to copy.
    const double peakMb = static_cast<double>(PeakWorkingSetBytes()) / (1024.0 * 1024.0);
    if (peakMb > 0.0)
    {
        if (haveWhole)
            std::printf("peak     : %.0f MB working set, whole pass included (use "
                "--no-whole for the tile-only number that belongs in `vram_mb`)\n",
                peakMb);
        else if (model->vramBytes > 0)
        {
            const double declaredMb = static_cast<double>(model->vramBytes) / (1024.0 * 1024.0);
            std::printf("peak     : %.0f MB working set, tiled pass only; the manifest "
                "declares vram_mb %.0f MB, %.1fx that\n",
                peakMb, declaredMb, declaredMb / peakMb);
        }
        else
            std::printf("peak     : %.0f MB working set, tiled pass only (this manifest "
                "declares no vram_mb)\n", peakMb);
    }

    if (haveWhole && options.sigma > 0.0 && scale == 1)
        std::printf("psnr     : noisy %.2f dB -> result %.2f dB (vs clean)\n",
            Psnr(clean, input), Psnr(clean, whole));

    // The number that decides whether a weight ships. Nearest and bicubic are
    // computed from the same input the model saw, so all three columns answer the
    // same question: given this, which is closest to the truth?
    if (truth != nullptr)
    {
        // A factor that does not divide the source cannot come back to the exact
        // size; measure the part that does exist and say which part.
        const int qualityWidth = std::min(truth->width, result.width);
        const int qualityHeight = std::min(truth->height, result.height);
        const bool cropped = qualityWidth != truth->width || qualityHeight != truth->height;
        const Image truthRegion = CropTopLeft(*truth, qualityWidth, qualityHeight);

        Image nearestBaseline;
        Image bicubicBaseline;
        UpscaleNearest(input, scale, nearestBaseline);
        BicubicUpscale(input, scale, bicubicBaseline);
        nearestBaseline = CropTopLeft(nearestBaseline, qualityWidth, qualityHeight);
        bicubicBaseline = CropTopLeft(bicubicBaseline, qualityWidth, qualityHeight);
        const Image resultRegion = CropTopLeft(result, qualityWidth, qualityHeight);
        int msScales = 0;
        double gmsdMean = 0.0;

        if (cropped)
            std::printf("compare  : %dx%d of %dx%d, factor %d does not divide the "
                "source (bottom %d and right %d pixel(s) excluded)\n",
                qualityWidth, qualityHeight, truth->width, truth->height, scale,
                truth->height - qualityHeight, truth->width - qualityWidth);

        std::printf("quality  : %-10s %8s %8s %8s %8s\n", "vs truth", "PSNR", "SSIM",
            "MS-SSIM", "GMSD");
        std::printf("           %-10s %8s %8s %8s %8s\n", "nearest",
            MetricText(Psnr(truthRegion, nearestBaseline), 2),
            MetricText(Ssim(truthRegion, nearestBaseline), 4),
            MetricText(MsSsim(truthRegion, nearestBaseline, msScales), 4),
            MetricText(Gmsd(truthRegion, nearestBaseline, gmsdMean), 4));
        std::printf("           %-10s %8s %8s %8s %8s\n", "bicubic",
            MetricText(Psnr(truthRegion, bicubicBaseline), 2),
            MetricText(Ssim(truthRegion, bicubicBaseline), 4),
            MetricText(MsSsim(truthRegion, bicubicBaseline, msScales), 4),
            MetricText(Gmsd(truthRegion, bicubicBaseline, gmsdMean), 4));
        const double modelPsnr = Psnr(truthRegion, resultRegion);
        const double modelSsim = Ssim(truthRegion, resultRegion);
        const double modelMs = MsSsim(truthRegion, resultRegion, msScales);
        const double modelGmsd = Gmsd(truthRegion, resultRegion, gmsdMean);
        std::printf("           %-10s %8s %8s %8s %8s  (%s)\n", model->id.c_str(),
            MetricText(modelPsnr, 2), MetricText(modelSsim, 4), MetricText(modelMs, 4),
            MetricText(modelGmsd, 4), closedLoop ? "closed loop" : "gt supplied");

        const double gain = modelPsnr - Psnr(truthRegion, bicubicBaseline);
        const double ssimGain = modelSsim - Ssim(truthRegion, bicubicBaseline);
        const double msGain = modelMs - MsSsim(truthRegion, bicubicBaseline, msScales);
        // GMSD is the one column where lower is better, so its delta keeps the
        // sign of the metric rather than the sign of "better".
        const double gmsdGain = modelGmsd - Gmsd(truthRegion, bicubicBaseline, gmsdMean);
        std::printf("delta    : %+.2f dB PSNR, %+.4f SSIM, %+.4f MS-SSIM, %+.4f GMSD "
            "vs bicubic\n", gain, ssimGain, msGain, gmsdGain);
        std::printf("legend   : PSNR, SSIM and MS-SSIM higher is better; GMSD lower is "
            "better; MS-SSIM used %d scale(s)\n", msScales);
    }

    std::error_code code;
    fs::create_directories(options.out, code);
    const fs::path dir(options.out);
    const std::string prefix = options.op;
    // All three panels have to be the result's size. The clean source already is
    // in a closed-loop run (it is the truth); otherwise it is the caller's input
    // resolution and gets enlarged the cheapest way, since the panel is there to
    // show detail the model added, not to argue about interpolation.
    // "Already is" includes the rounding case: a source of 240x135 closed-looped
    // by 4 comes back as 240x132, and the panel is cropped to that rather than
    // enlarged to 960x540, which would also break the three-panel layout.
    Image sheetClean;
    if (clean.width >= result.width && clean.height >= result.height)
        sheetClean = CropTopLeft(clean, result.width, result.height);
    else if (scale > 1)
        UpscaleNearest(clean, scale, sheetClean);
    else
        sheetClean = clean;
    Image sheetInput;
    if (input.width >= result.width && input.height >= result.height)
        sheetInput = CropTopLeft(input, result.width, result.height);
    else
        UpscaleNearest(input, scale, sheetInput);

    bool written = true;
    written = written && WritePpm((dir / (prefix + "-input.ppm")).string(), input, error);
    written = written && WritePpm((dir / (prefix + "-result.ppm")).string(), result, error);
    written = written && WriteTriptych((dir / (prefix + "-compare.ppm")).string(),
        sheetClean, sheetInput, result, error);
    if (!written)
    {
        std::fprintf(stderr, "ai_compare: %s\n", error.c_str());
        return 5;
    }
    std::printf("wrote    : %s, %s, %s\n",
        (dir / (prefix + "-input.ppm")).string().c_str(),
        (dir / (prefix + "-result.ppm")).string().c_str(),
        (dir / (prefix + "-compare.ppm")).string().c_str());
    // A `--no-whole` run compared nothing, so there is no verdict to fail on: it
    // exits 0 and the `tiling` line above already says why.
    return !haveWhole || counts.bytes == 0 ||
        (options.maxStep >= 0 && counts.worstStep <= options.maxStep) ? 0 : 6;
}
