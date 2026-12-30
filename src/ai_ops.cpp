#include "ai_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <vector>

namespace ImageAI {
namespace {

// Edge replication. Clamped coordinates are what keeps the padded tile free of
// the artificial border a zero-fill would introduce: an inference model reads a
// black frame as real content and rings the tile with halos.
void PadRgba(const uint8_t* source, int width, int height, int sourceStride,
    uint8_t* destination, int paddedWidth, int paddedHeight, int padding)
{
    for (int y = 0; y < paddedHeight; ++y)
    {
        const int sourceY = std::clamp(y - padding, 0, height - 1);
        const uint8_t* sourceRow = source + static_cast<std::size_t>(sourceY) * sourceStride;
        uint8_t* destinationRow = destination + static_cast<std::size_t>(y) * paddedWidth * 4;
        for (int x = 0; x < paddedWidth; ++x)
        {
            const int sourceX = std::clamp(x - padding, 0, width - 1);
            std::memcpy(destinationRow + static_cast<std::size_t>(x) * 4,
                sourceRow + static_cast<std::size_t>(sourceX) * 4, 4);
        }
    }
}

void CropRgba(const uint8_t* source, int sourceStride, int left, int top,
    int width, int height, uint8_t* destination, int destinationStride)
{
    for (int y = 0; y < height; ++y)
    {
        const uint8_t* sourceRow = source +
            static_cast<std::size_t>(top + y) * sourceStride +
            static_cast<std::size_t>(left) * 4;
        std::memcpy(destination + static_cast<std::size_t>(y) * destinationStride,
            sourceRow, static_cast<std::size_t>(width) * 4);
    }
}

} // namespace

IvpStatus ParseAiConfig(const IvpConfigBlob& blob, IvpAiConfig& config,
    std::string& error)
{
    if (blob.kind != IVP_CONFIG_AI || blob.data == nullptr ||
        blob.size < sizeof(IvpAiConfig))
    {
        error = "AI op requires an IvpAiConfig";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    std::memcpy(&config, blob.data, sizeof(config));
    if (config.struct_size < sizeof(IvpAiConfig))
    {
        error = "IvpAiConfig.struct_size is too small";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    if (config.enabled == 0)
    {
        error = "IvpAiConfig.enabled is 0";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    return IVP_STATUS_OK;
}

int ResolveScale(uint32_t opcode, const IvpAiConfig& config, const ModelSpec& model,
    std::string& error)
{
    if (opcode != IVP_OP_AI_SUPERRES)
        return 1;
    const int scale = config.scale > 0 ? config.scale : model.scale;
    if (scale < 1)
    {
        error = "model does not define an upscale factor";
        return 0;
    }
    if (model.scale > 0 && scale != model.scale)
    {
        error = "requested scale does not match the model";
        return 0;
    }
    return scale;
}

uint32_t ResolveOverlap(const IvpAiConfig& config, const ModelSpec& model,
    int width, int height)
{
    // A negative overlap is the caller saying "the halo is already real pixels
    // cut from the source image, do not pad again". Only 0 asks the plugin to
    // fall back to the model's own preference.
    uint32_t overlap = 0;
    if (config.overlap < 0)
        overlap = 0;
    else if (config.overlap == 0)
        overlap = model.overlap;
    else
        overlap = static_cast<uint32_t>(config.overlap);
    // A tile needs interior pixels to crop back to; anything else would make the
    // padded buffer grow without changing the result.
    const int limit = (std::min(width, height) - 1) / 2;
    if (limit <= 0)
        return 0;
    if (overlap > static_cast<uint32_t>(limit))
        overlap = static_cast<uint32_t>(limit);
    return overlap;
}

// Asks the backend for the size the exporter baked in. A zero answer means
// "dynamic" or "not known", and both leave the manifest in charge.
namespace {

bool QueryFixedInput(const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, int& width, int& height)
{
    TileRequest probe;
    probe.backend = config.backend;
    probe.precision = config.precision;
    probe.modelId = model.id;
    probe.weights = model.weights;
    backend.InputSize(probe, width, height);
    return width > 0 && height > 0;
}

std::string FixedInputText(int width, int height)
{
    return std::to_string(width) + "x" + std::to_string(height);
}

} // namespace

IvpStatus ResolveHalo(const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, int width, int height, uint32_t& halo, std::string& error)
{
    halo = ResolveOverlap(config, model, width, height);

    int fixedWidth = 0;
    int fixedHeight = 0;
    if (!QueryFixedInput(config, model, backend, fixedWidth, fixedHeight))
        return IVP_STATUS_OK;

    const int paddedWidth = width + static_cast<int>(halo) * 2;
    const int paddedHeight = height + static_cast<int>(halo) * 2;
    if (paddedWidth == fixedWidth && paddedHeight == fixedHeight)
        return IVP_STATUS_OK;

    const std::string fixed = FixedInputText(fixedWidth, fixedHeight);
    if (config.overlap != 0)
    {
        // Two named choices, and neither can be satisfied quietly: 0 is the only
        // value that means "you decide", a positive one is an explicit halo and a
        // negative one is the host's real-halo contract. Overriding either would
        // change what the caller asked for without saying so.
        error = "model '" + model.id + "' has a fixed input " + fixed + "; a tile of " +
            FixedInputText(width, height) + " with " +
            (config.overlap < 0 ? "no padding (overlap -1)" :
                "a halo of " + std::to_string(halo)) + " pads to " +
            FixedInputText(paddedWidth, paddedHeight) + ", which it will not accept";
        return IVP_STATUS_INVALID_ARGUMENT;
    }

    // The caller left the halo to the plugin, so the fixed input decides it. One
    // halo per side means both axes must need the same growth, and it must be
    // even: a 224x224 export cannot be fed from a 240x135 tile at all, and saying
    // so here is better than an "Expected: 224 Got: 240" from inside the runtime.
    const int growWidth = fixedWidth - width;
    const int growHeight = fixedHeight - height;
    if (growWidth < 0 || growHeight < 0)
    {
        error = "model '" + model.id + "' has a fixed input " + fixed + ", and tile " +
            FixedInputText(width, height) + " is larger than it; use a tile of at most " +
            fixed;
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    if (growWidth != growHeight || (growWidth % 2) != 0)
    {
        error = "model '" + model.id + "' has a fixed input " + fixed + "; tile " +
            FixedInputText(width, height) + " cannot be padded to it (that needs " +
            std::to_string(growWidth) + "x" + std::to_string(growHeight) +
            " px of growth, and the SDK pads equally on all four sides); use a tile " +
            "with the same width/height difference as the model - for a square " +
            "export, a square tile";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    halo = static_cast<uint32_t>(growWidth / 2);
    if (static_cast<int>(halo) > (std::min(width, height) - 1) / 2)
    {
        error = "model '" + model.id + "' needs a halo of " + std::to_string(halo) +
            " to reach its fixed input " + fixed + ", and that leaves tile " +
            FixedInputText(width, height) + " no interior pixels; use a larger tile";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    return IVP_STATUS_OK;
}

namespace {

// A weight file the manifest named but the host has not resolved contributes
// nothing to the estimate, which is the safe direction: an unknown file size must
// not make the budget look bigger than it is.
uint64_t WeightBytes(const std::string& path)
{
    if (path.empty())
        return 0;
    std::error_code failed;
    const uint64_t bytes = std::filesystem::file_size(path, failed);
    return failed ? 0 : bytes;
}

} // namespace

int BudgetedTileLimit(const IvpAiConfig& config, const ModelSpec& model)
{
    if (config.max_vram_mb <= 0 || model.vramBytes == 0 || model.tileSize <= 0)
        return 0;
    const uint64_t budget =
        static_cast<uint64_t>(config.max_vram_mb) * 1024ull * 1024ull;
    const uint64_t weights = WeightBytes(model.weights);
    if (model.vramBytes <= weights)
        return 0;  // the estimate says nothing beyond the file itself
    if (budget <= weights)
        return 0;  // the weights alone overrun the budget; the backend reports that
    // `vram_mb` is measured at the declared tile, so the activations are the part
    // above the weight file and their cost grows with the area.
    const double available = static_cast<double>(budget - weights);
    const double activations = static_cast<double>(model.vramBytes - weights);
    const double ratio = available / activations;
    if (ratio >= 1.0)
        return 0;  // the budget already covers the declared tile: nothing to add
    // `vram_mb` was measured on a pass, and a pass sees the padded canvas - the tile
    // plus its halo on both sides - so that is the side the budget scales against.
    // Scaling from the bare tile under-counts exactly the fixed-shape exports that
    // never run anything smaller than their canvas.
    const double reference =
        static_cast<double>(model.tileSize) + 2.0 * static_cast<double>(model.overlap);
    if (reference <= 0.0)
        return 0;
    const double side = std::sqrt(ratio) * reference;
    return std::max(1, static_cast<int>(std::lround(side)));
}

namespace {

// The padded footprint a tile needs once its halo is resolved - the same number
// RunTile weighs against the budget. Zero means the halo itself cannot be
// resolved, and `error` then carries the reason the run would have printed.
int ResolvedCanvas(const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, int tile, uint32_t& halo, std::string& error)
{
    if (tile <= 0)
        return 0;
    if (ResolveHalo(config, model, backend, tile, tile, halo, error) != IVP_STATUS_OK)
        return 0;
    return tile + static_cast<int>(halo) * 2;
}

// The single canvas a fixed-shape export accepts, or 0 when the model resizes with
// the tile. The manifest marks the fixed case by giving min and max the same value.
int FixedCanvasSide(const ModelSpec& model)
{
    if (model.minWidth > 0 && model.minWidth == model.maxWidth &&
        model.minHeight > 0 && model.minHeight == model.maxHeight)
        return std::max(model.minWidth, model.minHeight);
    return 0;
}

// Whole MB that carries the weight file plus one pass of activations over
// `canvas`, with `vram_mb` at the declared tile - hence at that tile's padded
// canvas - as the reference area. Same basis as BudgetedTileLimit, so the two
// answer the same question about the same budget.
int CanvasBudgetMb(const ModelSpec& model, int canvas)
{
    if (canvas <= 0 || model.tileSize <= 0 || model.vramBytes == 0)
        return 0;
    const double weights = static_cast<double>(WeightBytes(model.weights));
    const double activations = static_cast<double>(model.vramBytes) - weights;
    if (activations <= 0.0)
        return 0;
    const double reference =
        static_cast<double>(model.tileSize) + 2.0 * static_cast<double>(model.overlap);
    if (reference <= 0.0)
        return 0;
    const double area = static_cast<double>(canvas) * canvas / (reference * reference);
    const double bytes = weights + activations * area;
    return static_cast<int>(std::ceil(bytes / (1024.0 * 1024.0)));
}

// The answer for a model that cannot shrink: it keeps one canvas however small the
// tile, so the only way through is a bigger budget, and naming that number is more
// use than repeating the halo arithmetic.
std::string FixedCanvasNote(
    const IvpAiConfig& config, const ModelSpec& model, int canvas, int limit)
{
    std::string note = "the " + std::to_string(config.max_vram_mb) + " MB budget sustains " +
        std::to_string(limit) + "x" + std::to_string(limit) +
        ", and this model's canvas is fixed at " + std::to_string(canvas) + "x" +
        std::to_string(canvas) + ", so there is no smaller tile to run";
    const int needed = CanvasBudgetMb(model, canvas);
    if (needed > config.max_vram_mb)
        note += "; one pass at that canvas needs about " + std::to_string(needed) + " MB";
    return note;
}

} // namespace

int FittedTile(const IvpAiConfig& config, const ModelSpec& model, AiBackend& backend,
    int tile, std::string& note)
{
    note.clear();
    if (tile <= 0)
        return 0;
    const int limit = BudgetedTileLimit(config, model);
    if (limit <= 0)
        return 0;  // no budget, or no estimate: the caller's plan is the answer

    uint32_t halo = 0;
    std::string error;
    const int canvas = ResolvedCanvas(config, model, backend, tile, halo, error);
    if (canvas == 0)
    {
        note = error;  // unusable for a reason the run itself explains
        return 0;
    }
    if (canvas <= limit)
        return 0;  // the requested plan fits; nothing to answer

    // The halo is resolved for the tile it pads, so the candidate comes from the
    // halo this tile actually needs and is then re-resolved at its own size: a
    // smaller tile clamps its halo, and a fixed-shape export grows it instead.
    int candidate = limit - static_cast<int>(halo) * 2;
    if (candidate <= 0)
    {
        note = "the " + std::to_string(config.max_vram_mb) + " MB budget cannot carry "
            "even the halo the plan needs";
        return 0;
    }

    uint32_t fittedHalo = 0;
    error.clear();
    int fittedCanvas =
        ResolvedCanvas(config, model, backend, candidate, fittedHalo, error);
    if (fittedCanvas == 0)
    {
        // Below half of a fixed canvas there is not even an interior left to pad, so
        // ResolveHalo refuses before the canvas can be compared: same answer either way.
        if (const int fixed = FixedCanvasSide(model); fixed > 0)
        {
            note = FixedCanvasNote(config, model, canvas, limit);
            return 0;
        }
        note = error;
        return 0;
    }
    if (fittedCanvas > limit)
    {
        // A fixed-shape export keeps one canvas however the tile shrinks, so there
        // is no smaller pass to offer; saying so is better than handing back a tile
        // that would be refused for exactly the same reason.
        note = FixedCanvasNote(config, model, fittedCanvas, limit);
        return 0;
    }
    // A canvas that has to be a multiple of the model's alignment cannot be reached by
    // an arbitrary shrink, so step the tile down until the canvas lands on the grid.
    // Only a few pixels are given away, and each step re-resolves the halo because a
    // smaller tile may clamp it.
    if (model.align > 1)
    {
        int aligned = candidate;
        int alignedCanvas = fittedCanvas;
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            const int rest = alignedCanvas % model.align;
            if (rest == 0)
                break;
            aligned -= rest;
            if (aligned <= 0)
                break;
            uint32_t nextHalo = 0;
            error.clear();
            alignedCanvas = ResolvedCanvas(config, model, backend, aligned, nextHalo, error);
            if (alignedCanvas == 0)
                break;
        }
        if (aligned <= 0 || alignedCanvas == 0 || alignedCanvas % model.align != 0 ||
            alignedCanvas > limit)
        {
            note = "the " + std::to_string(config.max_vram_mb) + " MB budget allows " +
                std::to_string(candidate) + "x" + std::to_string(candidate) +
                ", but this model needs its canvas aligned to " +
                std::to_string(model.align) + " px and no smaller tile lands on that grid";
            return 0;
        }
        candidate = aligned;
        fittedCanvas = alignedCanvas;
    }
    const bool belowMinimum = (model.minWidth > 0 && candidate < model.minWidth) ||
        (model.minHeight > 0 && candidate < model.minHeight);
    if (belowMinimum)
    {
        note = "the " + std::to_string(config.max_vram_mb) + " MB budget allows " +
            std::to_string(candidate) + "x" + std::to_string(candidate) +
            ", below the model's minimum " + std::to_string(model.minWidth) + "x" +
            std::to_string(model.minHeight);
        return 0;
    }
    note = "tile " + std::to_string(tile) + " shrinks to " + std::to_string(candidate) +
        " to fit the " + std::to_string(config.max_vram_mb) + " MB budget";
    if (model.align > 1)
        note += ", aligned to its " + std::to_string(model.align) + " px canvas grid";
    return candidate;
}

IvpStatus RunTile(uint32_t opcode, const IvpAiConfig& config, const ModelSpec& model,
    AiBackend& backend, const uint8_t* input, int width, int height,
    int inputStride, uint8_t* output, int outputStride, std::string& error)
{
    if (input == nullptr || output == nullptr || width <= 0 || height <= 0)
    {
        error = "AI op requires a non-empty input and output";
        return IVP_STATUS_INVALID_ARGUMENT;
    }
    if (inputStride < width * 4)
    {
        error = "input stride is smaller than the row";
        return IVP_STATUS_INVALID_ARGUMENT;
    }

    const int scale = ResolveScale(opcode, config, model, error);
    if (scale <= 0)
        return IVP_STATUS_INVALID_ARGUMENT;

    const int targetWidth = width * scale;
    const int targetHeight = height * scale;
    if (outputStride < targetWidth * 4)
    {
        error = "output stride is smaller than the row";
        return IVP_STATUS_INVALID_ARGUMENT;
    }

    uint32_t halo = 0;
    const IvpStatus haloStatus = ResolveHalo(config, model, backend, width, height, halo,
        error);
    if (haloStatus != IVP_STATUS_OK)
        return haloStatus;
    const int padding = static_cast<int>(halo);
    const int paddedWidth = width + padding * 2;
    const int paddedHeight = height + padding * 2;

    // Before allocating anything: the padded tile is what the engine will see,
    // so the manifest window is checked against that, not against the caller's
    // interior size.
    if (!CheckModelGeometry(model, paddedWidth, paddedHeight, error))
        return IVP_STATUS_INVALID_ARGUMENT;

    // The backend only ever sees one tile and cannot tell the host which number
    // to lower, so a budget that cannot carry this tile is refused here, with the
    // largest tile that would fit. Manifests that declare no estimate, and
    // requests that set no budget, both leave this a no-op.
    const int tileLimit = BudgetedTileLimit(config, model);
    if (tileLimit > 0 && std::max(paddedWidth, paddedHeight) > tileLimit)
    {
        // The number offered here is what FittedTile would hand back, so it has to
        // respect the model's canvas alignment as well: a limit off the grid is not a
        // tile the run could accept.
        int canvasLimit = tileLimit;
        if (model.align > 1)
            canvasLimit -= tileLimit % model.align;
        const int interiorLimit = canvasLimit - padding * 2;
        error = "tile " + std::to_string(width) + "x" + std::to_string(height) +
            " pads to " + std::to_string(paddedWidth) + "x" +
            std::to_string(paddedHeight) + " and does not fit the " +
            std::to_string(config.max_vram_mb) + " MB budget this request allows; " +
            (interiorLimit > 0
                ? "the largest tile that fits at this halo is " +
                    std::to_string(interiorLimit) + "x" + std::to_string(interiorLimit)
                : std::string("even the halo alone exceeds the budget"));
        return IVP_STATUS_OUT_OF_MEMORY;
    }

    std::vector<uint8_t> paddedInput(
        static_cast<std::size_t>(paddedWidth) * paddedHeight * 4);
    PadRgba(input, width, height, inputStride, paddedInput.data(),
        paddedWidth, paddedHeight, padding);

    // The engine writes the whole padded result; cropping afterwards is cheaper
    // and safer than asking every backend to honour a crop rectangle.
    std::vector<uint8_t> paddedOutput(
        static_cast<std::size_t>(paddedWidth) * scale * paddedHeight * scale * 4);

    TileRequest request;
    request.opcode = opcode;
    request.in = paddedInput.data();
    request.inWidth = paddedWidth;
    request.inHeight = paddedHeight;
    request.inStride = paddedWidth * 4;
    request.out = paddedOutput.data();
    request.outWidth = paddedWidth * scale;
    request.outHeight = paddedHeight * scale;
    request.outStride = paddedWidth * scale * 4;
    request.scale = scale;
    request.backend = config.backend;
    request.precision = config.precision;
    request.warmup = config.warmup;
    request.maxVramMb = config.max_vram_mb;
    request.modelId = model.id;
    request.weights = model.weights;

    const IvpStatus status = backend.Run(request, error);
    if (status != IVP_STATUS_OK)
        return status;

    CropRgba(paddedOutput.data(), paddedWidth * scale * 4,
        padding * scale, padding * scale, targetWidth, targetHeight,
        output, outputStride);
    return IVP_STATUS_OK;
}

bool CheckModelGeometry(const ModelSpec& model, int width, int height,
    std::string& error)
{
    const bool tooSmall = (model.minWidth > 0 && width < model.minWidth) ||
        (model.minHeight > 0 && height < model.minHeight);
    if (tooSmall)
    {
        error = "tile " + std::to_string(width) + "x" + std::to_string(height) +
            " is below the model's minimum " + std::to_string(model.minWidth) + "x" +
            std::to_string(model.minHeight) + "; increase the tile size";
        return false;
    }
    const bool tooLarge = (model.maxWidth > 0 && width > model.maxWidth) ||
        (model.maxHeight > 0 && height > model.maxHeight);
    if (tooLarge)
    {
        error = "tile " + std::to_string(width) + "x" + std::to_string(height) +
            " exceeds the model's maximum " + std::to_string(model.maxWidth) + "x" +
            std::to_string(model.maxHeight) + "; reduce the tile size";
        return false;
    }
    // A dynamic-shape export can still need an aligned canvas: the padding and the
    // un-patch have to agree, and the graph only finds out in the middle of a run.
    if (model.align > 1)
    {
        const int restWidth = width % model.align;
        const int restHeight = height % model.align;
        if (restWidth != 0 || restHeight != 0)
        {
            error = "the tile pads to " + std::to_string(width) + "x" +
                std::to_string(height) + ", which is not a multiple of the model's " +
                std::to_string(model.align) + " px alignment; a canvas of " +
                std::to_string(width - restWidth) + "x" +
                std::to_string(height - restHeight) + " would be";
            return false;
        }
    }
    return true;
}

} // namespace ImageAI
