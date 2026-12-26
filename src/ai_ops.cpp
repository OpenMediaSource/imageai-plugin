#include "ai_ops.h"

#include <algorithm>
#include <cstring>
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

    const int padding = static_cast<int>(ResolveOverlap(config, model, width, height));
    const int paddedWidth = width + padding * 2;
    const int paddedHeight = height + padding * 2;

    // Before allocating anything: the padded tile is what the engine will see,
    // so the manifest window is checked against that, not against the caller's
    // interior size.
    if (!CheckModelGeometry(model, paddedWidth, paddedHeight, error))
        return IVP_STATUS_INVALID_ARGUMENT;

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
    return true;
}

} // namespace ImageAI
