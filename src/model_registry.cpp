#include "model_registry.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "imageplugin/ai.h"
#include "sha256.h"

namespace ImageAI {
namespace {

std::string Trim(const std::string& value)
{
    const char* kSpace = " \t\r\n";
    const std::size_t first = value.find_first_not_of(kSpace);
    if (first == std::string::npos)
        return std::string();
    const std::size_t last = value.find_last_not_of(kSpace);
    return value.substr(first, last - first + 1);
}

std::string Lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char ch) { return static_cast<char>(ch >= 'A' && ch <= 'Z' ? ch + 32 : ch); });
    return value;
}

// Fixed-size C string fields: the wire layout cannot carry pointers, so every
// text is copied with truncation and a guaranteed terminator.
void CopyText(char* destination, std::size_t capacity, const std::string& text)
{
    if (destination == nullptr || capacity == 0)
        return;
    std::memset(destination, 0, capacity);
    const std::size_t count = std::min(capacity - 1, text.size());
    std::memcpy(destination, text.data(), count);
}

std::vector<std::string> SplitList(const std::string& text)
{
    std::vector<std::string> items;
    std::size_t start = 0;
    while (start <= text.size())
    {
        const std::size_t comma = text.find(',', start);
        const std::size_t end = comma == std::string::npos ? text.size() : comma;
        const std::string item = Lower(Trim(text.substr(start, end - start)));
        if (!item.empty())
            items.push_back(item);
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return items;
}

struct NamedOpcode
{
    const char* name;
    uint32_t opcode;
};

const NamedOpcode kOpNames[] = {
    { "superres", IVP_OP_AI_SUPERRES },
    { "restore", IVP_OP_AI_RESTORE },
    { "denoise", IVP_OP_AI_DENOISE },
    { "matting", IVP_OP_AI_MATTING },
    { "inpaint", IVP_OP_AI_INPAINT },
    { "segment", IVP_OP_AI_SEGMENT },
    { "caption", IVP_OP_AI_CAPTION },
};

const NamedOpcode kBackendNames[] = {
    { "cpu", IVP_AI_BACKEND_CPU },
    { "dml", IVP_AI_BACKEND_DML },
    { "coreml", IVP_AI_BACKEND_CORE_ML },
    { "vulkan", IVP_AI_BACKEND_VULKAN },
};

// "dml,coreml" for a set of bits, so a trimmed manifest can name what it lost
// instead of only saying that something changed.
std::string MaskToText(uint32_t mask)
{
    std::string text;
    for (const NamedOpcode& entry : kBackendNames)
    {
        if ((mask & (1u << entry.opcode)) == 0)
            continue;
        if (!text.empty())
            text += ",";
        text += entry.name;
    }
    return text;
}

int32_t ToInt(const std::string& value)
{
    try
    {
        return static_cast<int32_t>(std::stol(value));
    }
    catch (...)
    {
        return 0;
    }
}

// A model is callable only when all three hold. Kept in one place so the
// manifest and the call path cannot answer differently.
bool ModelIsAvailable(const ModelSpec& model, uint32_t supportedBackends, std::string& reason)
{
    if (model.opMask == 0)
    {
        reason = "model declares no opcode";
        return false;
    }
    if (!model.installed)
    {
        reason = model.reason.empty() ? std::string("weights are missing") : model.reason;
        return false;
    }
    if ((model.backendMask & supportedBackends) == 0)
    {
        reason = "no supported inference backend in this build";
        return false;
    }
    reason.clear();
    return true;
}

} // namespace

uint32_t ModelRegistry::ParseOpMask(const std::string& text)
{
    uint32_t mask = 0;
    for (const std::string& item : SplitList(text))
    {
        for (const NamedOpcode& entry : kOpNames)
        {
            if (item == entry.name)
            {
                mask |= IVP_CAP_BIT(entry.opcode);
                break;
            }
        }
    }
    return mask;
}

uint32_t ModelRegistry::ParseBackendMask(const std::string& text)
{
    uint32_t mask = 0;
    for (const std::string& item : SplitList(text))
    {
        for (const NamedOpcode& entry : kBackendNames)
        {
            if (item == entry.name)
            {
                mask |= 1u << entry.opcode;
                break;
            }
        }
    }
    return mask;
}

bool ModelRegistry::LoadFromDirectory(const std::string& dir, std::string& error)
{
    models_.clear();
    directory_ = dir;
    error.clear();
    if (dir.empty())
        return true;

    namespace fs = std::filesystem;
    const fs::path confPath = fs::path(dir) / "models.conf";
    std::error_code ec;
    if (!fs::exists(confPath, ec))
        return true; // no manifest yet: advertise nothing rather than fail

    std::ifstream file(confPath);
    if (!file)
    {
        error = "cannot open " + confPath.string();
        return false;
    }

    ModelSpec* current = nullptr;
    std::string line;
    int lineNumber = 0;
    while (std::getline(file, line))
    {
        ++lineNumber;
        const std::string text = Trim(line);
        if (text.empty() || text.front() == '#' || text.front() == ';')
            continue;

        if (text.front() == '[' && text.back() == ']')
        {
            ModelSpec spec;
            spec.id = Trim(text.substr(1, text.size() - 2));
            if (spec.id.empty())
            {
                error = "models.conf:" + std::to_string(lineNumber) + ": empty model id";
                return false;
            }
            models_.push_back(spec);
            current = &models_.back();
            continue;
        }

        const std::size_t equals = text.find('=');
        if (equals == std::string::npos)
        {
            error = "models.conf:" + std::to_string(lineNumber) + ": expected key = value";
            return false;
        }
        if (current == nullptr)
        {
            error = "models.conf:" + std::to_string(lineNumber) + ": key outside a [model] section";
            return false;
        }

        const std::string key = Lower(Trim(text.substr(0, equals)));
        const std::string value = Trim(text.substr(equals + 1));
        // Unknown keys are ignored on purpose: a manifest written by a newer
        // release must not break an older plugin that only wants the fields it
        // understands.
        if (key == "name")
            current->name = value;
        else if (key == "version")
            current->version = value;
        else if (key == "license")
            current->license = value;
        else if (key == "weights")
            current->weights = value;
        else if (key == "sha256")
            current->sha256 = value;
        else if (key == "ops")
            current->opMask = ParseOpMask(value);
        else if (key == "backends")
            current->backendMask = ParseBackendMask(value);
        else if (key == "scale")
            current->scale = ToInt(value);
        else if (key == "min_width")
            current->minWidth = ToInt(value);
        else if (key == "min_height")
            current->minHeight = ToInt(value);
        else if (key == "max_width")
            current->maxWidth = ToInt(value);
        else if (key == "max_height")
            current->maxHeight = ToInt(value);
        else if (key == "tile")
            current->tileSize = static_cast<uint32_t>(std::max(0, ToInt(value)));
        else if (key == "overlap")
            current->overlap = static_cast<uint32_t>(std::max(0, ToInt(value)));
        else if (key == "vram_mb")
            current->vramBytes = static_cast<uint64_t>(std::max(0, ToInt(value))) * 1024ull * 1024ull;
        else if (key == "align")
            current->align = std::max(0, ToInt(value));
    }

    for (ModelSpec& model : models_)
    {
        if (model.name.empty())
            model.name = model.id;
        if (model.weights.empty())
        {
            model.installed = false;
            model.reason = "model has no weights file";
            continue;
        }
        fs::path weightsPath(model.weights);
        if (weightsPath.is_relative())
            weightsPath = fs::path(dir) / weightsPath;
        model.weights = weightsPath.lexically_normal().string();

        std::error_code sizeEc;
        const auto size = fs::file_size(weightsPath, sizeEc);
        model.installed = !sizeEc && fs::exists(weightsPath, sizeEc);
        if (model.installed)
            model.weightBytes = static_cast<uint64_t>(size);
        else
            model.reason = "weights not found: " + model.weights;

        // The manifest may pin the weight file by hash. A mismatch is treated as
        // "not installed" rather than a warning: a truncated download or a
        // substituted file produces plausible-looking pixels, and the hash is the
        // only thing that distinguishes it from the real weights.
        if (model.installed && !model.sha256.empty())
        {
            std::string actual;
            std::string hashError;
            if (!Sha256File(model.weights, actual, hashError))
            {
                model.installed = false;
                model.reason = "weights cannot be hashed: " + hashError;
            }
            else if (actual != Lower(model.sha256))
            {
                model.installed = false;
                model.reason = "weights sha256 mismatch, expected " +
                    Lower(model.sha256).substr(0, 16) + "...";
            }
        }
    }

    return true;
}

const ModelSpec* ModelRegistry::Find(const std::string& id) const
{
    for (const ModelSpec& model : models_)
    {
        if (model.id == id)
            return &model;
    }
    return nullptr;
}

const ModelSpec* ModelRegistry::FindForOp(uint32_t opcode) const
{
    const uint32_t bit = IVP_CAP_BIT(opcode);
    for (const ModelSpec& model : models_)
    {
        if ((model.opMask & bit) != 0)
            return &model;
    }
    return nullptr;
}

std::size_t ModelRegistry::Serialize(void* out, std::size_t capacity,
    uint32_t opcodeFilter, bool includeUnavailable, uint32_t capabilities,
    uint32_t supportedBackends) const
{
    if (out == nullptr || capacity < sizeof(IvpAiModelHeader))
        return 0;

    uint8_t* base = static_cast<uint8_t*>(out);
    std::size_t offset = sizeof(IvpAiModelHeader);
    uint32_t recordCount = 0;
    uint64_t totalWeights = 0;
    uint64_t totalVram = 0;

    for (const ModelSpec& model : models_)
    {
        if (opcodeFilter != 0 && (model.opMask & IVP_CAP_BIT(opcodeFilter)) == 0)
            continue;

        std::string reason;
        const bool available = ModelIsAvailable(model, supportedBackends, reason);
        if (!available && !includeUnavailable)
            continue;
        // Report what this build can run, not what the manifest hoped for: a
        // manifest written on a machine with a working DirectML runtime should not
        // make the host offer a GPU path here. The declared mask is only trimmed
        // when it is disjoint-safe, i.e. something is left to run.
        const uint32_t usableMask = model.backendMask & supportedBackends;
        if (usableMask != 0 && usableMask != model.backendMask && reason.empty())
        {
            reason = "manifest declares " + MaskToText(model.backendMask) +
                "; this build runs " + MaskToText(usableMask);
        }
        // Records are all-or-nothing: a half record would make the host read
        // garbage past its own manifest bound.
        if (offset + sizeof(IvpAiModelInfo) > capacity)
            break;

        IvpAiModelInfo info{};
        info.struct_size = sizeof(IvpAiModelInfo);
        info.op_mask = model.opMask;
        // The intersection, so the host never builds a GPU path off a manifest
        // written elsewhere. Falling back to the declared mask only when nothing
        // is left keeps an unavailable record self-describing.
        info.backend_mask = usableMask != 0 ? usableMask : model.backendMask;
        info.scale = model.scale;
        info.min_width = model.minWidth;
        info.min_height = model.minHeight;
        info.max_width = model.maxWidth;
        info.max_height = model.maxHeight;
        info.tile_size = model.tileSize;
        info.overlap = model.overlap;
        info.weight_bytes = model.weightBytes;
        info.vram_bytes = model.vramBytes;
        info.flags = 0;
        if (model.installed)
            info.flags |= IVP_AI_MODEL_FLAG_INSTALLED;
        if (available)
            info.flags |= IVP_AI_MODEL_FLAG_AVAILABLE;
        const uint32_t gpuBits = (1u << IVP_AI_BACKEND_DML) | (1u << IVP_AI_BACKEND_CORE_ML) |
            (1u << IVP_AI_BACKEND_VULKAN);
        if ((info.backend_mask & gpuBits) != 0)
            info.flags |= IVP_AI_MODEL_FLAG_GPU_PREFERRED;
        CopyText(info.id, sizeof(info.id), model.id);
        CopyText(info.name, sizeof(info.name), model.name);
        CopyText(info.version, sizeof(info.version), model.version);
        CopyText(info.license, sizeof(info.license), model.license);
        CopyText(info.sha256, sizeof(info.sha256), model.sha256);
        CopyText(info.reason, sizeof(info.reason), reason);

        std::memcpy(base + offset, &info, sizeof(info));
        offset += sizeof(info);
        ++recordCount;
        totalWeights += model.weightBytes;
        totalVram += model.vramBytes;
    }

    IvpAiModelHeader header{};
    header.magic = IVP_AI_MODELS_MAGIC;
    header.version = IVP_AI_MODELS_VERSION;
    header.struct_size = sizeof(IvpAiModelHeader);
    header.record_size = sizeof(IvpAiModelInfo);
    header.record_count = recordCount;
    header.total_weight_bytes = totalWeights;
    header.total_vram_bytes = totalVram;
    header.capabilities = capabilities;
    std::memcpy(base, &header, sizeof(header));
    return offset;
}

} // namespace ImageAI
