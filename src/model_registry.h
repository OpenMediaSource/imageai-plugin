#ifndef IMAGEAI_MODEL_REGISTRY_H
#define IMAGEAI_MODEL_REGISTRY_H

// Model manifest: what this installation can run.
//
// The list lives on disk (`<models>/models.conf`) and not in the binary,
// because weights are distributed separately from the plugin and a user may
// drop in a model the build never shipped. The registry parses that file once at
// create() and answers both the host's IVP_OP_QUERY_MODELS request and the
// model lookup of every AI call, so the two can never disagree about what is
// installed.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ImageAI {

struct ModelSpec
{
    std::string id;
    std::string name;
    std::string version;
    std::string license;
    std::string weights;        // absolute path to the weight file
    std::string sha256;         // lowercase hex; verified at load when non-empty
    uint32_t opMask = 0;        // IVP_CAP_BIT(IVP_OP_AI_*)
    uint32_t backendMask = 0;   // 1 << IVP_AI_BACKEND_*
    int32_t scale = 0;          // 0 = not an upscaler
    int32_t minWidth = 0;
    int32_t minHeight = 0;
    int32_t maxWidth = 0;       // 0 = unlimited
    int32_t maxHeight = 0;
    uint32_t tileSize = 0;      // recommended tile edge, 0 = plugin default
    uint32_t overlap = 0;       // recommended padding per side
    // The padded canvas must be a multiple of this, 0 or 1 = no constraint. A
    // dynamic-shape export can still demand it: Swin2SR pads to its 8 px window
    // internally and then un-patches at the size it was handed, so a 99x99 canvas
    // fails inside the graph with a reshape error rather than anywhere useful.
    int32_t align = 0;
    uint64_t weightBytes = 0;
    uint64_t vramBytes = 0;
    bool installed = false;     // weight file is present
    std::string reason;         // why it cannot run, empty when it can
};

class ModelRegistry
{
public:
    // Reads `<dir>/models.conf`. A missing file is not an error: the plugin then
    // simply advertises no models, which is the honest state of a fresh install.
    bool LoadFromDirectory(const std::string& dir, std::string& error);

    const ModelSpec* Find(const std::string& id) const;
    // First model that declares `opcode`, in file order. The caller still has to
    // check that it is runnable here; this is a lookup, not a promise.
    const ModelSpec* FindForOp(uint32_t opcode) const;

    const std::vector<ModelSpec>& All() const { return models_; }
    const std::string& Directory() const { return directory_; }

    // Serializes the manifest blob (imageplugin/ai.h) into `out`. Returns the
    // bytes written, or 0 when the buffer cannot even hold the header. Records
    // that do not fit are dropped whole.
    std::size_t Serialize(void* out, std::size_t capacity, uint32_t opcodeFilter,
        bool includeUnavailable, uint32_t capabilities,
        uint32_t supportedBackends) const;

    // "superres,denoise" -> IVP_CAP_BIT(IVP_OP_AI_SUPERRES) | ...
    static uint32_t ParseOpMask(const std::string& text);
    // "cpu,dml" -> (1 << IVP_AI_BACKEND_CPU) | (1 << IVP_AI_BACKEND_DML)
    static uint32_t ParseBackendMask(const std::string& text);

private:
    std::vector<ModelSpec> models_;
    std::string directory_;
};

} // namespace ImageAI

#endif // IMAGEAI_MODEL_REGISTRY_H
