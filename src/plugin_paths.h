#ifndef IMAGEAI_PLUGIN_PATHS_H
#define IMAGEAI_PLUGIN_PATHS_H

#include <string>

namespace ImageAI {

// Directory that holds `models.conf` and the weight files.
//
// Resolution order: $IMAGEAI_MODELS_DIR, then `<plugin dir>/models`, then
// `./models`. The environment variable exists so a developer can point at a
// shared model cache without copying gigabytes next to the DLL; the sibling
// default is what the release bundle ships.
std::string ModelsDirectory();

// Directory holding this shared library, empty when it cannot be resolved.
// The inference runtime is looked up here first: the release bundle ships it
// beside the plugin, and the sandbox starts in an arbitrary working directory.
std::string ModuleFileDirectory();

} // namespace ImageAI

#endif // IMAGEAI_PLUGIN_PATHS_H
