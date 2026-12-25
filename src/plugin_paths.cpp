#include "plugin_paths.h"

#include <cstdlib>
#include <filesystem>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace ImageAI {
namespace {

// Module of this shared library, asked from an address inside it: the plugin
// has no idea where the sandbox put it, and the host must not have to tell it.
std::string ModuleDirectory()
{
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&ModuleDirectory), &module) ||
        module == nullptr)
    {
        return std::string();
    }
    wchar_t buffer[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(module, buffer, MAX_PATH);
    if (length == 0 || length >= MAX_PATH)
        return std::string();
    return std::filesystem::path(std::wstring(buffer, length)).parent_path().u8string();
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&ModuleDirectory), &info) == 0 ||
        info.dli_fname == nullptr)
    {
        return std::string();
    }
    return std::filesystem::path(info.dli_fname).parent_path().u8string();
#endif
}

} // namespace

std::string ModuleFileDirectory()
{
    return ModuleDirectory();
}

std::string ModelsDirectory()
{
    if (const char* override = std::getenv("IMAGEAI_MODELS_DIR"))
    {
        if (override[0] != '\0')
            return std::string(override);
    }

    const std::string moduleDir = ModuleDirectory();
    if (!moduleDir.empty())
    {
        // Plain concatenation, not path::operator/: moduleDir is already UTF-8
        // bytes and converting them back through a std::string path on Windows
        // would reinterpret them in the ANSI code page.
        std::string result = moduleDir;
        if (result.back() != '/' && result.back() != '\\')
            result.push_back(std::filesystem::path::preferred_separator);
        result += "models";
        return result;
    }

    return std::string("models");
}

} // namespace ImageAI
