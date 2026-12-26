#ifndef IMAGEAI_SHA256_H
#define IMAGEAI_SHA256_H

// SHA-256, for the one thing this plugin needs a hash for: proving that a weight
// file on disk is the file the manifest names.
//
// Written out instead of pulled in as a dependency because the plugin is shipped
// as a portable download with a static CRT and three source files of its own;
// OpenSSL or a crypto helper DLL would be a new deployment requirement for a
// single 120-line function. Windows has BCrypt and macOS has CommonCrypto, but a
// per-platform branch would mean the sandbox's integrity story differs per OS.

#include <cstddef>
#include <cstdint>
#include <string>

namespace ImageAI {

// Lowercase hex digest of `size` bytes at `data`.
std::string Sha256Hex(const void* data, std::size_t size);

// Digest of a whole file, read in chunks so a 2 GB weight file never lands in
// memory. Returns false with a reason when the file cannot be read.
bool Sha256File(const std::string& path, std::string& hex, std::string& error);

} // namespace ImageAI

#endif // IMAGEAI_SHA256_H
