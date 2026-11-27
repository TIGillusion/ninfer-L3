// Windows bring-up stub for media acquisition: throws for every source kind.
// The full implementation (URL fetch via curl, path/data reads) is the Linux
// build; the native-Windows port runs text-only bring-up first, and vision
// requests fail downstream at the media-decode stub with the same discipline.
#include "product/media_acquire/acquire.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::product::media_acquire {

std::vector<std::uint8_t> acquire_bytes(const Source& source, const Policy& policy) {
    (void)policy;
    throw std::invalid_argument(
        "media acquisition is unavailable in this Windows build (source kind "
        + std::to_string(static_cast<int>(source.kind)) + ")");
}

} // namespace ninfer::product::media_acquire
