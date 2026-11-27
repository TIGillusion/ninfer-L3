// Windows bring-up stub: same interface as decode.cpp, throws on every call.
// The native-Windows build (NINFER_WINDOWS_PORT) has no ffmpeg dependency yet;
// text serving is the bring-up target and vision requests fail with a clean,
// attributed error instead of silently corrupting anything. The Linux build
// never compiles this file.
#include "media/decode/decode.h"

#include <stdexcept>
#include <string>

namespace ninfer::media::decode {
namespace {

[[noreturn]] void unavailable(const char* what) {
    throw Error{ErrorKind::InvalidInput,
                std::string("media decode is unavailable in this Windows build: ") + what};
}

} // namespace

ImageInfo inspect_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    (void)bytes;
    (void)policy;
    unavailable("inspect_image");
}

VideoInfo inspect_video(std::span<const std::uint8_t> bytes, const Policy& policy,
                        double target_fps, int min_frames, int max_frames) {
    (void)bytes;
    (void)policy;
    (void)target_fps;
    (void)min_frames;
    (void)max_frames;
    unavailable("inspect_video");
}

Image decode_image(std::span<const std::uint8_t> bytes, const Policy& policy) {
    (void)bytes;
    (void)policy;
    unavailable("decode_image");
}

Video decode_video(std::span<const std::uint8_t> bytes, const Policy& policy, double target_fps,
                   int min_frames, int max_frames) {
    (void)bytes;
    (void)policy;
    (void)target_fps;
    (void)min_frames;
    (void)max_frames;
    unavailable("decode_video");
}

} // namespace ninfer::media::decode
