#include <cstdio>

#include "custom/primitives.hip.h"

using moonbright::pagemold::custom::PageShiftFromSize;
using moonbright::pagemold::custom::kPteFlagValid;
using moonbright::pagemold::custom::kPteFlagSystem;
using moonbright::pagemold::custom::kPteFlagSnooped;
using moonbright::pagemold::custom::kPteFlagRead;
using moonbright::pagemold::custom::kPteFlagWrite;
using moonbright::pagemold::custom::kPteDefaultFlags;

int main() {
    constexpr size_t k2MB = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t k4KB = 4096ULL;

    // Test PageShiftFromSize
    const uint32_t shift_2mb = PageShiftFromSize(k2MB);
    const uint32_t shift_4kb = PageShiftFromSize(k4KB);

    if (shift_2mb != 21U) {
        std::printf("FAIL: 2MB page shift mismatch: got=%u expected=21\n", shift_2mb);
        return 1;
    }
    if (shift_4kb != 12U) {
        std::printf("FAIL: 4KB page shift mismatch: got=%u expected=12\n", shift_4kb);
        return 1;
    }

    // Test GFX9 PTE flags
    if (kPteFlagValid != 0x1ULL) {
        std::printf("FAIL: kPteFlagValid mismatch: got=0x%llx expected=0x1\n",
                    static_cast<unsigned long long>(kPteFlagValid));
        return 1;
    }
    if (kPteFlagSystem != 0x2ULL) {
        std::printf("FAIL: kPteFlagSystem mismatch: got=0x%llx expected=0x2\n",
                    static_cast<unsigned long long>(kPteFlagSystem));
        return 1;
    }
    if (kPteFlagRead != 0x20ULL) {
        std::printf("FAIL: kPteFlagRead mismatch: got=0x%llx expected=0x20\n",
                    static_cast<unsigned long long>(kPteFlagRead));
        return 1;
    }
    if (kPteFlagWrite != 0x40ULL) {
        std::printf("FAIL: kPteFlagWrite mismatch: got=0x%llx expected=0x40\n",
                    static_cast<unsigned long long>(kPteFlagWrite));
        return 1;
    }

    if (kPteFlagSnooped != 0x4ULL) {
        std::printf("FAIL: kPteFlagSnooped mismatch: got=0x%llx expected=0x4\n",
                    static_cast<unsigned long long>(kPteFlagSnooped));
        return 1;
    }

    // PageMold's AMD raw-VA path writes VRAM leaf PTEs, matching the driver
    // bootstrap path: valid | snooped | readable | writeable.
    // = 0x1 | 0x4 | 0x20 | 0x40 = 0x65
    const uint64_t expected_default = 0x65ULL;
    if (kPteDefaultFlags != expected_default) {
        std::printf("FAIL: kPteDefaultFlags mismatch: got=0x%llx expected=0x%llx\n",
                    static_cast<unsigned long long>(kPteDefaultFlags),
                    static_cast<unsigned long long>(expected_default));
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
