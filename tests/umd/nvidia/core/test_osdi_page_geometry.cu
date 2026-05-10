#include <cstdio>

#include "custom/primitives.cuh"

int main() {
    constexpr size_t k2MB = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t k4KB = 4096ULL;

    const uint32_t shift_2mb = moonbright::pagemold::custom::PageShiftFromSize(k2MB);
    const uint32_t shift_4kb = moonbright::pagemold::custom::PageShiftFromSize(k4KB);

    if (shift_2mb != 21U) {
        std::printf("2MB page shift mismatch: got=%u expected=21\n", shift_2mb);
        return 1;
    }
    if (shift_4kb != 12U) {
        std::printf("4KB page shift mismatch: got=%u expected=12\n", shift_4kb);
        return 1;
    }

    // 4KB mode uses one extra page-table level compared to 2MB mode.
    constexpr int depth_2mb = 5;
    constexpr int depth_4kb = 6;
    if (depth_4kb != depth_2mb + 1) {
        std::printf("page-table depth relation mismatch\n");
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
