#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <drm/amdgpu_drm.h>

#include "backend/amd/hal.h"
#include "custom/primitives.hip.h"
#include "umd_api.h"

using moonbright::pagemold::amd::hal::AmdBackendState;
using moonbright::pagemold::amd::hal::AmdUuid;
using moonbright::pagemold::amd::hal::HalResult;
using moonbright::pagemold::amd::hal::PteTemplate;
using moonbright::pagemold::custom::copy_qwords;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemExportUserPageTable;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::Status;

namespace {

int FindHipAmdRenderFd() {
    DIR* d = opendir("/proc/self/fd");
    if (!d) {
        return -1;
    }

    int found_fd = -1;
    struct dirent* ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (ent->d_name[0] == '.') {
            continue;
        }

        char fdpath[272];
        char link[256];
        std::snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%s", ent->d_name);
        ssize_t n = readlink(fdpath, link, sizeof(link) - 1);
        if (n < 0) {
            continue;
        }
        link[n] = '\0';
        if (std::strstr(link, "renderD") == nullptr) {
            continue;
        }

        const char* base = std::strrchr(link, '/');
        if (!base) {
            continue;
        }
        ++base;

        char sysfs[256];
        std::snprintf(sysfs, sizeof(sysfs), "/sys/class/drm/%s/device/vendor", base);
        FILE* f = std::fopen(sysfs, "r");
        if (!f) {
            continue;
        }

        unsigned vendor = 0;
        const bool ok = std::fscanf(f, "%x", &vendor) == 1;
        std::fclose(f);
        if (!ok || vendor != 0x1002) {
            continue;
        }

        found_fd = std::atoi(ent->d_name);
        break;
    }

    closedir(d);
    return found_fd;
}

bool ComputeShadowIndex(hipDeviceptr_t va, size_t page_size, size_t* out_idx) {
    if (out_idx == nullptr) {
        return false;
    }

    AmdBackendState* state = moonbright::pagemold::amd::hal::get_backend_state();
    if (state == nullptr || !state->gpgt.valid || !state->gpgt.is_flat ||
        state->gpgt.leaf_coverage == 0 || state->gpgt.entries_per_leaf == 0) {
        return false;
    }

    const uint64_t va_u64 = reinterpret_cast<uint64_t>(va);
    const uint64_t first_leaf_start =
        state->gpgt.target_va_start & ~(state->gpgt.leaf_coverage - 1);
    if (va_u64 < first_leaf_start) {
        return false;
    }

    const uint64_t leaf_ordinal =
        (va_u64 - first_leaf_start) / state->gpgt.leaf_coverage;
    if (leaf_ordinal >= state->gpgt.num_leaves) {
        return false;
    }

    const uint64_t in_leaf_offset =
        (va_u64 - first_leaf_start) % state->gpgt.leaf_coverage;
    const uint64_t slot = in_leaf_offset / page_size;
    if (slot >= state->gpgt.entries_per_leaf) {
        return false;
    }

    *out_idx = static_cast<size_t>(leaf_ordinal * state->gpgt.entries_per_leaf + slot);
    return true;
}

bool ReadShadowQwords(hipDeviceptr_t gpgt_va, size_t start_idx, size_t count,
                      std::vector<uint64_t>* out) {
    if (gpgt_va == 0 || count == 0 || out == nullptr) {
        return false;
    }

    out->assign(count, 0);
    uint64_t* staging_dev = nullptr;
    hipError_t herr = hipMalloc(&staging_dev, count * sizeof(uint64_t));
    if (herr != hipSuccess) {
        return false;
    }

    const auto* src = reinterpret_cast<const uint64_t*>(
        reinterpret_cast<uintptr_t>(gpgt_va) + start_idx * sizeof(uint64_t));
    herr = copy_qwords(src, staging_dev, count, nullptr);
    if (herr == hipSuccess) {
        herr = hipDeviceSynchronize();
    }
    if (herr == hipSuccess) {
        herr = hipMemcpy(out->data(), staging_dev, count * sizeof(uint64_t),
                         hipMemcpyDeviceToHost);
    }
    (void)hipFree(staging_dev);
    return herr == hipSuccess;
}

size_t ParseEnvPagesOrDefault(const char* name, size_t default_pages) {
    const char* env = std::getenv(name);
    if (!env || !*env) {
        return default_pages;
    }
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || parsed == 0) {
        return default_pages;
    }
    return static_cast<size_t>(parsed);
}

void DumpNonzeroEntries(const std::vector<uint64_t>& qwords, size_t max_print) {
    size_t nonzero = 0;
    size_t printed = 0;
    size_t prev_idx = 0;
    bool have_prev = false;
    for (size_t i = 0; i < qwords.size(); ++i) {
        if (qwords[i] == 0) {
            continue;
        }
        ++nonzero;
        if (printed < max_print) {
            std::printf("nonzero[%zu]: idx=%zu q0=0x%llx",
                        printed, i,
                        static_cast<unsigned long long>(qwords[i]));
            if (have_prev) {
                std::printf(" delta_idx=%zu", i - prev_idx);
            }
            std::printf("\n");
            ++printed;
        }
        prev_idx = i;
        have_prev = true;
    }
    std::printf("nonzero_total=%zu of %zu qwords\n", nonzero, qwords.size());
}

}  // namespace

int main() {
    hipError_t herr = hipInit(0);
    if (herr != hipSuccess) {
        std::printf("SKIP: hipInit failed: %d\n", static_cast<int>(herr));
        return 77;
    }
    herr = hipSetDevice(0);
    if (herr != hipSuccess) {
        std::printf("SKIP: hipSetDevice failed: %d\n", static_cast<int>(herr));
        return 77;
    }

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t pages = ParseEnvPagesOrDefault("PAGEMOLD_DIAG_PAGES", 4);
    const size_t alloc_size = pages * page_size;

    hipDeviceptr_t canonical_va = 0;
    Status st = MemAddressReserve(alloc_size, page_size, &canonical_va);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemAddressReserve failed: %d\n", static_cast<int>(st));
        return 1;
    }

    MemHandle handle;
    st = MemCreateWithPFN(alloc_size, page_size, &handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemCreateWithPFN failed: %d\n", static_cast<int>(st));
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    const int drm_fd = FindHipAmdRenderFd();
    if (drm_fd < 0) {
        std::printf("FAIL: could not find HIP AMD render fd\n");
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    AmdUuid dummy_uuid = {};
    HalResult hr = moonbright::pagemold::amd::hal::map_handle_to_va(
        drm_fd, drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size,
        0, static_cast<uint32_t>(handle.backend_handle), dummy_uuid);
    if (hr != HalResult::SUCCESS) {
        std::printf("FAIL: map_handle_to_va failed: %d\n", static_cast<int>(hr));
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    hipDeviceptr_t gpgt_va = 0;
    size_t gpgt_map_size = 0;
    st = MemExportUserPageTable(canonical_va, alloc_size, handle, &gpgt_va, &gpgt_map_size);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemExportUserPageTable failed: %d\n", static_cast<int>(st));
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    AmdBackendState* state = moonbright::pagemold::amd::hal::get_backend_state();
    if (state == nullptr || !state->gpgt.valid || !state->gpgt.is_flat) {
        std::printf("FAIL: flat gPGT state not available\n");
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    size_t start_idx = 0;
    if (!ComputeShadowIndex(canonical_va, page_size, &start_idx)) {
        std::printf("FAIL: ComputeShadowIndex failed\n");
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    std::vector<uint64_t> canonical_qwords;
    if (!ReadShadowQwords(gpgt_va, start_idx, pages, &canonical_qwords)) {
        std::printf("FAIL: ReadShadowQwords failed\n");
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    std::vector<uint64_t> full_leaf_qwords;
    const size_t full_qword_count =
        static_cast<size_t>(state->gpgt.num_leaves) * state->gpgt.entries_per_leaf;
    if (full_qword_count != 0 &&
        ReadShadowQwords(gpgt_va, 0, full_qword_count, &full_leaf_qwords)) {
        std::printf("full_leaf_scan: qwords=%zu leaves=%u entries_per_leaf=%u\n",
                    full_qword_count, state->gpgt.num_leaves, state->gpgt.entries_per_leaf);
        DumpNonzeroEntries(full_leaf_qwords, 32);
    } else {
        std::printf("WARN: full leaf scan unavailable\n");
    }

    PteTemplate tpl_default = {};
    hr = moonbright::pagemold::amd::hal::query_pte_template(
        drm_fd, static_cast<uint32_t>(handle.backend_handle), page_size,
        state->gpgt.leaf_level, 0, &tpl_default);
    if (hr != HalResult::SUCCESS) {
        std::printf("FAIL: query_pte_template(default) failed: %d\n", static_cast<int>(hr));
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    constexpr uint32_t kRwxMapFlags =
        AMDGPU_VM_PAGE_READABLE |
        AMDGPU_VM_PAGE_WRITEABLE |
        AMDGPU_VM_PAGE_EXECUTABLE;
    PteTemplate tpl_rwx = {};
    hr = moonbright::pagemold::amd::hal::query_pte_template(
        drm_fd, static_cast<uint32_t>(handle.backend_handle), page_size,
        state->gpgt.leaf_level, kRwxMapFlags, &tpl_rwx);
    if (hr != HalResult::SUCCESS) {
        std::printf("FAIL: query_pte_template(rwx) failed: %d\n", static_cast<int>(hr));
        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
        MemRelease(&handle);
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    std::printf("canonical compare: pages=%zu leaf_level=%u entries_per_leaf=%u leaf_cov=0x%llx start_idx=%zu gpgt_map_size=0x%zx\n",
                pages,
                state->gpgt.leaf_level, state->gpgt.entries_per_leaf,
                static_cast<unsigned long long>(state->gpgt.leaf_coverage),
                start_idx, gpgt_map_size);
    std::printf("template(default): first=0x%llx stride=0x%llx flags=0x%llx addr=0x%llx\n",
                static_cast<unsigned long long>(tpl_default.first_qword),
                static_cast<unsigned long long>(tpl_default.stride_qword),
                static_cast<unsigned long long>(tpl_default.flags),
                static_cast<unsigned long long>(tpl_default.addr));
    std::printf("template(rwx):     first=0x%llx stride=0x%llx flags=0x%llx addr=0x%llx\n",
                static_cast<unsigned long long>(tpl_rwx.first_qword),
                static_cast<unsigned long long>(tpl_rwx.stride_qword),
                static_cast<unsigned long long>(tpl_rwx.flags),
                static_cast<unsigned long long>(tpl_rwx.addr));

    bool all_default_match = true;
    bool all_rwx_match = true;
    for (size_t i = 0; i < pages; ++i) {
        const uint64_t got = canonical_qwords[i];
        const uint64_t expected_default =
            tpl_default.first_qword + i * tpl_default.stride_qword;
        const uint64_t expected_rwx =
            tpl_rwx.first_qword + i * tpl_rwx.stride_qword;
        const uint64_t diff_default = got ^ expected_default;
        const uint64_t diff_rwx = got ^ expected_rwx;
        std::printf("entry[%zu]: canonical=0x%llx default=0x%llx xor_default=0x%llx rwx=0x%llx xor_rwx=0x%llx%s%s\n",
                    i,
                    static_cast<unsigned long long>(got),
                    static_cast<unsigned long long>(expected_default),
                    static_cast<unsigned long long>(diff_default),
                    static_cast<unsigned long long>(expected_rwx),
                    static_cast<unsigned long long>(diff_rwx),
                    (got == expected_default) ? " DEFAULT_MATCH" : "",
                    (got == expected_rwx) ? " RWX_MATCH" : "");
        if (got != expected_default) {
            all_default_match = false;
        }
        if (got != expected_rwx) {
            all_rwx_match = false;
        }
    }

    if (handle.host_pte_qwords.size() >= pages) {
        for (size_t i = 0; i < pages; ++i) {
            std::printf("host_pte[%zu]=0x%llx\n", i,
                        static_cast<unsigned long long>(handle.host_pte_qwords[i]));
        }
    }

    (void)moonbright::pagemold::amd::hal::unmap_va_range(
        drm_fd, reinterpret_cast<uint64_t>(canonical_va), alloc_size, dummy_uuid);
    st = MemRelease(&handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemRelease failed: %d\n", static_cast<int>(st));
        MemAddressFree(canonical_va, alloc_size);
        return 1;
    }

    st = MemAddressFree(canonical_va, alloc_size);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemAddressFree failed: %d\n", static_cast<int>(st));
        return 1;
    }

    if (!all_default_match && !all_rwx_match) {
        std::printf("FAIL: canonical entries differ from both default and RWX synthetic template progressions\n");
        return 2;
    }

    std::printf("OK: canonical entries match at least one synthetic template progression\n");
    return 0;
}
