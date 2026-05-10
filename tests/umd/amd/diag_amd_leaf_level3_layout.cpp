#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "backend/amd/hal.h"
#include "custom/primitives.hip.h"
#include "umd_api.h"

using moonbright::pagemold::amd::hal::AmdBackendState;
using moonbright::pagemold::amd::hal::AmdUuid;
using moonbright::pagemold::amd::hal::HalResult;
using moonbright::pagemold::custom::copy_qwords;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemExportUserPageTable;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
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

size_t ParseEnvOrDefault(const char* name, size_t default_value) {
    const char* env = std::getenv(name);
    if (!env || !*env) {
        return default_value;
    }
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || parsed == 0) {
        return default_value;
    }
    return static_cast<size_t>(parsed);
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

void DumpEntries(const std::vector<uint64_t>& qwords, size_t start, size_t count,
                 const char* tag) {
    std::printf("%s dump: start=%zu count=%zu\n", tag, start, count);
    for (size_t i = 0; i < count && start + i < qwords.size(); ++i) {
        std::printf("  [%zu] = 0x%llx\n",
                    start + i,
                    static_cast<unsigned long long>(qwords[start + i]));
    }
}

void DumpNonzeroSummary(const std::vector<uint64_t>& qwords, size_t max_print) {
    size_t nonzero = 0;
    size_t printed = 0;
    for (size_t i = 0; i < qwords.size(); ++i) {
        if (qwords[i] == 0) {
            continue;
        }
        ++nonzero;
        if (printed < max_print) {
            std::printf("nonzero[%zu]: idx=%zu q0=0x%llx\n",
                        printed, i,
                        static_cast<unsigned long long>(qwords[i]));
            ++printed;
        }
    }
    std::printf("nonzero_total=%zu / %zu\n", nonzero, qwords.size());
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
    const size_t pages = 4;
    const size_t alloc_size = pages * page_size;
    const size_t max_attempts = ParseEnvOrDefault("PAGEMOLD_DIAG_ATTEMPTS", 16);

    const int drm_fd = FindHipAmdRenderFd();
    if (drm_fd < 0) {
        std::printf("FAIL: could not find HIP AMD render fd\n");
        return 1;
    }

    for (size_t attempt = 1; attempt <= max_attempts; ++attempt) {
        // Warm up the VM with a successful 4MB raw mapping. This mirrors the
        // sequence that naturally produced leaf_level=3 in the multi-2MB test.
        {
            hipDeviceptr_t warm_va = 0;
            MemHandle warm_handle;
            const size_t warm_size = 2 * page_size;
            Status st = MemAddressReserve(warm_size, page_size, &warm_va);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemAddressReserve attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                return 1;
            }
            st = MemCreateWithPFN(warm_size, page_size, &warm_handle);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemCreateWithPFN attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                MemAddressFree(warm_va, warm_size);
                return 1;
            }

            MemMapOptions opts;
            opts.allow_overwrite = false;
            opts.do_tlb_flush = true;
            st = MemMapPtePop(warm_va, warm_size, warm_handle, 0, opts);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemMapPtePop attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                MemRelease(&warm_handle);
                MemAddressFree(warm_va, warm_size);
                return 1;
            }

            st = MemUnmap(warm_va, warm_size, true);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemUnmap attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                MemRelease(&warm_handle);
                MemAddressFree(warm_va, warm_size);
                return 1;
            }

            st = MemRelease(&warm_handle);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemRelease attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                MemAddressFree(warm_va, warm_size);
                return 1;
            }

            st = MemAddressFree(warm_va, warm_size);
            if (st != Status::kSuccess) {
                std::printf("FAIL: warm MemAddressFree attempt=%zu st=%d\n",
                            attempt, static_cast<int>(st));
                return 1;
            }
        }

        hipDeviceptr_t va = 0;
        MemHandle handle;

        Status st = MemAddressReserve(alloc_size, page_size, &va);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressReserve attempt=%zu st=%d\n",
                        attempt, static_cast<int>(st));
            return 1;
        }

        st = MemCreateWithPFN(alloc_size, page_size, &handle);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemCreateWithPFN attempt=%zu st=%d\n",
                        attempt, static_cast<int>(st));
            MemAddressFree(va, alloc_size);
            return 1;
        }

        hipDeviceptr_t gpgt_va = 0;
        size_t gpgt_map_size = 0;
        st = MemExportUserPageTable(va, alloc_size, handle, &gpgt_va, &gpgt_map_size);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemExportUserPageTable attempt=%zu st=%d\n",
                        attempt, static_cast<int>(st));
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        AmdBackendState* state = moonbright::pagemold::amd::hal::get_backend_state();
        if (state == nullptr || !state->gpgt.valid || !state->gpgt.is_flat) {
            std::printf("FAIL: missing flat gPGT state on attempt=%zu\n", attempt);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        std::printf("attempt=%zu va=0x%llx leaf_level=%u num_leaves=%u entries_per_leaf=%u leaf_cov=0x%llx gpgt_map_size=0x%zx\n",
                    attempt,
                    static_cast<unsigned long long>(reinterpret_cast<uint64_t>(va)),
                    state->gpgt.leaf_level,
                    state->gpgt.num_leaves,
                    state->gpgt.entries_per_leaf,
                    static_cast<unsigned long long>(state->gpgt.leaf_coverage),
                    gpgt_map_size);

        if (state->gpgt.leaf_level != 3) {
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            continue;
        }

        AmdUuid dummy_uuid = {};
        HalResult hr = moonbright::pagemold::amd::hal::map_handle_to_va(
            drm_fd, drm_fd, reinterpret_cast<uint64_t>(va), alloc_size,
            0, static_cast<uint32_t>(handle.backend_handle), dummy_uuid);
        if (hr != HalResult::SUCCESS) {
            std::printf("FAIL: canonical map_handle_to_va failed on attempt=%zu: %d\n",
                        attempt, static_cast<int>(hr));
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        std::vector<uint64_t> qwords;
        const size_t full_qword_count =
            static_cast<size_t>(state->gpgt.num_leaves) * state->gpgt.entries_per_leaf;
        if (!ReadShadowQwords(gpgt_va, 0, full_qword_count, &qwords)) {
            std::printf("FAIL: ReadShadowQwords failed on attempt=%zu\n", attempt);
            (void)moonbright::pagemold::amd::hal::unmap_va_range(
                drm_fd, reinterpret_cast<uint64_t>(va), alloc_size, dummy_uuid);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        std::printf("leaf_level=3 canonical layout captured on attempt=%zu\n", attempt);
        DumpNonzeroSummary(qwords, 64);
        DumpEntries(qwords, 0, 16, "front");
        if (qwords.size() > 512) {
            DumpEntries(qwords, 512, 16, "leaf1");
        }

        (void)moonbright::pagemold::amd::hal::unmap_va_range(
            drm_fd, reinterpret_cast<uint64_t>(va), alloc_size, dummy_uuid);
        st = MemRelease(&handle);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemRelease failed: %d\n", static_cast<int>(st));
            MemAddressFree(va, alloc_size);
            return 1;
        }
        st = MemAddressFree(va, alloc_size);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressFree failed: %d\n", static_cast<int>(st));
            return 1;
        }

        return 0;
    }

    std::printf("SKIP: did not observe leaf_level=3 after %zu attempts\n", max_attempts);
    return 77;
}
