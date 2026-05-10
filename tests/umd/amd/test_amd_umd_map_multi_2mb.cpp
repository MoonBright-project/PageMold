#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"
#include "raw_access_kernels.hip.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::Status;
using moonbright::pagemold::umd::GetLastError;

static void free_staging(unsigned char* ptr) {
    if (ptr != nullptr) {
        (void)hipFree(ptr);
    }
}

static bool check_pages(const std::vector<unsigned char>& buf, size_t page_size, size_t pages) {
    if (buf.size() != page_size * pages) {
        return false;
    }
    for (size_t p = 0; p < pages; ++p) {
        unsigned char expected = static_cast<unsigned char>(0x20 + p);
        size_t head = p * page_size;
        size_t tail = head + page_size - 1;
        if (buf[head] != expected || buf[tail] != expected) {
            std::printf("page %zu mismatch: head=0x%x tail=0x%x expected=0x%x\n",
                        p, static_cast<unsigned>(buf[head]),
                        static_cast<unsigned>(buf[tail]),
                        static_cast<unsigned>(expected));
            return false;
        }
    }
    return true;
}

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
    const size_t supported_page_counts[] = {2, 4};
    const size_t diagnostic_page_counts[] = {2, 4, 8};
    const bool probe_leaf_level3 =
        (std::getenv("PAGEMOLD_TEST_PROBE_LEAF_LEVEL3") != nullptr);
    const size_t* page_counts = probe_leaf_level3 ? diagnostic_page_counts
                                                  : supported_page_counts;
    const size_t page_count_len =
        probe_leaf_level3 ? (sizeof(diagnostic_page_counts) / sizeof(diagnostic_page_counts[0]))
                          : (sizeof(supported_page_counts) / sizeof(supported_page_counts[0]));
    size_t max_pages = probe_leaf_level3 ? 8 : 4;
    if (const char* env = std::getenv("PAGEMOLD_TEST_MAX_PAGES")) {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && parsed >= 2) {
            max_pages = static_cast<size_t>(parsed);
        }
    }

    /*
     * Current AMD raw path only supports ranges whose flat gPGT export stays
     * at leaf_level=2 with 2MB slot coverage. The validated default set covers
     * the supported 2-page/4MB and 4-page/8MB cases. Larger 2MB-aligned ranges
     * remain available behind PAGEMOLD_TEST_PROBE_LEAF_LEVEL3=1 for diagnosis,
     * because they may still export as leaf_level=3 / 4KB-slot on the current
     * KMD.
     */
    for (size_t i = 0; i < page_count_len; ++i) {
        const size_t pages = page_counts[i];
        if (pages > max_pages) {
            continue;
        }
        const size_t alloc_size = pages * page_size;
        hipDeviceptr_t va = 0;
        MemHandle handle;

        Status st = MemAddressReserve(alloc_size, page_size, &va);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressReserve failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            return 1;
        }

        st = MemCreateWithPFN(alloc_size, page_size, &handle);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemCreateWithPFN failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        MemMapOptions map_opts;
        map_opts.allow_overwrite = false;
        map_opts.do_tlb_flush = true;
        st = MemMapPtePop(va, alloc_size, handle, 0, map_opts);
        if (st == Status::kNotImplemented) {
            std::printf("SKIP: MemMapPtePop requires supported flat gPGT export (leaf_level=2 / 2MB-slot)\n");
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 77;
        }
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemMapPtePop failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        unsigned char* staging_dev = nullptr;
        herr = hipMalloc(&staging_dev, alloc_size);
        if (herr != hipSuccess) {
            std::printf("FAIL: hipMalloc staging failed pages=%zu err=%d\n",
                        pages, static_cast<int>(herr));
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        herr = LaunchFillPages(reinterpret_cast<unsigned char*>(va), alloc_size, page_size, 0x20);
        if (herr != hipSuccess) {
            std::printf("FAIL: raw fill kernel failed pages=%zu err=%d\n",
                        pages, static_cast<int>(herr));
            free_staging(staging_dev);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        herr = LaunchCopyBytes(staging_dev, reinterpret_cast<void*>(va), alloc_size);
        if (herr != hipSuccess) {
            std::printf("FAIL: raw copy-out kernel failed pages=%zu err=%d\n",
                        pages, static_cast<int>(herr));
            free_staging(staging_dev);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        herr = hipDeviceSynchronize();
        if (herr != hipSuccess) {
            std::printf("FAIL: hipDeviceSynchronize failed pages=%zu err=%d\n",
                        pages, static_cast<int>(herr));
            free_staging(staging_dev);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        std::vector<unsigned char> back(alloc_size, 0);
        herr = hipMemcpy(back.data(), staging_dev, back.size(), hipMemcpyDeviceToHost);
        if (herr != hipSuccess) {
            std::printf("FAIL: staging hipMemcpy D2H failed pages=%zu err=%d\n",
                        pages, static_cast<int>(herr));
            free_staging(staging_dev);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        if (!check_pages(back, page_size, pages)) {
            free_staging(staging_dev);
            std::printf("FAIL: data verify failed pages=%zu\n", pages);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        free_staging(staging_dev);

        st = MemUnmap(va, alloc_size, true);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemUnmap failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        st = MemRelease(&handle);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemRelease failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        st = MemAddressFree(va, alloc_size);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressFree failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            return 1;
        }

        std::printf("PASS: pages=%zu\n", pages);
    }

    std::printf("OK\n");
    return 0;
}
