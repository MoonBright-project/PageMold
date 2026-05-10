#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "transpose.cuh"
#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressReserveEx;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::Status;
using moonbright::pagemold::umd::GetLastError;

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
                        p,
                        static_cast<unsigned>(buf[head]),
                        static_cast<unsigned>(buf[tail]),
                        static_cast<unsigned>(expected));
            return false;
        }
    }
    return true;
}

__global__ void touch_page_kernel(unsigned char* base,
                                  size_t page_size,
                                  size_t page_idx,
                                  unsigned char head_value,
                                  unsigned char tail_value)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    unsigned char* page = base + page_idx * page_size;
    page[0] = head_value;
    page[page_size - 1] = tail_value;
}

__global__ void read_page_kernel(const unsigned char* base,
                                 size_t page_size,
                                 size_t page_idx,
                                 unsigned char* out)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const unsigned char* page = base + page_idx * page_size;
    out[0] = page[0];
    out[1] = page[page_size - 1];
}

static bool sparse_touch_pages(CUdeviceptr va, size_t page_size, size_t pages)
{
    unsigned char* d_probe = nullptr;
    cudaError_t cerr = cudaMalloc(&d_probe, 2);
    if (cerr != cudaSuccess) {
        std::printf("cudaMalloc probe failed err=%d (%s)\n",
                    static_cast<int>(cerr),
                    cudaGetErrorString(cerr));
        return false;
    }

    bool ok = true;
    for (size_t p = 0; p < pages; ++p) {
        const unsigned char head = static_cast<unsigned char>((0x30 + p) % 251);
        const unsigned char tail = static_cast<unsigned char>((0x90 + p) % 251);
        touch_page_kernel<<<1, 1>>>(
            reinterpret_cast<unsigned char*>(va), page_size, p, head, tail);
        cerr = cudaPeekAtLastError();
        if (cerr != cudaSuccess) {
            std::printf("touch_page launch failed page=%zu err=%d (%s)\n",
                        p,
                        static_cast<int>(cerr),
                        cudaGetErrorString(cerr));
            ok = false;
            break;
        }
        cerr = cudaDeviceSynchronize();
        if (cerr != cudaSuccess) {
            std::printf("touch_page sync failed page=%zu err=%d (%s)\n",
                        p,
                        static_cast<int>(cerr),
                        cudaGetErrorString(cerr));
            ok = false;
            break;
        }

        read_page_kernel<<<1, 1>>>(
            reinterpret_cast<const unsigned char*>(va), page_size, p, d_probe);
        cerr = cudaPeekAtLastError();
        if (cerr != cudaSuccess) {
            std::printf("read_page launch failed page=%zu err=%d (%s)\n",
                        p,
                        static_cast<int>(cerr),
                        cudaGetErrorString(cerr));
            ok = false;
            break;
        }
        cerr = cudaDeviceSynchronize();
        if (cerr != cudaSuccess) {
            std::printf("read_page sync failed page=%zu err=%d (%s)\n",
                        p,
                        static_cast<int>(cerr),
                        cudaGetErrorString(cerr));
            ok = false;
            break;
        }

        unsigned char host_probe[2] = {0, 0};
        cerr = cudaMemcpy(host_probe, d_probe, sizeof(host_probe),
                          cudaMemcpyDeviceToHost);
        if (cerr != cudaSuccess) {
            std::printf("probe memcpy failed page=%zu err=%d (%s)\n",
                        p,
                        static_cast<int>(cerr),
                        cudaGetErrorString(cerr));
            ok = false;
            break;
        }
        if (host_probe[0] != head || host_probe[1] != tail) {
            std::printf(
                "page %zu sparse probe mismatch: head=0x%x tail=0x%x expected_head=0x%x expected_tail=0x%x\n",
                p,
                static_cast<unsigned>(host_probe[0]),
                static_cast<unsigned>(host_probe[1]),
                static_cast<unsigned>(head),
                static_cast<unsigned>(tail));
            ok = false;
            break;
        }
    }

    cudaFree(d_probe);
    return ok;
}

static std::vector<size_t> get_page_counts()
{
    if (const char* env = std::getenv("PAGEMOLD_TEST_PAGE_COUNTS")) {
        std::vector<size_t> counts;
        std::string spec(env);
        size_t start = 0;
        while (start < spec.size()) {
            size_t end = spec.find(',', start);
            std::string token = spec.substr(start, end - start);
            if (!token.empty()) {
                char* parse_end = nullptr;
                unsigned long long parsed = std::strtoull(token.c_str(),
                                                          &parse_end,
                                                          10);
                if (parse_end != token.c_str() && parsed >= 1) {
                    counts.push_back(static_cast<size_t>(parsed));
                }
            }
            if (end == std::string::npos) {
                break;
            }
            start = end + 1;
        }
        if (!counts.empty()) {
            return counts;
        }
    }

    std::vector<size_t> counts = {2, 4, 8, 16, 32};
    size_t max_pages = 32;
    if (const char* env = std::getenv("PAGEMOLD_TEST_MAX_PAGES")) {
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env && parsed >= 2) {
            max_pages = static_cast<size_t>(parsed);
        }
    }

    std::vector<size_t> filtered;
    filtered.reserve(counts.size());
    for (size_t pages : counts) {
        if (pages <= max_pages) {
            filtered.push_back(pages);
        }
    }
    return filtered;
}

static bool split_last_page_enabled()
{
    const char* env = std::getenv("PAGEMOLD_TEST_SPLIT_LAST_PAGE");
    return env != nullptr && env[0] == '1';
}

static bool touch_after_first_split_enabled()
{
    const char* env = std::getenv("PAGEMOLD_TEST_TOUCH_AFTER_FIRST_SPLIT");
    return env != nullptr && env[0] == '1';
}

static bool dump_ptes_enabled()
{
    const char* env = std::getenv("PAGEMOLD_TEST_DUMP_PTES");
    return env != nullptr && env[0] == '1';
}

static void dump_handle_ptes(const MemHandle& handle, size_t pages)
{
    const size_t entry_qwords = handle.pte_size / sizeof(uint64_t);
    std::printf("dump_ptes: pages=%zu pte_size=%zu entry_qwords=%zu payload_qwords=%zu\n",
                pages,
                handle.pte_size,
                entry_qwords,
                handle.map_payload_qwords.size());
    if (entry_qwords == 0 || handle.map_payload_qwords.empty()) {
        return;
    }

    auto print_entry = [&](size_t page_idx, const char* tag) {
        if (page_idx >= pages) {
            return;
        }
        const size_t base = page_idx * entry_qwords;
        if (base + entry_qwords > handle.map_payload_qwords.size()) {
            std::printf("dump_ptes: %s page=%zu out-of-range base=%zu\n",
                        tag, page_idx, base);
            return;
        }
        const unsigned long long q0 =
            static_cast<unsigned long long>(handle.map_payload_qwords[base]);
        const unsigned long long q1 =
            (entry_qwords >= 2)
                ? static_cast<unsigned long long>(handle.map_payload_qwords[base + 1])
                : 0ULL;
        std::printf("dump_ptes: %s page=%zu q0=0x%llx q1=0x%llx\n",
                    tag, page_idx, q0, q1);
    };

    print_entry(0, "first");
    if (pages > 1) {
        print_entry(1, "second");
    }
    if (pages > 2) {
        print_entry(pages - 2, "penultimate");
    }
    if (pages > 1) {
        print_entry(pages - 1, "last");
    }
}

static size_t get_map_limit_pages(size_t total_pages)
{
    const char* env = std::getenv("PAGEMOLD_TEST_MAP_LIMIT_PAGES");
    if (env == nullptr || env[0] == '\0') {
        return total_pages;
    }
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || parsed == 0) {
        return total_pages;
    }
    size_t limit = static_cast<size_t>(parsed);
    return limit < total_pages ? limit : total_pages;
}

int main() {
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
            ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", static_cast<int>(res));
            return 77;
        }
        std::printf("cuInit failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUdevice dev = 0;
    res = cuDeviceGet(&dev, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUcontext ctx = nullptr;
    res = cuCtxCreate(&ctx, 0, dev);
    if (res != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed: %d\n", static_cast<int>(res));
        return 1;
    }

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const std::vector<size_t> page_counts = get_page_counts();
    const bool sparse_touch = []() {
        const char* env = std::getenv("PAGEMOLD_TEST_SPARSE_TOUCH");
        return env != nullptr && env[0] == '1';
    }();

    for (size_t pages : page_counts) {
        const size_t alloc_size = pages * page_size;
        const size_t map_pages_limit = get_map_limit_pages(pages);
        const size_t map_size = map_pages_limit * page_size;
        CUdeviceptr va = 0;
        MemHandle handle;

        Status st = MemAddressReserveEx(alloc_size, page_size, false, &va);
        if (st != Status::kSuccess) {
            std::printf("MemAddressReserve failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            return 1;
        }

        st = MemCreateWithPFN(alloc_size, page_size, &handle);
        if (st != Status::kSuccess) {
            const char* msg = GetLastError().message ? GetLastError().message : "";
            if (pages > 1 && std::strstr(msg, "make_pte_for_pa failed") != nullptr) {
                std::printf("SKIP: KMD multi-page PTE generation not supported yet (pages=%zu)\n",
                            pages);
                MemAddressFree(va, alloc_size);
                cuCtxDestroy(ctx);
                return 77;
            }
            std::printf("MemCreateWithPFN failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), msg);
            MemAddressFree(va, alloc_size);
            return 1;
        }
        if (dump_ptes_enabled()) {
            dump_handle_ptes(handle, pages);
        }

        MemMapOptions map_opts;
        map_opts.allow_overwrite = false;
        map_opts.do_tlb_flush = true;
        if (split_last_page_enabled() && map_pages_limit > 1) {
            const size_t first_pages = map_pages_limit - 1;
            const size_t first_size = first_pages * page_size;
            st = MemMapPtePop(va, first_size, handle, 0, map_opts);
            if (st != Status::kSuccess) {
                std::printf("MemMapPtePop(first) failed pages=%zu st=%d msg=%s\n",
                            pages, static_cast<int>(st), GetLastError().message);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }
            if (sparse_touch && touch_after_first_split_enabled()) {
                if (!sparse_touch_pages(va, page_size, first_pages)) {
                    std::printf("sparse touch after first split failed pages=%zu first_pages=%zu\n",
                                pages, first_pages);
                    MemUnmap(va, first_size, true);
                    MemRelease(&handle);
                    MemAddressFree(va, alloc_size);
                    return 1;
                }
            }
            st = MemMapPtePop(va + first_size, page_size, handle, first_pages, map_opts);
            if (st != Status::kSuccess) {
                std::printf("MemMapPtePop(last) failed pages=%zu st=%d msg=%s\n",
                            pages, static_cast<int>(st), GetLastError().message);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }
        } else {
            st = MemMapPtePop(va, map_size, handle, 0, map_opts);
            if (st != Status::kSuccess) {
                std::printf("MemMapPtePop failed pages=%zu st=%d msg=%s\n",
                            pages, static_cast<int>(st), GetLastError().message);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }
        }

        if (sparse_touch) {
            if (!sparse_touch_pages(va, page_size, map_pages_limit)) {
                std::printf("sparse touch failed pages=%zu map_pages=%zu\n",
                            pages, map_pages_limit);
                MemUnmap(va, map_size, true);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }
        } else {
            std::vector<unsigned char> host(map_size, 0);
            for (size_t p = 0; p < map_pages_limit; ++p) {
                unsigned char v = static_cast<unsigned char>(0x20 + p);
                std::fill(host.begin() + p * page_size,
                          host.begin() + (p + 1) * page_size, v);
            }

            cudaError_t terr = moonbright::pagemold::custom::invoke_trans_h2d(
                reinterpret_cast<char*>(va),
                reinterpret_cast<const char*>(host.data()), host.size(), 0);
            if (terr == cudaSuccess) {
                terr = cudaDeviceSynchronize();
            }
            if (terr != cudaSuccess) {
                std::printf("invoke_trans_h2d failed pages=%zu map_pages=%zu err=%d (%s)\n",
                            pages, map_pages_limit, static_cast<int>(terr),
                            cudaGetErrorString(terr));
                MemUnmap(va, map_size, true);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }

            std::vector<unsigned char> back(map_size, 0);
            terr = moonbright::pagemold::custom::invoke_trans_d2h(
                reinterpret_cast<char*>(back.data()),
                reinterpret_cast<const char*>(va), back.size(), 0);
            if (terr == cudaSuccess) {
                terr = cudaDeviceSynchronize();
            }
            if (terr != cudaSuccess) {
                std::printf("invoke_trans_d2h failed pages=%zu map_pages=%zu err=%d (%s)\n",
                            pages, map_pages_limit, static_cast<int>(terr),
                            cudaGetErrorString(terr));
                MemUnmap(va, map_size, true);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }

            if (!check_pages(back, page_size, map_pages_limit)) {
                std::printf("data verify failed pages=%zu map_pages=%zu\n",
                            pages, map_pages_limit);
                MemUnmap(va, map_size, true);
                MemRelease(&handle);
                MemAddressFree(va, alloc_size);
                return 1;
            }
        }

        st = MemUnmap(va, map_size, true);
        if (st != Status::kSuccess) {
            std::printf("MemUnmap failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        st = MemRelease(&handle);
        if (st != Status::kSuccess) {
            std::printf("MemRelease failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            MemAddressFree(va, alloc_size);
            return 1;
        }

        st = MemAddressFree(va, alloc_size);
        if (st != Status::kSuccess) {
            std::printf("MemAddressFree failed pages=%zu st=%d msg=%s\n",
                        pages, static_cast<int>(st), GetLastError().message);
            return 1;
        }
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
