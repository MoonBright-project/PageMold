#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "umd_api.h"

#define CUDA_DRV_CHECK(expr) do { CUresult _e = (expr); if (_e != CUDA_SUCCESS) { std::fprintf(stderr, "CUDA driver error: %d\n", (int)_e); return 1; } } while (0)

namespace {
using Clock = std::chrono::steady_clock;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserveEx;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::Status;

struct Config { int iters = 30; int warmup = 3; int max_chunks = 16; size_t page_size = 2ULL*1024ULL*1024ULL; bool runtime_compatible = false; };

bool ParseInt(const char* s, int* out){ char* e=nullptr; long v=strtol(s,&e,10); if(e==s||*e!='\0') return false; *out=(int)v; return true; }
bool ParseBool(const char* s, bool* out){ int v=0; if(!ParseInt(s,&v)) return false; *out = (v!=0); return true; }

bool ParseArgs(int argc, char** argv, Config* cfg){
  for(int i=1;i<argc;++i){ std::string a(argv[i]);
    auto next_int=[&](int* o){ if(i+1>=argc) return false; ++i; return ParseInt(argv[i],o); };
    auto next_bool=[&](bool* o){ if(i+1>=argc) return false; ++i; return ParseBool(argv[i],o); };
    if(a=="--iters"){ if(!next_int(&cfg->iters)) return false; }
    else if(a=="--warmup"){ if(!next_int(&cfg->warmup)) return false; }
    else if(a=="--max-chunks"){ if(!next_int(&cfg->max_chunks)) return false; }
    else if(a=="--runtime-compatible"){ if(!next_bool(&cfg->runtime_compatible)) return false; }
    else return false;
  }
  return cfg->iters>0 && cfg->warmup>=0 && cfg->max_chunks>0;
}

void PrintUsage(const char* prog){
  std::fprintf(stderr, "usage: %s [--iters N] [--warmup N] [--max-chunks N] [--runtime-compatible 0|1]\n", prog);
}

bool RunBatch(int chunks, bool flush_each, bool runtime_compatible, double* out_total_us, double* out_per_map_us){
  const size_t page = 2ULL*1024ULL*1024ULL; size_t total = (size_t)chunks*page; CUdeviceptr va=0; MemHandle handle;
  auto st = MemAddressReserveEx(total, page, runtime_compatible, &va); if(st!=Status::kSuccess){ std::fprintf(stderr, "reserve failed %d\n", (int)st); return false; }
  st = MemCreateWithPFN(total, page, &handle); if(st!=Status::kSuccess){ std::fprintf(stderr, "create failed %d\n", (int)st); MemAddressFree(va,total); return false; }
  MemMapOptions opts; opts.allow_overwrite=false;
  auto t0 = Clock::now();
  for(int i=0;i<chunks;++i){
    opts.allow_overwrite = (i > 0);
    opts.do_tlb_flush = flush_each || (i+1==chunks);
    st = MemMapPtePop(va + (CUdeviceptr)i*page, page, handle, (size_t)i, opts);
    if(st!=Status::kSuccess){ std::fprintf(stderr, "map failed chunk=%d st=%d\n", i, (int)st); MemRelease(&handle); MemAddressFree(va,total); return false; }
  }
  auto t1 = Clock::now();
  *out_total_us = std::chrono::duration<double,std::micro>(t1-t0).count();
  *out_per_map_us = *out_total_us / (double)chunks;
  (void)MemUnmap(va, total, true);
  (void)MemRelease(&handle);
  (void)MemAddressFree(va,total);
  return true;
}
}

int main(int argc, char** argv){
  Config cfg; if(!ParseArgs(argc,argv,&cfg)){ PrintUsage(argv[0]); return 2; }
  CUDA_DRV_CHECK(cuInit(0));
  std::puts("chunks,flush_each_total_us,flush_each_per_map_us,flush_last_total_us,flush_last_per_map_us,speedup_total,speedup_per_map");
  for(int chunks=1; chunks<=cfg.max_chunks; chunks*=2){
    for(int w=0; w<cfg.warmup; ++w){ double a,b; if(!RunBatch(chunks,true,cfg.runtime_compatible,&a,&b)) return 1; if(!RunBatch(chunks,false,cfg.runtime_compatible,&a,&b)) return 1; }
    double fe_total=0, fe_per=0, fl_total=0, fl_per=0;
    for(int i=0;i<cfg.iters;++i){ double a,b; if(!RunBatch(chunks,true,cfg.runtime_compatible,&a,&b)) return 1; fe_total+=a; fe_per+=b; if(!RunBatch(chunks,false,cfg.runtime_compatible,&a,&b)) return 1; fl_total+=a; fl_per+=b; }
    fe_total/=cfg.iters; fe_per/=cfg.iters; fl_total/=cfg.iters; fl_per/=cfg.iters;
    std::printf("%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", chunks, fe_total, fe_per, fl_total, fl_per, fe_total/fl_total, fe_per/fl_per);
  }
  return 0;
}
