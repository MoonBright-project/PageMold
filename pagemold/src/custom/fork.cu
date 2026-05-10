#include <iostream>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include "pagemold/diy/param_array.h"
template <typename T>
__global__ void seq_fork_pte_copy(T childSeqIndexs, T parentSeqIndexs,
                                  T lengths, int num, CUdeviceptr usr_pgt,
                                  int virt_buff_size_per_req,
                                  int tokens_per_page, int page_size) {
    // prefix 语义和fork一模一样
    constexpr int pte_size = 16;
    unsigned int blkIdx = blockIdx.x;  // 代表一个 seq id
    unsigned int u_pgt_idx_child =
        (childSeqIndexs.param[blkIdx] * virt_buff_size_per_req) / page_size;
    unsigned int u_pgt_idx_parent =
        (parentSeqIndexs.param[blkIdx] * virt_buff_size_per_req) / page_size;

    // 当前seq的需要拷贝的pte_num [不需要round up]
    unsigned int pte_num = lengths.param[blkIdx] / tokens_per_page;
    u8Bytes* u8CurDst = (u8Bytes*)(usr_pgt + u_pgt_idx_child * pte_size);
    u8Bytes* u8CurSrc = (u8Bytes*)(usr_pgt + u_pgt_idx_parent * pte_size);

#pragma unroll
    for (unsigned int i = threadIdx.x; i < pte_num; i += blockDim.x) {
        u8CurDst[2 * i] = u8CurSrc[2 * i];
        u8CurDst[2 * i + 1] = 0;
    }
}

template <typename T>
void invoke_pm_seq_fork_template(std::vector<int>& dst_seq,
                                 std::vector<int>& src_seq,
                                 std::vector<int>& src_seq_lens, int num_seqs,
                                 CUdeviceptr usr_pgt,
                                 int virt_buff_size_per_req,
                                 int tokens_per_page, int page_size) {
    T *dst_seqArray, *src_seqArray, *src_seq_lensArray;
    dst_seqArray = new T;
    src_seqArray = new T;
    src_seq_lensArray = new T;
    for (int i = 0; i < num_seqs; i++) {
        dst_seqArray->param[i] = dst_seq[i];
        src_seqArray->param[i] = src_seq[i];
        src_seq_lensArray->param[i] = src_seq_lens[i];
    }
    int threadsPerBlock = 256;  // This can be changed
    int blocksPerGrid = num_seqs;
    seq_fork_pte_copy<<<blocksPerGrid, threadsPerBlock>>>(
        *dst_seqArray, *src_seqArray, *src_seq_lensArray, num_seqs, usr_pgt,
        virt_buff_size_per_req, tokens_per_page, page_size);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Kernel launch seq_fork_pte_copy() failed: "
                  << cudaGetErrorString(err) << std::endl;
    }
    cudaDeviceSynchronize();
    delete dst_seqArray;
    delete src_seqArray;
    delete src_seq_lensArray;
}

void invoke_pm_seq_fork(std::vector<int>& dst_seq, std::vector<int>& src_seq,
                        std::vector<int>& src_seq_lens, int num_seqs,
                        CUdeviceptr usr_pgt, int virt_buff_size_per_req,
                        int tokens_per_page, int page_size) {
    if (num_seqs <= 0) {
        std::cout << "[error] The num_seqs <= 0!" << std::endl;
        exit(-1);
    } else if (num_seqs <= 8) {
        invoke_pm_seq_fork_template<param_array_8_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 8 && num_seqs <= 16) {
        invoke_pm_seq_fork_template<param_array_16_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 16 && num_seqs <= 32) {
        invoke_pm_seq_fork_template<param_array_32_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 32 && num_seqs <= 64) {
        invoke_pm_seq_fork_template<param_array_64_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 64 && num_seqs <= 128) {
        invoke_pm_seq_fork_template<param_array_128_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 128 && num_seqs <= 256) {
        invoke_pm_seq_fork_template<param_array_256_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 256 && num_seqs <= 512) {
        invoke_pm_seq_fork_template<param_array_512_t>(
            dst_seq, src_seq, src_seq_lens, num_seqs, usr_pgt,
            virt_buff_size_per_req, tokens_per_page, page_size);
    } else if (num_seqs > 512) {
        std::cout << "[error] The num_seqs > 512!" << std::endl;
        exit(-1);
    }
}


/**********Used for fork*************** */
__global__ void seq_fork_pte_copy(int childSeqIndexs[N], int
parentSeqIndexs[N], int lengths[N], int num,
                                  CUdeviceptr usr_pgt,
                                  int virt_buff_size_per_req,
                                  int tokens_per_page,
                                  int page_size)
{
// prefix 语义和fork一模一样
  constexpr pte_size = 16;
  unsigned int blkIdx = blockIdx.x;  // 代表一个 seq id
  unsigned int u_pgt_idx_child =  (childSeqIndexs[blkIdx] *
  virt_buff_size_per_req) / page_size; unsigned int u_pgt_idx_parent =
  (parentSeqIndexs[blkIdx] * virt_buff_size_per_req) / page_size;

  u8Bytes *u8CurDst = (u8Bytes*)(usr_pgt + u_pgt_idx_child * pte_size);
  u8Bytes *u8CurSrc = (u8Bytes*)(usr_pgt + u_pgt_idx_parent * pte_size);
  unsigned int pte_num = (lengths[blkIdx] + tokens_per_page -1) /
  tokens_per_page;
  // 当前seq的需要拷贝的pte_num
  for(unsigned int i = threadIdx.x; i < pte_num; i += blockDim.x) {
    u8CurDst[2*i] = u8CurSrc[2*i];
    u8CurDst[2*i+1] = 0;
  }
}

__global__ append_pte_copy(int seqIndexs[num], int usedPteBufIds[num], int
seq_lens[num], int tokens_per_page,
                           CUdeviceptr unused_pte_buf, CUdeviceptr usr_pgt)
{
  constexpr pte_size = 16;
  unsigned int blkIdx = blockIdx.x;  // 代表一个 seq id
  unsigned int u_pgt_idx = (seqIndexs[blkIdx] * virt_buff_size_per_req +
  seq_lens[i] * virt_buff_size_per_token )/page_size; unsigned int
  unused_pte_buf_idx = usedPteBufIds[blkIdx]; u8Bytes *u8CurDst =
  (u8Bytes*)(usr_pgt + u_pgt_idx * pte_size); u8Bytes *u8CurSrc =
  (u8Bytes*)(unused_pte_buf + unused_pte_buf_idx * pte_size); unsigned int
  pte_num = (lengths[blkIdx] + tokens_per_page -1) / tokens_per_page;
  // 当前seq的需要拷贝的pte_num
  u8CurDst[0] = u8CurSrc[0];
  u8CurDst[1] = 0;
}