/*
 * This file is intentionally kept as a compatibility placeholder.
 *
 * The old ICML draft kernel implementation has been moved to:
 *   MoonServe/drafts/pte_draft.cu
 *
 * Current MoonServe ICML path no longer depends on this file.
 */


/**********Used for Prefix caching*************** */

///////////////////////// /[0, 11, 3, 5]      [0, 7, 6, 8]
__global__ append_pte_copy(int seqIndexs[num], int usedPteBufIds[num],
                           int seq_lens[num], int tokens_per_page,
                           CUdeviceptr unused_pte_buf, CUdeviceptr usr_pgt) {
    constexpr pte_size = 16;
    unsigned int blkIdx = blockIdx.x;  // 代表一个 seq id
    unsigned int u_pgt_idx = (seqIndexs[blkIdx] * virt_buff_size_per_req +
                              seq_lens[i] * virt_buff_size_per_token) /
                             page_size;
    unsigned int unused_pte_buf_idx = usedPteBufIds[blkIdx];

    u8Bytes* u8CurDst = (u8Bytes*)(usr_pgt + u_pgt_idx * pte_size);
    u8Bytes* u8CurSrc =
        (u8Bytes*)(unused_pte_buf + unused_pte_buf_idx * pte_size);
    unsigned int pte_num =
        (lengths[blkIdx] + tokens_per_page - 1) / tokens_per_page;
    // 当前seq的需要拷贝的pte_num
    u8CurDst[0] = u8CurSrc[0];
    u8CurDst[1] = 0;
}
void pm_append(std::vector<int>& seq_id, std::vector<int>& unused_pte_buf,
               std::vector<int>& seq_lens, int num_seqs) {
    int threadsPerBlock = 128;  // This can be changed
    int blocksPerGrid = 256;    // This should be variable.
    append_pte_copy();
}

// 8  16  32 64 128 256 512
__global__ void seq_fork_pte_copy(int childSeqIndexs[N], int parentSeqIndexs[N],
                                  int lengths[N], int num,
                                  CUdeviceptr usr_pgt) {
    // prefix 语义和fork一模一样

    constexpr pte_size = 16;
    unsigned int blkIdx = blockIdx.x;  // 代表一个 seq id
    unsigned int u_pgt_idx_child =
        (childSeqIndexs[blkIdx] * virt_buff_size_per_req) / page_size;
    unsigned int u_pgt_idx_parent =
        (parentSeqIndexs[blkIdx] * virt_buff_size_per_req) / page_size;

    u8Bytes* u8CurDst = (u8Bytes*)(usr_pgt + u_pgt_idx_child * pte_size);
    u8Bytes* u8CurSrc = (u8Bytes*)(usr_pgt + u_pgt_idx_parent * pte_size);
    unsigned int pte_num =
        (lengths[blkIdx] + tokens_per_page - 1) / tokens_per_page;
    // 当前seq的需要拷贝的pte_num
    for (unsigned int i = threadIdx.x; i < pte_num; i += blockDim.x) {
        u8CurDst[2 * i] = u8CurSrc[2 * i];
        u8CurDst[2 * i + 1] = 0;
    }
}
void pm_seq_fork(std::vector<int>& dst_seq, std::vector<int>& src_seq,
                 std::vector<int>& src_seq_lens, int num_seqs) {
    int threadsPerBlock = 128;  // This can be changed
    int blocksPerGrid = 256;    // This should be variable.
    <<<>>>

        if (> 12) {
        std::cout << "[  error ]" << std::endl exit(-1);
    }
}
