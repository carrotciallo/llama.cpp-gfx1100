#pragma once

#include "llama-kv-cache-iswa.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_kvmem_config {
    uint32_t budget      = 0;    // GPU working-set cells for global layers (0 = disabled)
    uint32_t n_sink      = 512;  // protected prefix tokens
    uint32_t n_recent    = 8192; // protected recent tokens
    uint32_t gen_reserve = 4096; // free GPU headroom for decode + speculative verify
    uint32_t block_size  = 64;   // archive/recall granularity in tokens
    bool     debug       = false;
};

const llama_kvmem_config & llama_kvmem_get_config();
bool llama_kvmem_is_enabled(const llama_cparams & cparams);
bool llama_kvmem_active_in_process();

class llama_kv_cache_kvmem_iswa : public llama_kv_cache_iswa {
public:
    llama_kv_cache_kvmem_iswa(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   n_ctx_logical,
                     uint32_t   n_seq_max,
                     uint32_t   n_ubatch,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share);

    ~llama_kv_cache_kvmem_iswa() override;

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    void clear(bool data) override;
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    // called by context after each ubatch compute finishes
    void on_post_compute(
            const llama_ubatch & ubatch,
            const llama_kv_cache::slot_info & sinfo_base,
            const llm_graph_result * res);

private:
    static constexpr uint32_t SUB_BLOCKS = 8; // 8 sub-blocks per block (8 tokens each when block_size=64)

    struct kv_block {
        uint32_t block_id = 0;
        uint32_t n_valid  = 0;
        std::vector<llama_pos> pos;        // [block_size], -1 if empty
        std::vector<uint8_t>   k_data;     // [n_layers * block_size * row_bytes_k]
        std::vector<uint8_t>   v_data;     // [n_layers * block_size * row_bytes_v]
        std::vector<float>     sub_k;      // [n_layers * SUB_BLOCKS * n_embd_k_gqa]
        uint8_t                sub_valid = 0; // bitmask of non-empty sub-blocks
        bool                   index_dirty = true;
    };

    void evict_for_space(llama_seq_id seq_id, uint32_t needed_free);
    void recall_blocks(llama_seq_id seq_id);
    void update_block_index(kv_block & blk);
    bool stage_in_block(llama_seq_id seq_id, const kv_block & blk);
    void evict_block_from_gpu(llama_seq_id seq_id, uint32_t block_id);
    uint32_t count_free_cells(llama_seq_id seq_id) const;

    const llama_hparams & hparams;
    llama_kvmem_config cfg;
    uint32_t n_ctx_logical = 0;
    uint32_t gpu_kv_size   = 0;

    std::vector<uint32_t> base_layers;
    std::vector<ggml_tensor *> k_tensors;
    std::vector<ggml_tensor *> v_tensors;
    size_t row_bytes_k  = 0;
    size_t row_bytes_v  = 0;
    uint32_t n_embd_k_gqa = 0;
    uint32_t n_head       = 0;
    uint32_t n_head_kv    = 0;
    uint32_t n_embd_head  = 0;
    ggml_type type_k      = GGML_TYPE_F16;

    // host RAM archive keyed by block_id = pos / block_size (seq_id == 0)
    std::unordered_map<uint32_t, std::unique_ptr<kv_block>> archive;
    std::unordered_set<uint32_t> resident_blocks;
    llama_pos max_archived_pos = -1;

    // captured tail Q vectors [n_base_layers][n_q_captured * n_head * n_embd_head]
    std::vector<std::vector<float>> last_q;
    uint32_t n_q_captured = 0;
    bool has_last_q   = false;
    bool needs_recall = false;

    // scratch buffers for DMA and dequant
    std::vector<uint8_t> dma_buf;
    std::vector<float>   dequant_buf;
    bool owns_active_flag = false;
};
