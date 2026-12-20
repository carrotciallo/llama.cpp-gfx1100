#include "llama-kv-cache-kvmem.h"

#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

static std::atomic<int> g_kvmem_active_count{0};

static uint32_t env_u32(const char * name, uint32_t def_val) {
    const char * val = std::getenv(name);
    if (!val || !*val) {
        return def_val;
    }
    char * end = nullptr;
    unsigned long parsed = std::strtoul(val, &end, 10);
    if (end == val) {
        return def_val;
    }
    return (uint32_t) parsed;
}

const llama_kvmem_config & llama_kvmem_get_config() {
    static const llama_kvmem_config cfg = []() {
        llama_kvmem_config c;
        c.budget      = env_u32("LLAMA_KVMEM_BUDGET",      0);
        c.n_sink      = env_u32("LLAMA_KVMEM_SINK",        512);
        c.n_recent    = env_u32("LLAMA_KVMEM_RECENT",      8192);
        c.gen_reserve = env_u32("LLAMA_KVMEM_GEN_RESERVE", 4096);
        c.block_size  = env_u32("LLAMA_KVMEM_BLOCK_SIZE",  64);
        c.debug       = env_u32("LLAMA_KVMEM_DEBUG",       0) != 0;
        if (c.block_size < 16) {
            c.block_size = 16;
        }
        return c;
    }();
    return cfg;
}

bool llama_kvmem_is_enabled(const llama_cparams & cparams) {
    const auto & cfg = llama_kvmem_get_config();
    return cfg.budget > 0 &&
           cparams.flash_attn &&
           cparams.n_seq_max == 1 &&
           cparams.n_ctx_seq > cfg.budget;
}

bool llama_kvmem_active_in_process() {
    return g_kvmem_active_count.load(std::memory_order_relaxed) > 0;
}

static uint32_t kvmem_calc_gpu_size(
        const llama_model & model,
        uint32_t budget,
        uint32_t n_ubatch) {
    const uint32_t min_swa = GGML_PAD(model.hparams.n_swa + n_ubatch, 256);
    const uint32_t pool    = GGML_PAD(budget + n_ubatch, 256);
    return std::max(pool, min_swa);
}

static void dequant_row_to_f32(ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return;
    }
    if (type == GGML_TYPE_F16) {
        const ggml_fp16_t * p = (const ggml_fp16_t *) src;
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = ggml_fp16_to_fp32(p[i]);
        }
        return;
    }
    if (type == GGML_TYPE_BF16) {
        const ggml_bf16_t * p = (const ggml_bf16_t *) src;
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = ggml_bf16_to_fp32(p[i]);
        }
        return;
    }
    const auto * traits = ggml_get_type_traits(type);
    if (traits && traits->to_float) {
        traits->to_float(src, dst, n);
        return;
    }
    std::memset(dst, 0, (size_t) n * sizeof(float));
}

//
// llama_kv_cache_kvmem_iswa_context
//

class llama_kv_cache_kvmem_iswa_context : public llama_kv_cache_iswa_context {
public:
    llama_kv_cache_kvmem_iswa_context(
            llama_kv_cache_kvmem_iswa * kvmem,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_swa,
            std::vector<llama_ubatch> ubatches) :
        llama_kv_cache_iswa_context(kvmem, sinfos_base, std::move(sinfos_swa), std::move(ubatches)),
        kvmem(kvmem),
        sinfos_base_copy(std::move(sinfos_base)) {
    }

    bool next() override {
        ++cur_idx;
        return llama_kv_cache_iswa_context::next();
    }

    bool needs_post_compute() const override {
        return kvmem != nullptr;
    }

    void post_compute(const llm_graph_result * res) override {
        if (kvmem && cur_idx < sinfos_base_copy.size()) {
            kvmem->on_post_compute(get_ubatch(), sinfos_base_copy[cur_idx], res);
        }
    }

private:
    llama_kv_cache_kvmem_iswa * kvmem = nullptr;
    slot_info_vec_t sinfos_base_copy;
    size_t cur_idx = 0;
};

//
// llama_kv_cache_kvmem_iswa
//

llama_kv_cache_kvmem_iswa::llama_kv_cache_kvmem_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k_in,
                ggml_type   type_v_in,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   n_ctx_logical_in,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    llama_kv_cache_iswa(
            model, no_alloc, type_k_in, type_v_in, v_trans, offload,
            /* swa_full */ false, unified,
            kvmem_calc_gpu_size(model, llama_kvmem_get_config().budget, n_ubatch),
            n_seq_max, n_ubatch, mem_other, filter, reuse, share),
    hparams(model.hparams),
    cfg(llama_kvmem_get_config()),
    n_ctx_logical(n_ctx_logical_in),
    gpu_kv_size(get_base()->get_size()) {

    // scale sink/recent/reserve down proportionally if user set a small budget
    if (cfg.n_sink + cfg.n_recent + cfg.gen_reserve + cfg.block_size * 4 > cfg.budget) {
        cfg.n_sink      = std::min(cfg.n_sink,      cfg.budget / 16);
        cfg.gen_reserve = std::min(cfg.gen_reserve, cfg.budget / 8);
        cfg.n_recent    = std::min(cfg.n_recent,    cfg.budget / 4);
    }

    base_layers = get_base()->get_layer_ids();
    type_k      = base_layers.empty() ? type_k_in : get_base()->type_k();

    n_head      = hparams.n_head(base_layers.empty() ? 0 : base_layers[0]);
    n_head_kv   = hparams.n_head_kv(base_layers.empty() ? 0 : base_layers[0]);
    n_embd_head = hparams.n_embd_head_k();
    n_embd_k_gqa = n_head_kv * n_embd_head;

    k_tensors.resize(base_layers.size(), nullptr);
    v_tensors.resize(base_layers.size(), nullptr);
    for (size_t li = 0; li < base_layers.size(); ++li) {
        k_tensors[li] = get_base()->get_k_storage(base_layers[li]);
        v_tensors[li] = get_base()->get_v_storage(base_layers[li]);
    }
    if (!base_layers.empty() && k_tensors[0] && v_tensors[0]) {
        row_bytes_k = k_tensors[0]->nb[1];
        row_bytes_v = v_tensors[0]->nb[1];
    }

    last_q.resize(base_layers.size());
    dequant_buf.resize(n_embd_k_gqa);

    if (!no_alloc) {
        g_kvmem_active_count.fetch_add(1, std::memory_order_relaxed);
        owns_active_flag = true;
    }

    LLAMA_LOG_INFO(
            "%s: KVMem iSWA active: logical_ctx=%u, gpu_pool=%u (budget=%u, sink=%u, recent=%u, reserve=%u, block=%u), "
            "base_layers=%zu, row_k=%zu B, row_v=%zu B (%.1f KB/tok in RAM)\n",
            __func__, n_ctx_logical, gpu_kv_size, cfg.budget, cfg.n_sink, cfg.n_recent, cfg.gen_reserve, cfg.block_size,
            base_layers.size(), row_bytes_k, row_bytes_v,
            (double) base_layers.size() * (row_bytes_k + row_bytes_v) / 1024.0);
}

llama_kv_cache_kvmem_iswa::~llama_kv_cache_kvmem_iswa() {
    if (owns_active_flag) {
        g_kvmem_active_count.fetch_sub(1, std::memory_order_relaxed);
    }
}

uint32_t llama_kv_cache_kvmem_iswa::count_free_cells(llama_seq_id seq_id) const {
    const auto & cells = get_base()->get_cells(seq_id);
    const uint32_t used = cells.get_used();
    return used < gpu_kv_size ? (gpu_kv_size - used) : 0;
}

void llama_kv_cache_kvmem_iswa::evict_block_from_gpu(llama_seq_id seq_id, uint32_t block_id) {
    const llama_pos p0 = (llama_pos) (block_id * cfg.block_size);
    const llama_pos p1 = p0 + (llama_pos) cfg.block_size;
    get_base()->seq_rm(seq_id, p0, p1);
    resident_blocks.erase(block_id);
}

void llama_kv_cache_kvmem_iswa::evict_for_space(llama_seq_id seq_id, uint32_t needed_free) {
    uint32_t free_now = count_free_cells(seq_id);
    if (free_now >= needed_free) {
        return;
    }

    const uint32_t sink_end_blk = (cfg.n_sink + cfg.block_size - 1) / cfg.block_size;
    const llama_pos recent_start_pos = max_archived_pos > (llama_pos) cfg.n_recent
            ? (max_archived_pos - (llama_pos) cfg.n_recent)
            : 0;
    const uint32_t recent_start_blk = (uint32_t) (recent_start_pos / cfg.block_size);

    std::vector<uint32_t> candidates;
    candidates.reserve(resident_blocks.size());
    for (uint32_t bid : resident_blocks) {
        if (bid >= sink_end_blk && bid < recent_start_blk) {
            candidates.push_back(bid);
        }
    }
    // evict oldest middle blocks first
    std::sort(candidates.begin(), candidates.end());

    uint32_t evicted = 0;
    for (uint32_t bid : candidates) {
        evict_block_from_gpu(seq_id, bid);
        ++evicted;
        needs_recall = true;
        if (count_free_cells(seq_id) >= needed_free) {
            break;
        }
    }

    // if still tight (e.g. very small budget), evict oldest recent blocks too
    if (count_free_cells(seq_id) < needed_free) {
        std::vector<uint32_t> extra;
        for (uint32_t bid : resident_blocks) {
            if (bid >= sink_end_blk) {
                extra.push_back(bid);
            }
        }
        std::sort(extra.begin(), extra.end());
        for (uint32_t bid : extra) {
            evict_block_from_gpu(seq_id, bid);
            ++evicted;
            needs_recall = true;
            if (count_free_cells(seq_id) >= needed_free) {
                break;
            }
        }
    }

    if (cfg.debug && evicted > 0) {
        LLAMA_LOG_INFO("%s: evicted %u blocks from GPU, free_cells=%u\n",
                __func__, evicted, count_free_cells(seq_id));
    }
}

void llama_kv_cache_kvmem_iswa::update_block_index(kv_block & blk) {
    if (!blk.index_dirty || blk.n_valid == 0) {
        return;
    }
    const size_t n_layers = base_layers.size();
    const uint32_t sub_len = std::max<uint32_t>(1, cfg.block_size / SUB_BLOCKS);
    blk.sub_k.assign(n_layers * SUB_BLOCKS * n_embd_k_gqa, 0.0f);
    blk.sub_valid = 0;

    uint32_t sub_cnt[SUB_BLOCKS] = {};
    for (uint32_t j = 0; j < cfg.block_size; ++j) {
        if (blk.pos[j] >= 0) {
            const uint32_t sb = std::min<uint32_t>(SUB_BLOCKS - 1, j / sub_len);
            sub_cnt[sb]++;
            blk.sub_valid |= (uint8_t) (1u << sb);
        }
    }

    for (size_t li = 0; li < n_layers; ++li) {
        const uint8_t * layer_k = blk.k_data.data() + li * cfg.block_size * row_bytes_k;
        float * sub_base = blk.sub_k.data() + li * SUB_BLOCKS * n_embd_k_gqa;
        for (uint32_t j = 0; j < cfg.block_size; ++j) {
            if (blk.pos[j] < 0) {
                continue;
            }
            const uint32_t sb = std::min<uint32_t>(SUB_BLOCKS - 1, j / sub_len);
            float * dst = sub_base + sb * n_embd_k_gqa;
            dequant_row_to_f32(type_k, layer_k + j * row_bytes_k, dequant_buf.data(), n_embd_k_gqa);
            for (uint32_t d = 0; d < n_embd_k_gqa; ++d) {
                dst[d] += dequant_buf[d];
            }
        }
        for (uint32_t sb = 0; sb < SUB_BLOCKS; ++sb) {
            if (sub_cnt[sb] > 1) {
                const float inv = 1.0f / (float) sub_cnt[sb];
                float * dst = sub_base + sb * n_embd_k_gqa;
                for (uint32_t d = 0; d < n_embd_k_gqa; ++d) {
                    dst[d] *= inv;
                }
            }
        }
    }
    blk.index_dirty = false;
}

bool llama_kv_cache_kvmem_iswa::stage_in_block(llama_seq_id seq_id, const kv_block & blk) {
    std::vector<llama_pos> valid_pos;
    std::vector<uint32_t>  valid_idx;
    valid_pos.reserve(blk.n_valid);
    valid_idx.reserve(blk.n_valid);
    for (uint32_t j = 0; j < cfg.block_size; ++j) {
        if (blk.pos[j] >= 0) {
            valid_pos.push_back(blk.pos[j]);
            valid_idx.push_back(j);
        }
    }
    if (valid_pos.empty()) {
        return true;
    }

    const uint32_t n = (uint32_t) valid_pos.size();
    const uint32_t c0 = get_base()->kvmem_insert_cells(seq_id, valid_pos.data(), n);
    if (c0 == UINT32_MAX) {
        return false;
    }

    const bool is_dense = (n == cfg.block_size);
    const size_t n_layers = base_layers.size();

    if (is_dense) {
        for (size_t li = 0; li < n_layers; ++li) {
            const uint8_t * src_k = blk.k_data.data() + li * cfg.block_size * row_bytes_k;
            const uint8_t * src_v = blk.v_data.data() + li * cfg.block_size * row_bytes_v;
            ggml_backend_tensor_set(k_tensors[li], src_k, (size_t) c0 * row_bytes_k, (size_t) n * row_bytes_k);
            ggml_backend_tensor_set(v_tensors[li], src_v, (size_t) c0 * row_bytes_v, (size_t) n * row_bytes_v);
        }
    } else {
        dma_buf.resize(std::max(row_bytes_k, row_bytes_v) * n);
        for (size_t li = 0; li < n_layers; ++li) {
            const uint8_t * src_k = blk.k_data.data() + li * cfg.block_size * row_bytes_k;
            for (uint32_t k = 0; k < n; ++k) {
                std::memcpy(dma_buf.data() + k * row_bytes_k, src_k + valid_idx[k] * row_bytes_k, row_bytes_k);
            }
            ggml_backend_tensor_set(k_tensors[li], dma_buf.data(), (size_t) c0 * row_bytes_k, (size_t) n * row_bytes_k);

            const uint8_t * src_v = blk.v_data.data() + li * cfg.block_size * row_bytes_v;
            for (uint32_t k = 0; k < n; ++k) {
                std::memcpy(dma_buf.data() + k * row_bytes_v, src_v + valid_idx[k] * row_bytes_v, row_bytes_v);
            }
            ggml_backend_tensor_set(v_tensors[li], dma_buf.data(), (size_t) c0 * row_bytes_v, (size_t) n * row_bytes_v);
        }
    }

    resident_blocks.insert(blk.block_id);
    return true;
}

void llama_kv_cache_kvmem_iswa::recall_blocks(llama_seq_id seq_id) {
    if (!needs_recall || !has_last_q || archive.empty()) {
        needs_recall = false;
        return;
    }

    const int64_t t0 = ggml_time_us();

    const uint32_t sink_end_blk = (cfg.n_sink + cfg.block_size - 1) / cfg.block_size;
    const llama_pos recent_start_pos = max_archived_pos > (llama_pos) cfg.n_recent
            ? (max_archived_pos - (llama_pos) cfg.n_recent)
            : 0;
    const uint32_t recent_start_blk = (uint32_t) (recent_start_pos / cfg.block_size);

    // collect middle candidate blocks and ensure 8-token sub-block mean-K index is up to date
    std::vector<kv_block *> middle;
    middle.reserve(archive.size());
    for (auto & [bid, blk] : archive) {
        if (blk->n_valid == 0) {
            continue;
        }
        if (bid >= sink_end_blk && bid < recent_start_blk) {
            update_block_index(*blk);
            middle.push_back(blk.get());
        }
    }

    if (middle.empty()) {
        needs_recall = false;
        return;
    }

    const size_t n_layers = base_layers.size();
    const uint32_t gqa = n_head_kv > 0 ? (n_head / n_head_kv) : 1;
    const uint32_t n_q = std::max<uint32_t>(1, n_q_captured);
    const size_t q_tok_stride = (size_t) n_head * n_embd_head;

    // Pool tail query tokens into up to 4 query chunks (e.g. 32 tokens -> 4 chunks of 8 tokens)
    const uint32_t n_qchunks = std::min<uint32_t>(4, n_q);
    std::vector<std::vector<float>> q_pooled(n_layers);
    for (size_t li = 0; li < n_layers; ++li) {
        if (last_q[li].size() < n_q * q_tok_stride) {
            continue;
        }
        q_pooled[li].assign(n_qchunks * q_tok_stride, 0.0f);
        for (uint32_t qc = 0; qc < n_qchunks; ++qc) {
            const uint32_t t0 = (qc * n_q) / n_qchunks;
            const uint32_t t1 = ((qc + 1) * n_q) / n_qchunks;
            const float inv = 1.0f / (float) std::max<uint32_t>(1, t1 - t0);
            float * dst = q_pooled[li].data() + qc * q_tok_stride;
            for (uint32_t t = t0; t < t1; ++t) {
                const float * src = last_q[li].data() + t * q_tok_stride;
                for (size_t k = 0; k < q_tok_stride; ++k) {
                    dst[k] += src[k] * inv;
                }
            }
        }
    }

    // Score each middle block by max over 8-token sub-blocks and query chunks
    std::vector<std::pair<float, uint32_t>> scored(middle.size());
    auto score_range = [&](size_t i0, size_t i1) {
        for (size_t idx = i0; idx < i1; ++idx) {
            const kv_block * blk = middle[idx];
            float total_score = 0.0f;

            for (size_t li = 0; li < n_layers; ++li) {
                if (q_pooled[li].empty()) {
                    continue;
                }
                const float * q_base = q_pooled[li].data();
                const float * sub_base = blk->sub_k.data() + li * SUB_BLOCKS * n_embd_k_gqa;

                for (uint32_t hkv = 0; hkv < n_head_kv; ++hkv) {
                    float best = -std::numeric_limits<float>::infinity();
                    for (uint32_t sb = 0; sb < SUB_BLOCKS; ++sb) {
                        if (!(blk->sub_valid & (1u << sb))) {
                            continue;
                        }
                        const float * k_vec = sub_base + sb * n_embd_k_gqa + hkv * n_embd_head;
                        for (uint32_t qc = 0; qc < n_qchunks; ++qc) {
                            const float * q_tok = q_base + qc * q_tok_stride;
                            for (uint32_t g = 0; g < gqa; ++g) {
                                const uint32_t hq = hkv * gqa + g;
                                const float * q_vec = q_tok + hq * n_embd_head;
                                float dot = 0.0f;
                                for (uint32_t d = 0; d < n_embd_head; ++d) {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                if (dot > best) {
                                    best = dot;
                                }
                            }
                        }
                    }
                    total_score += best;
                }
            }
            scored[idx] = {total_score, blk->block_id};
        }
    };

    const unsigned n_thr = std::min<unsigned>(16, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    if (middle.size() < 64 || n_thr <= 1) {
        score_range(0, middle.size());
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_thr);
        const size_t chunk = (middle.size() + n_thr - 1) / n_thr;
        for (unsigned t = 0; t < n_thr; ++t) {
            const size_t i0 = t * chunk;
            const size_t i1 = std::min(middle.size(), i0 + chunk);
            if (i0 < i1) {
                workers.emplace_back(score_range, i0, i1);
            }
        }
        for (auto & w : workers) {
            w.join();
        }
    }

    const uint32_t target_tokens = cfg.budget > cfg.gen_reserve ? (cfg.budget - cfg.gen_reserve) : (cfg.budget / 2);
    const uint32_t protected_tokens = cfg.n_sink + cfg.n_recent;
    const uint32_t recall_tokens = target_tokens > protected_tokens ? (target_tokens - protected_tokens) : 0;
    const uint32_t max_recall_blks = recall_tokens / cfg.block_size;

    const size_t k_keep = std::min((size_t) max_recall_blks, scored.size());
    if (k_keep < scored.size()) {
        std::nth_element(scored.begin(), scored.begin() + k_keep, scored.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });
        scored.resize(k_keep);
    }

    std::unordered_set<uint32_t> desired;
    desired.reserve(k_keep);
    for (const auto & [sc, bid] : scored) {
        desired.insert(bid);
    }

    // evict resident middle blocks not in desired set
    std::vector<uint32_t> to_evict;
    for (uint32_t bid : resident_blocks) {
        if (bid >= sink_end_blk && bid < recent_start_blk && desired.find(bid) == desired.end()) {
            to_evict.push_back(bid);
        }
    }
    for (uint32_t bid : to_evict) {
        evict_block_from_gpu(seq_id, bid);
    }

    // stage in desired blocks not currently resident, in chronological order
    std::vector<uint32_t> to_stage;
    for (uint32_t bid : desired) {
        if (resident_blocks.find(bid) == resident_blocks.end()) {
            to_stage.push_back(bid);
        }
    }
    std::sort(to_stage.begin(), to_stage.end());

    uint32_t staged = 0;
    for (uint32_t bid : to_stage) {
        auto it = archive.find(bid);
        if (it == archive.end()) {
            continue;
        }
        if (!stage_in_block(seq_id, *it->second)) {
            break;
        }
        ++staged;
    }

    needs_recall = false;

    const double elapsed_ms = (ggml_time_us() - t0) / 1000.0;
    if (cfg.debug) {
        LLAMA_LOG_WARN(
                "%s: KVMem recall: archived_blks=%zu, scored=%zu (n_q=%u), evicted=%zu, staged=%u, resident=%zu (%.2f ms)\n",
                __func__, archive.size(), middle.size(), n_q, to_evict.size(), staged, resident_blocks.size(), elapsed_ms);
    }
}

llama_memory_context_ptr llama_kv_cache_kvmem_iswa::init_batch(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        bool embd_all) {
    const uint32_t n_tokens_in = balloc.get_n_tokens();

    // trigger recall when transitioning from long prefill to decode (n=1 or DFlash verify n<=16)
    if (needs_recall && n_tokens_in <= 16) {
        recall_blocks(0);
    }

    // ensure GPU kv_base has enough free cells for incoming batch
    const uint32_t needed_free = n_tokens_in + 256;
    if (count_free_cells(0) < needed_free) {
        evict_for_space(0, needed_free);
    }

    balloc.split_reset();
    std::vector<llama_ubatch> ubatches;
    while (true) {
        auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_simple(n_ubatch);
        if (ubatch.n_tokens == 0) {
            break;
        }
        ubatches.push_back(std::move(ubatch));
    }

    if (balloc.get_n_used() < balloc.get_n_tokens()) {
        return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto sinfos_base = get_base()->prepare(ubatches);
    if (sinfos_base.empty()) {
        // retry once after more aggressive eviction
        evict_for_space(0, n_tokens_in + cfg.block_size * 4);
        sinfos_base = get_base()->prepare(ubatches);
        if (sinfos_base.empty()) {
            return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
    }

    auto sinfos_swa = get_swa()->prepare(ubatches);
    if (sinfos_swa.empty()) {
        return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    return std::make_unique<llama_kv_cache_kvmem_iswa_context>(
            this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
}

void llama_kv_cache_kvmem_iswa::on_post_compute(
        const llama_ubatch & ubatch,
        const llama_kv_cache::slot_info & sinfo_base,
        const llm_graph_result * res) {
    if (sinfo_base.empty() || sinfo_base.idxs[0].empty() || base_layers.empty()) {
        return;
    }

    const auto & idxs = sinfo_base.idxs[0];
    const uint32_t n = std::min((uint32_t) idxs.size(), ubatch.n_tokens);
    const size_t n_layers = base_layers.size();

    // group contiguous cell runs to minimize GPU->CPU DMA calls
    uint32_t i = 0;
    while (i < n) {
        uint32_t run = 1;
        while (i + run < n && idxs[i + run] == idxs[i] + run) {
            ++run;
        }
        const uint32_t c0 = idxs[i];

        const size_t max_row = std::max(row_bytes_k, row_bytes_v);
        dma_buf.resize(max_row * run);

        // ensure destination blocks exist
        for (uint32_t r = 0; r < run; ++r) {
            const llama_pos p = ubatch.pos[i + r];
            if (p < 0) {
                continue;
            }
            const uint32_t bid = (uint32_t) (p / cfg.block_size);
            const uint32_t off = (uint32_t) (p % cfg.block_size);
            auto & blk_ptr = archive[bid];
            if (!blk_ptr) {
                blk_ptr = std::make_unique<kv_block>();
                blk_ptr->block_id = bid;
                blk_ptr->pos.assign(cfg.block_size, -1);
                blk_ptr->k_data.resize(n_layers * cfg.block_size * row_bytes_k);
                blk_ptr->v_data.resize(n_layers * cfg.block_size * row_bytes_v);
            }
            if (blk_ptr->pos[off] < 0) {
                blk_ptr->n_valid++;
            }
            blk_ptr->pos[off] = p;
            blk_ptr->index_dirty = true;
            resident_blocks.insert(bid);
            if (p > max_archived_pos) {
                max_archived_pos = p;
            }
        }

        // read K and V for each global layer
        for (size_t li = 0; li < n_layers; ++li) {
            ggml_backend_tensor_get(k_tensors[li], dma_buf.data(), (size_t) c0 * row_bytes_k, (size_t) run * row_bytes_k);
            for (uint32_t r = 0; r < run; ++r) {
                const llama_pos p = ubatch.pos[i + r];
                if (p < 0) {
                    continue;
                }
                const uint32_t bid = (uint32_t) (p / cfg.block_size);
                const uint32_t off = (uint32_t) (p % cfg.block_size);
                kv_block * blk = archive[bid].get();
                std::memcpy(
                        blk->k_data.data() + (li * cfg.block_size + off) * row_bytes_k,
                        dma_buf.data() + r * row_bytes_k,
                        row_bytes_k);
            }

            ggml_backend_tensor_get(v_tensors[li], dma_buf.data(), (size_t) c0 * row_bytes_v, (size_t) run * row_bytes_v);
            for (uint32_t r = 0; r < run; ++r) {
                const llama_pos p = ubatch.pos[i + r];
                if (p < 0) {
                    continue;
                }
                const uint32_t bid = (uint32_t) (p / cfg.block_size);
                const uint32_t off = (uint32_t) (p % cfg.block_size);
                kv_block * blk = archive[bid].get();
                std::memcpy(
                        blk->v_data.data() + (li * cfg.block_size + off) * row_bytes_v,
                        dma_buf.data() + r * row_bytes_v,
                        row_bytes_v);
            }
        }

        i += run;
    }

    // capture tail Q vectors for attention-guided block recall (only during prefill, not DFlash verify)
    if (res && ubatch.n_tokens > 16) {
        bool captured_any = false;
        uint32_t n_q_now = 0;
        for (size_t li = 0; li < n_layers; ++li) {
            ggml_tensor * tq = res->get_q_kvmem((int) base_layers[li]);
            if (!tq) {
                last_q[li].clear();
                continue;
            }
            const size_t n_floats = (size_t) ggml_nelements(tq);
            last_q[li].resize(n_floats);
            ggml_backend_tensor_get(tq, last_q[li].data(), 0, n_floats * sizeof(float));
            bool ok = true;
            for (float v : last_q[li]) {
                if (!std::isfinite(v) || std::fabs(v) > 1e4f) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                last_q[li].clear();
                continue;
            }
            n_q_now = (uint32_t) tq->ne[2];
            captured_any = true;
        }
        if (captured_any) {
            n_q_captured = n_q_now;
            has_last_q = true;
            if (archive.size() > resident_blocks.size()) {
                needs_recall = true;
            }
        }
    }
}

void llama_kv_cache_kvmem_iswa::clear(bool data) {
    archive.clear();
    resident_blocks.clear();
    max_archived_pos = -1;
    has_last_q = false;
    needs_recall = false;
    llama_kv_cache_iswa::clear(data);
}

bool llama_kv_cache_kvmem_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id <= 0) {
        const llama_pos rm_p0 = p0 < 0 ? 0 : p0;
        const llama_pos rm_p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;

        if (rm_p0 == 0 && rm_p1 == std::numeric_limits<llama_pos>::max()) {
            archive.clear();
            resident_blocks.clear();
            max_archived_pos = -1;
            has_last_q = false;
            needs_recall = false;
        } else {
            std::vector<uint32_t> empty_blks;
            for (auto & [bid, blk] : archive) {
                const llama_pos bp0 = (llama_pos) (bid * cfg.block_size);
                const llama_pos bp1 = bp0 + (llama_pos) cfg.block_size;
                if (bp1 <= rm_p0 || bp0 >= rm_p1) {
                    continue;
                }
                for (uint32_t j = 0; j < cfg.block_size; ++j) {
                    if (blk->pos[j] >= rm_p0 && blk->pos[j] < rm_p1) {
                        blk->pos[j] = -1;
                        if (blk->n_valid > 0) {
                            blk->n_valid--;
                        }
                        blk->index_dirty = true;
                    }
                }
                if (blk->n_valid == 0) {
                    empty_blks.push_back(bid);
                }
            }
            for (uint32_t bid : empty_blks) {
                archive.erase(bid);
                resident_blocks.erase(bid);
            }
            max_archived_pos = -1;
            for (const auto & [bid, blk] : archive) {
                for (uint32_t j = 0; j < cfg.block_size; ++j) {
                    if (blk->pos[j] > max_archived_pos) {
                        max_archived_pos = blk->pos[j];
                    }
                }
            }
        }
    }

    return llama_kv_cache_iswa::seq_rm(seq_id, p0, p1);
}

llama_pos llama_kv_cache_kvmem_iswa::seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id == 0 && !archive.empty()) {
        return 0;
    }
    return llama_kv_cache_iswa::seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_kvmem_iswa::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id == 0 && max_archived_pos >= 0) {
        return max_archived_pos;
    }
    return llama_kv_cache_iswa::seq_pos_max(seq_id);
}
