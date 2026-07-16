#pragma once

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, cudaStream_t stream);

void ggml_cuda_launch_mm_ids_tile_bounds(
        const int32_t * expert_bounds, int32_t * expert_tile_bounds,
        int n_experts, int cols_per_tile, cudaStream_t stream);

void ggml_cuda_launch_mm_ids_inverse(
        const int32_t * ids_dst, int32_t * ids_dst_inverse, int64_t n_ids, cudaStream_t stream);
