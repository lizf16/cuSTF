// starfm_kernel.cu
#include <cuda_runtime.h>
#include <math.h> // For fabsf

// --- Compile-time Constants ---
// Must match the Python side's expectations for window/block size
// These determine shared memory allocation size.
#define WINDOW_SIZE 51
#define MID_IDX (WINDOW_SIZE / 2)
#define BLOCK_DIM_X 8 // Must match launcher configuration
#define BLOCK_DIM_Y 8 // Must match launcher configuration
#define COMPONENTS_IN_SHARED 3 // fine_t0, spec_dist, temp_dist

// Shared memory tile dimensions
#define SHMEM_TILE_W (BLOCK_DIM_X + WINDOW_SIZE - 1)
#define SHMEM_TILE_H (BLOCK_DIM_Y + WINDOW_SIZE - 1)

// Helper for flat indexing into Ma (C, 4, H_pad, W_pad)
// Stride calculation makes indexing clearer
__device__ inline size_t ma_idx(int c, int comp, int r, int c_idx, int C_total, int H_pad, int W_pad) {
    size_t comp_stride = (size_t)H_pad * W_pad;
    size_t channel_stride = (size_t)4 * comp_stride;
    return (size_t)c * channel_stride + (size_t)comp * comp_stride + (size_t)r * W_pad + c_idx;
}

// Helper for flat indexing into output preds (C, H, W)
__device__ inline size_t pred_idx(int c, int r, int c_idx, int C_total, int H, int W) {
    size_t row_stride = W;
    size_t channel_stride = (size_t)H * W;
    return (size_t)c * channel_stride + (size_t)r * row_stride + c_idx;
}


extern "C" __global__
void starfm_prediction_kernel(const float* __restrict__ Ma,         // Input: (C, 4, H_pad, W_pad)
                              const float* __restrict__ SpatDist,   // Input: (Win, Win)
                              float* __restrict__ d_preds,          // Output: (C, H, W)
                              const float* __restrict__ sim,        // Input: (C,) Similarity thresholds
                              const float nodata_val,              // Input: Scalar NoData value
                              const float spec_uncertainty,        // Input: Scalar uncertainty
                              const float temp_uncertainty,        // Input: Scalar uncertainty
                              const int C_total,                   // Input: Number of channels
                              const int H,                         // Input: Output image height
                              const int W,                         // Input: Output image width
                              const int H_pad,                     // Input: Padded Ma height
                              const int W_pad) {                   // Input: Padded Ma width

    // --- 1. Calculate Global Thread Indices (Output Pixel Coordinates) ---
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.z; // Channel index

    // --- 2. Boundary Check (Output Image) ---
    if (row >= H || col >= W || c >= C_total) {
        return;
    }

    // --- 3. Define Shared Memory ---
    // Holds 3 components [fine_t0, spec_d, temp_d] for the tile
    __shared__ float shared_Ma[COMPONENTS_IN_SHARED][SHMEM_TILE_H][SHMEM_TILE_W];

    // --- 4. Calculate Thread Position within Block ---
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Top-left corner of the block in the *padded input* space
    const int block_start_row_global = blockIdx.y * BLOCK_DIM_Y;
    const int block_start_col_global = blockIdx.x * BLOCK_DIM_X;

    // --- 5. Load Data from Global to Shared Memory (Cooperative Loading) ---
    const int load_threads_x = BLOCK_DIM_X;
    const int load_threads_y = BLOCK_DIM_Y;
    const int num_load_threads = load_threads_x * load_threads_y;
    const int thread_linear_idx = ty * load_threads_x + tx;

    // Iterate to fill the shared tile this thread is responsible for
    for (int i = thread_linear_idx; i < SHMEM_TILE_H * SHMEM_TILE_W; i += num_load_threads) {
         // Convert linear shared index `i` back to 2D shared coordinates (s_row, s_col)
         const int s_row = i / SHMEM_TILE_W;
         const int s_col = i % SHMEM_TILE_W;

         // Calculate corresponding global Ma indices (in padded space)
         const int g_row = block_start_row_global + s_row;
         const int g_col = block_start_col_global + s_col;

         // Boundary check for global memory access (padded area)
         if (g_row < H_pad && g_col < W_pad) {
             // Load the first 3 components for this position and channel c
             shared_Ma[0][s_row][s_col] = Ma[ma_idx(c, 0, g_row, g_col, C_total, H_pad, W_pad)]; // fine_t0_pad
             shared_Ma[1][s_row][s_col] = Ma[ma_idx(c, 1, g_row, g_col, C_total, H_pad, W_pad)]; // spec_dist
             shared_Ma[2][s_row][s_col] = Ma[ma_idx(c, 2, g_row, g_col, C_total, H_pad, W_pad)]; // temp_dist
         } else {
             // If loading from outside the padded global Ma, fill with appropriate defaults
             shared_Ma[0][s_row][s_col] = nodata_val; // Nodata for fine_t0
             shared_Ma[1][s_row][s_col] = 1.0f;       // Default distance
             shared_Ma[2][s_row][s_col] = 1.0f;       // Default distance
         }
    }

    // --- 6. Synchronize Block Threads ---
    __syncthreads();

    // --- 7. Core STARFM Computation ---
    // Get the similarity threshold for the current channel
    const float sim_c = sim[c];

    // Center pixel indices *within the shared memory tile* relative to thread (tx, ty)
    const int center_s_row = ty + MID_IDX;
    const int center_s_col = tx + MID_IDX;

    // Get center pixel values from shared memory
    const float center_fine_t0 = shared_Ma[0][center_s_row][center_s_col];

    // Check if center pixel is nodata
    if (center_fine_t0 == nodata_val) {
         d_preds[pred_idx(c, row, col, C_total, H, W)] = 0.0f; // Set output to 0 for nodata center
         return; // Exit thread for this pixel
    }

    // Center pixel is valid, proceed with calculation
    const float center_spec_dist = shared_Ma[1][center_s_row][center_s_col];
    const float center_temp_dist = shared_Ma[2][center_s_row][center_s_col];

    // Calculate max distance thresholds
    const float max_spec_dist = center_spec_dist + spec_uncertainty;
    const float max_temp_dist = center_temp_dist + temp_uncertainty;

    // Accumulators
    float sum_reverse_weights = 0.0f;
    float weighted_pred_sum = 0.0f;

    // Iterate through the WINDOW_SIZE x WINDOW_SIZE window using shared memory
    for (int i = 0; i < WINDOW_SIZE; ++i) { // Window row offset
        for (int j = 0; j < WINDOW_SIZE; ++j) { // Window col offset
            // Calculate neighbor's index in the shared memory tile
            const int s_row = ty + i;
            const int s_col = tx + j;

            // Get neighbor values (components 0, 1, 2) from shared memory
            const float neighbor_fine_t0 = shared_Ma[0][s_row][s_col];

            // Skip if neighbor is nodata
            if (neighbor_fine_t0 == nodata_val) {
                continue;
            }

            const float neighbor_spec_dist = shared_Ma[1][s_row][s_col];
            const float neighbor_temp_dist = shared_Ma[2][s_row][s_col];

            // Check similarity conditions
            bool is_similar_dist = (neighbor_spec_dist < max_spec_dist) && (neighbor_temp_dist < max_temp_dist);
            bool is_similar_spectral = (fabsf(neighbor_fine_t0 - center_fine_t0) <= sim_c);

            if (!(is_similar_dist && is_similar_spectral)) {
                continue;
            }

            // Read the 4th component (temp_diff) from GLOBAL memory for this valid neighbor
            // Calculate global padded coordinates for the neighbor
            const int g_row_neighbor_pad = block_start_row_global + s_row;
            const int g_col_neighbor_pad = block_start_col_global + s_col;
            // Assuming Ma is correctly padded, no extra bounds check needed here for the read itself
            const float neighbor_temp_diff = Ma[ma_idx(c, 3, g_row_neighbor_pad, g_col_neighbor_pad, C_total, H_pad, W_pad)];

            // Calculate the neighbor's potential prediction value
            const float neighbor_pred = neighbor_fine_t0 + neighbor_temp_diff;

            // Ensure only positive predictions contribute (as per original logic)
            if (neighbor_pred <= 0.0f) {
                continue;
            }

            // Calculate weight using shared distances and global SpatDist
            // SpatDist index is simply the window offset (i, j)
            const float spat_dist_weight = SpatDist[i * WINDOW_SIZE + j];

            // Combined denominator for weight calculation (distances already > 0 due to +1 offset in preprocessing)
            float denom = neighbor_spec_dist * neighbor_temp_dist * spat_dist_weight;

            // Add check for safety, though theoretically denom should be > 0
            if (denom <= 1e-9f) { // Use small epsilon instead of strict zero check
                 continue;
            }

            // Final weight is reciprocal
            float reverse_weight = 1.0f / denom;

            // Accumulate
            sum_reverse_weights += reverse_weight;
            weighted_pred_sum += neighbor_pred * reverse_weight;
        } // End window col loop (j)
    } // End window row loop (i)

    // --- 8. Final Prediction Calculation & Output ---
    float final_pred = 0.0f;
    if (sum_reverse_weights > 1e-9f) { // Avoid division by zero / near-zero
        final_pred = weighted_pred_sum / sum_reverse_weights;
        // Optional: Clamp prediction to be non-negative if needed, though neighbor_pred check helps
        // final_pred = fmaxf(0.0f, final_pred);
    }
    // else: final_pred remains 0.0f (default) if no valid neighbors found

    // Write result to global output array
    d_preds[pred_idx(c, row, col, C_total, H, W)] = final_pred;
}