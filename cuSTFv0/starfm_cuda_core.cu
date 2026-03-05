#include "starfm_cuda_core.h"
#include <iostream> // For debugging if needed
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <limits>
#include <cstring>
#include <chrono>
#include <map>
#include <string>
#include <algorithm> // For std::fill, std::max

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// --- Forward declaration of the CUDA kernel ---
__global__ void starfm_kernel(
    const T* __restrict__ matrix,
    const T* __restrict__ spat_dist,
    const T* __restrict__ sim_thresh,
    T* __restrict__ d_preds,
    int H, int W, int C,
    int H_pad, int W_pad,
    int window_size, int mid_idx,
    T spec_uncertainty, T temp_uncertainty,
    T im_nodata
);

// --- StarFMModel Implementation ---
StarFMModel::StarFMModel(int ws, T nodata, int num_class, T uncertainty_fine, T uncertainty_coarse,
                         const std::vector<int>& block_dims) : // <<< ADDED block_dims
    window_size(ws), im_nodata(nodata), number_class(num_class), cuda_block_dims_(block_dims) // <<< Store block_dims
{
    // --- Validation ---
    if (window_size <= 0 || window_size % 2 == 0) {
        throw std::invalid_argument("Window size must be a positive odd integer.");
    }
    // Validate block_dims
    if (cuda_block_dims_.size() != 3) {
        throw std::invalid_argument("block_dims must be a vector/list/tuple of size 3 (x, y, z).");
    }
    long long threads_per_block_product = 1;
    for (int dim : cuda_block_dims_) {
        if (dim <= 0) {
            throw std::invalid_argument("block_dims dimensions must be positive.");
        }
        // Check for potential overflow before multiplication
        if (threads_per_block_product > std::numeric_limits<long long>::max() / dim) {
             threads_per_block_product = std::numeric_limits<long long>::max(); // Avoid overflow, will fail next check
             break;
        }
        threads_per_block_product *= dim;
    }
    // Get device limit
    int max_threads_per_block = 1024; // Default fallback
    cudaDeviceProp prop;
    cudaError_t prop_err = cudaGetDeviceProperties(&prop, 0); // Assuming device 0
    if (prop_err == cudaSuccess) {
         max_threads_per_block = prop.maxThreadsPerBlock;
    } else {
         std::cerr << "Warning: Failed to get device properties to check maxThreadsPerBlock. Using default limit 1024. CUDA Error: " << cudaGetErrorString(prop_err) << std::endl;
    }

    if (threads_per_block_product > max_threads_per_block) {
         throw std::invalid_argument("Product of block_dims (total threads per block = "
              + std::to_string(threads_per_block_product) + ") exceeds device limit ("
              + std::to_string(max_threads_per_block) + ").");
    }
    // Specific dimension limits (less common to hit, but good practice)
    // if (prop_err == cudaSuccess) {
    //    if (cuda_block_dims_[0] > prop.maxThreadsDim[0] || cuda_block_dims_[1] > prop.maxThreadsDim[1] || cuda_block_dims_[2] > prop.maxThreadsDim[2]) {
    //       throw std::invalid_argument("One or more block_dims exceed device limits for individual dimensions.");
    //    }
    // }

    // --- Rest of Initialization ---
mid_idx = window_size / 2;
    spec_uncertainty = sqrtf(uncertainty_fine * uncertainty_fine + uncertainty_coarse * uncertainty_coarse);
    temp_uncertainty = sqrtf(2.0f * uncertainty_coarse * uncertainty_coarse);
    spat_dist_host = calculate_spatial_distance_cpu(window_size, mid_idx);
    size_t spat_dist_size_bytes = spat_dist_host.size() * sizeof(T);
    try {
        CHECK_CUDA(cudaMalloc(&d_spat_dist, spat_dist_size_bytes));
        CHECK_CUDA(cudaMemcpy(d_spat_dist, spat_dist_host.data(), spat_dist_size_bytes, cudaMemcpyHostToDevice));
    // <<< Silence warning C4101 by removing unused variable name 'e' >>>
    } catch (const std::runtime_error& /* e */) {
    // <<< ------------------------------------------------------ >>>
        // Cleanup if allocation succeeded but copy failed
        if (d_spat_dist) cudaFree(d_spat_dist);
        d_spat_dist = nullptr; // Mark as null
        throw; // Re-throw the exception
    }
}

StarFMModel::~StarFMModel() {
    if (d_spat_dist) {
        cudaFree(d_spat_dist);
        d_spat_dist = nullptr;
    }
}

std::vector<T> StarFMModel::calculate_spatial_distance_cpu(int ws, int mid) {
    std::vector<T> sd(ws * ws);
    T max_dist = static_cast<T>(mid);
    if (max_dist <= 0.0f) max_dist = 1.0f;
    for (int i = 0; i < ws; ++i) {
        for (int j = 0; j < ws; ++j) {
            T dx = static_cast<T>(i - mid);
            T dy = static_cast<T>(j - mid);
            T dist = std::sqrt(dx * dx + dy * dy);
            sd[i * ws + j] = dist / max_dist + T(1.0f);
        }
    }
    return sd;
}


// --- Helper: Calculate Similarity Threshold (CPU) ---
// <<< Signature changed: No mask parameter >>>
// <<< Logic changed: Only check against im_nodata >>>
std::vector<T> StarFMModel::calculate_similarity_threshold_cpu(
    const T* f0_ptr, int C, int H, int W)
{
    std::vector<T> thresholds(C);
    size_t elements_per_channel = (size_t)H * W;

    for (int c = 0; c < C; ++c) {
        double sum = 0.0;
        double sum_sq = 0.0;
        long long count = 0;
        const T* channel_data = f0_ptr + (size_t)c * elements_per_channel;

        for (size_t i = 0; i < elements_per_channel; ++i) {
            T val = channel_data[i];
            // Mimic np.nanstd: exclude only im_nodata values
            if (val != im_nodata) {
                sum += val;
                sum_sq += (double)val * val;
                count++;
            }
        }

        if (count > 1) {
            double mean = sum / count;
            double variance = std::max(0.0, (sum_sq / count) - (mean * mean));
            double std_dev = std::sqrt(variance);
            thresholds[c] = static_cast<T>(std_dev * 2.0 / number_class);
             if (thresholds[c] < 0) thresholds[c] = 0;
        } else {
            thresholds[c] = T(0.0f);
        }
    }
    return thresholds;
}


// --- Main Prediction Logic ---
// <<< Updated signature to accept single combined_mask_ptr >>>
std::pair<std::vector<T>, std::map<std::string, float>> StarFMModel::predict(
    const T* c0_ptr, const T* f0_ptr, const T* c1_ptr,
    const unsigned char* combined_mask_ptr, // <<< CHANGED
    int C, int H, int W)
{
    // <<< Update validation check >>>
    if (!c0_ptr || !f0_ptr || !c1_ptr || !combined_mask_ptr) {
        throw std::invalid_argument("Input data and combined mask pointers cannot be null.");
    }
     if (C <= 0 || H <= 0 || W <= 0) {
        throw std::invalid_argument("Input dimensions (C, H, W) must be positive.");
    }
     if (!d_spat_dist) {
        throw std::runtime_error("Spatial distance GPU memory not allocated.");
    }

    std::map<std::string, float> timings;
    CudaTimer overall_timer("CPU: Overall Predict", false);
    overall_timer.start();

    CudaTimer prep_timer("CPU: Data Preparation", false);
    prep_timer.start();

    size_t num_pixels = (size_t)H * W;

    // <<< Mask combining step removed - combined_mask_ptr is now input >>>

    // 2. Calculate Similarity Thresholds (using original f0, ignoring masks)
    std::vector<T> sim_threshold_vec = calculate_similarity_threshold_cpu(f0_ptr, C, H, W);

    // 3. Prepare Padded Input Data based on Combined Mask
    int H_pad = H + 2 * mid_idx;
    int W_pad = W + 2 * mid_idx;
    size_t padded_plane_size = (size_t)H_pad * W_pad;
    size_t original_plane_size = (size_t)H * W;

    std::vector<T> c0_pad_host(C * padded_plane_size, im_nodata);
    std::vector<T> f0_pad_host(C * padded_plane_size, im_nodata);
    std::vector<T> c1_pad_host(C * padded_plane_size, im_nodata);

    // Fill padded vectors based on combined_mask_ptr
    for (int c = 0; c < C; ++c) {
        const T* c0_src_channel = c0_ptr + c * original_plane_size;
        const T* f0_src_channel = f0_ptr + c * original_plane_size;
        const T* c1_src_channel = c1_ptr + c * original_plane_size;

        T* c0_dst_channel = c0_pad_host.data() + c * padded_plane_size;
        T* f0_dst_channel = f0_pad_host.data() + c * padded_plane_size;
        T* c1_dst_channel = c1_pad_host.data() + c * padded_plane_size;

        for (int r = 0; r < H; ++r) {
            for (int col = 0; col < W; ++col) {
                size_t flat_idx = (size_t)r * W + col;
                // <<< Use input combined_mask_ptr >>>
                if (combined_mask_ptr[flat_idx] == 1) {
                    size_t src_idx = flat_idx; // Index within channel
                    size_t dst_idx = (size_t)(r + mid_idx) * W_pad + (col + mid_idx);
                    c0_dst_channel[dst_idx] = c0_src_channel[src_idx];
                    f0_dst_channel[dst_idx] = f0_src_channel[src_idx];
                    c1_dst_channel[dst_idx] = c1_src_channel[src_idx];
                }
            }
        }
    }

    // 4. Calculate Distances and Assemble Final Matrix
    size_t matrix_total_elements = (size_t)C * 4 * padded_plane_size;
    std::vector<T> matrix_host_vec(matrix_total_elements);

    size_t layer_size = padded_plane_size;
    size_t channel_block_size = 4 * layer_size;

    for (int c = 0; c < C; ++c) {
        // ... (Loop to calculate distances and fill matrix_host_vec remains the same) ...
         T* matrix_channel_ptr = matrix_host_vec.data() + c * channel_block_size;
        T* f0_dst_ptr   = matrix_channel_ptr + 0 * layer_size;
        T* spec_dst_ptr = matrix_channel_ptr + 1 * layer_size;
        T* temp_dst_ptr = matrix_channel_ptr + 2 * layer_size;
        T* diff_dst_ptr = matrix_channel_ptr + 3 * layer_size;

        const T* c0_pad_channel = c0_pad_host.data() + c * padded_plane_size;
        const T* f0_pad_channel = f0_pad_host.data() + c * padded_plane_size;
        const T* c1_pad_channel = c1_pad_host.data() + c * padded_plane_size;

        for (size_t i = 0; i < padded_plane_size; ++i) {
            T f0_val = f0_pad_channel[i];
            T c0_val = c0_pad_channel[i];
            T c1_val = c1_pad_channel[i];

            f0_dst_ptr[i] = f0_val;
            T spec_dist = im_nodata;
            if (f0_val != im_nodata && c0_val != im_nodata) { /*...*/ spec_dist = fabsf(f0_val - c0_val) + 1.0f; }
            spec_dst_ptr[i] = spec_dist;
            T temp_diff = im_nodata; T temp_dist = im_nodata;
            if (c1_val != im_nodata && c0_val != im_nodata) { /*...*/ temp_diff = c1_val - c0_val; temp_dist = fabsf(temp_diff) + 1.0f; }
            diff_dst_ptr[i] = temp_diff; temp_dst_ptr[i] = temp_dist;
        }
    }

    timings["CPU: Data Preparation"] = prep_timer.stop();

    // 5. Perform GPU Prediction
    std::vector<T> preds_host;
    // <<< Call doesn't need block_dims, it's now a member >>>
    prepare_input_and_predict_gpu(
        matrix_host_vec.data(),
        sim_threshold_vec,
        preds_host,
        C, H, W, H_pad, W_pad,
        timings);

    timings["CPU: Overall Predict"] = overall_timer.stop();
    return {std::move(preds_host), timings};
}


// --- Helper: Manages GPU allocation, transfers, kernel launch, and timing ---
// <<< Removed block_dims from signature, uses member variable instead >>>
void StarFMModel::prepare_input_and_predict_gpu(
    const T* matrix_host_ptr,
    const std::vector<T>& sim_threshold_vec,
    std::vector<T>& preds_host,
    int C, int H, int W, int H_pad, int W_pad,
    std::map<std::string, float>& timings)
{
    CudaTimer gpu_timer("GPU: Full Prediction", true);
    gpu_timer.start();

    CudaTimer mem_timer("GPU: Alloc+H2D", true);
    mem_timer.start();

    T *d_matrix = nullptr, *d_sim_thresh = nullptr, *d_preds = nullptr;
    size_t matrix_size_bytes = (size_t)C * 4 * H_pad * W_pad * sizeof(T);
    size_t sim_thresh_size_bytes = sim_threshold_vec.size() * sizeof(T);
    size_t preds_size_bytes = (size_t)C * H * W * sizeof(T);

    try {
        CHECK_CUDA(cudaMalloc(&d_matrix, matrix_size_bytes));
        CHECK_CUDA(cudaMalloc(&d_sim_thresh, sim_thresh_size_bytes));
        CHECK_CUDA(cudaMalloc(&d_preds, preds_size_bytes));
        CHECK_CUDA(cudaMemcpy(d_matrix, matrix_host_ptr, matrix_size_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sim_thresh, sim_threshold_vec.data(), sim_thresh_size_bytes, cudaMemcpyHostToDevice));
    } catch (...) {
        if (d_matrix) cudaFree(d_matrix);
        if (d_sim_thresh) cudaFree(d_sim_thresh);
        if (d_preds) cudaFree(d_preds);
        throw;
    }
    timings["GPU: Alloc+H2D"] = mem_timer.stop();

    // --- Kernel Launch Configuration ---
    // <<< Use cuda_block_dims_ member variable >>>
    dim3 threadsPerBlock(cuda_block_dims_[0], cuda_block_dims_[1], cuda_block_dims_[2]);
    // <<< ----------------------------- >>>
    dim3 blocksPerGrid(
        (W + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (H + threadsPerBlock.y - 1) / threadsPerBlock.y,
        C
    );
    // Optional: Print chosen block/grid dimensions
    // std::cout << "\tLaunching Kernel - Grid: (" << blocksPerGrid.x << "," << blocksPerGrid.y << "," << blocksPerGrid.z
    //           << "), Block: (" << threadsPerBlock.x << "," << threadsPerBlock.y << "," << threadsPerBlock.z << ")" << std::endl;

    // --- Launch Kernel ---
    CudaTimer kernel_timer("GPU: Kernel Exec", true);
    kernel_timer.start();
    starfm_kernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_matrix, d_spat_dist, d_sim_thresh, d_preds,
        H, W, C, H_pad, W_pad,
        window_size, mid_idx,
        spec_uncertainty, temp_uncertainty,
        im_nodata
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    timings["GPU: Kernel Exec"] = kernel_timer.stop();

    CudaTimer d2h_timer("GPU: D2H Copy", true);
    d2h_timer.start();
    preds_host.resize((size_t)C * H * W);
    CHECK_CUDA(cudaMemcpy(preds_host.data(), d_preds, preds_size_bytes, cudaMemcpyDeviceToHost));
    timings["GPU: D2H Copy"] = d2h_timer.stop();

    CHECK_CUDA(cudaFree(d_matrix));
    CHECK_CUDA(cudaFree(d_sim_thresh));
    CHECK_CUDA(cudaFree(d_preds));

    timings["GPU: Full Prediction"] = gpu_timer.stop();
}


// --- STARFM CUDA Kernel ---
// (Identical to the kernel in the original .cu file, just added im_nodata parameter)
__global__ void starfm_kernel(
    const T* __restrict__ matrix,         // Input matrix (C, 4, H_pad, W_pad) flattened
    const T* __restrict__ spat_dist,      // Spatial distance (window_size, window_size) flattened
    const T* __restrict__ sim_thresh,     // Similarity threshold (C)
    T* __restrict__ d_preds,            // Output predictions (C, H, W) flattened
    int H, int W, int C,                 // Output dimensions
    int H_pad, int W_pad,                // Padded dimensions
    int window_size, int mid_idx,
    T spec_uncertainty, T temp_uncertainty, // Constants passed to kernel
    T im_nodata                          // Nodata value
    )
{
    // --- Thread Indexing (3D Grid: Col, Row, Channel) ---
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int c   = blockIdx.z; // One block depth per channel

    // --- Boundary Check ---
    if (row >= H || col >= W || c >= C) {
        return;
    }

    // --- Calculate Padded Indices & Sizes ---
    int center_row_padded = row + mid_idx;
    int center_col_padded = col + mid_idx;
    size_t padded_plane_size = (size_t)H_pad * W_pad;          // H_pad * W_pad
    size_t layer_size        = padded_plane_size;            // Size of one layer (H_pad * W_pad)
    size_t channel_block_size = 4 * layer_size;              // Size of C, 4, H_pad, W_pad block for one C
    size_t channel_base_offset = (size_t)c * channel_block_size; // Start of data for channel 'c'

    // --- Get Center Pixel Values for Channel 'c' ---
    size_t center_pixel_linear_idx_padded = (size_t)center_row_padded * W_pad + center_col_padded;
    const T* matrix_channel_base = matrix + channel_base_offset;

    T center_fine_t0   = matrix_channel_base[0 * layer_size + center_pixel_linear_idx_padded];
    // If center is nodata, output nodata (or 0? Let's use nodata for consistency)
    if (center_fine_t0 == im_nodata) {
        size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
        d_preds[out_idx] = im_nodata;
        return;
    }

    T center_spec_dist = matrix_channel_base[1 * layer_size + center_pixel_linear_idx_padded];
    T center_temp_dist = matrix_channel_base[2 * layer_size + center_pixel_linear_idx_padded];
    T center_temp_diff = matrix_channel_base[3 * layer_size + center_pixel_linear_idx_padded]; // Temp Diff (C1-C0)

    // Handle cases where distances couldn't be calculated due to nodata inputs
    if (center_spec_dist == im_nodata || center_temp_dist == im_nodata || center_temp_diff == im_nodata) {
         size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
         d_preds[out_idx] = im_nodata; // Cannot reliably predict
         return;
    }


    // Original Python condition check (spectral OR temporal difference is zero at center)
    // dist = abs(diff) + 1. So dist == 1.0 means diff == 0.0
    if (center_spec_dist == T(1.0f) || center_temp_dist == T(1.0f)) {
        T tmp = center_fine_t0 + center_temp_diff;
        size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
        // Clamp prediction (match original behavior, though >0 check might be better applied later)
        d_preds[out_idx] = fmaxf(T(0.0f), tmp);
        return;
    }

    // --- Main Window Processing ---
    T sim_c = sim_thresh[c]; // Similarity threshold for this channel
    T max_spec_dist_thresh = center_spec_dist + spec_uncertainty;
    T max_temp_dist_thresh = center_temp_dist + temp_uncertainty;

    T sum_inv_weights = T(0.0f);
    T weighted_pred_sum = T(0.0f);
    unsigned int similar_count = 0;

    // Iterate through the window in the *padded* space
    for (int i_w = 0; i_w < window_size; ++i_w) {
        int current_row_padded = row + i_w; // Top-left row of window + offset i_w
        for (int j_w = 0; j_w < window_size; ++j_w) {
            int current_col_padded = col + j_w; // Top-left col of window + offset j_w
            size_t neighbor_pixel_linear_idx_padded = (size_t)current_row_padded * W_pad + current_col_padded;

            // Get neighbor pixel values for channel 'c'
            T neighbor_fine_t0   = matrix_channel_base[0 * layer_size + neighbor_pixel_linear_idx_padded];

            // Skip if neighbor is nodata
            if (neighbor_fine_t0 == im_nodata) {
                continue;
            }

            T neighbor_spec_dist = matrix_channel_base[1 * layer_size + neighbor_pixel_linear_idx_padded];
            T neighbor_temp_dist = matrix_channel_base[2 * layer_size + neighbor_pixel_linear_idx_padded];
            T neighbor_temp_diff = matrix_channel_base[3 * layer_size + neighbor_pixel_linear_idx_padded];

             // Skip if neighbor distances/diffs are invalid
            if (neighbor_spec_dist == im_nodata || neighbor_temp_dist == im_nodata || neighbor_temp_diff == im_nodata) {
                continue;
            }


            // Check similarity conditions more carefully
            // 1. Spectral similarity between neighbor(t0) and center(t0)
            bool spectrally_similar = fabsf(neighbor_fine_t0 - center_fine_t0) <= sim_c;

            // 2. Temporal similarity (based on distance metrics)
            bool temporally_similar = (neighbor_spec_dist < max_spec_dist_thresh) &&
                                      (neighbor_temp_dist < max_temp_dist_thresh);

            // 3. Preliminary prediction for neighbor must be plausible (e.g. > 0)
            T neighbor_pred_t1 = neighbor_fine_t0 + neighbor_temp_diff;
            bool plausible_pred = neighbor_pred_t1 > 0.0f; // Match original tmp > 0 check

            if (spectrally_similar && temporally_similar && plausible_pred) {
                // Calculate weight
                size_t spat_dist_idx = (size_t)i_w * window_size + j_w; // Index into the spatial distance window
                T spatial_weight = spat_dist[spat_dist_idx];
                // Combine weights: Lower distance = higher influence -> invert dist for weight calculation?
                // Original code used W = Ds * Dt * Dgeo. We want Sum( (Pred_neighbor * Inv_W) ) / Sum( Inv_W )
                // Inv_W = 1.0 / (Ds * Dt * Dgeo)
                T combined_dist = neighbor_spec_dist * neighbor_temp_dist * spatial_weight;

                // Avoid division by zero or near-zero weight/distance
                if (combined_dist > 1e-9f) { // Use combined_dist directly
                    T inv_weight = T(1.0f) / combined_dist;
                    sum_inv_weights += inv_weight;
                    weighted_pred_sum += neighbor_pred_t1 * inv_weight;
                    similar_count++;
                }
            }
        } // End loop j_w (window columns)
    } // End loop i_w (window rows)

    // --- Final Prediction for Pixel (row, col, c) ---
    T final_pred;
    if (similar_count == 0 || sum_inv_weights == 0.0f) {
        // No similar pixels found, or weights summed to zero.
        // final_pred = im_nodata;
        final_pred = fmaxf(T(0.0f), center_fine_t0 + center_temp_diff);
    } else {
        final_pred = weighted_pred_sum / sum_inv_weights;
        // Clamp final prediction to >= 0
        final_pred = fmaxf(T(0.0f), final_pred);
    }

    // Write to output
    size_t out_idx = (size_t)c * H * W + (size_t)row * W + col;
    d_preds[out_idx] = final_pred;
}