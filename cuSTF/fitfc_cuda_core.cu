#include "fitfc_cuda_core.h"
#include "cuda_utils.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <limits>
#include <map>
#include <string>
#include <algorithm>

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// ================================================================
// === DEVICE FUNCTIONS ===========================================
// ================================================================

// --- Bilinear Interpolation Helper ---
// Reads from a coarse HWC array using fine coordinates
__device__ inline T bilinear_interp_hwc(
    const T* __restrict__ coarse_img_hwc, // Coarse HWC data
    float r_fine, float c_fine,           // Fine resolution coordinates
    int Hc, int Wc, int C, int chan)      // Coarse dimensions & target channel
{
    // Calculate corresponding coarse float coordinates
    // Adjust by -0.5 for center alignment during interpolation? Test this.
    float r_coarse_f = r_fine / static_cast<float>(Hc) * Hc - 0.5f;
    float c_coarse_f = c_fine / static_cast<float>(Wc) * Wc - 0.5f;
    // float r_coarse_f = r_fine / scale_factor - 0.5f; // Alternative if scale factor is uniform
    // float c_coarse_f = c_fine / scale_factor - 0.5f;

    // Get integer coordinates and interpolation weights
    int r0 = static_cast<int>(floorf(r_coarse_f));
    int c0 = static_cast<int>(floorf(c_coarse_f));
    T dr = r_coarse_f - r0;
    T dc = c_coarse_f - c0;

    // Clamp coordinates to valid range [0, Hc-1] and [0, Wc-1]
    r0 = max(0, min(Hc - 1, r0));
    c0 = max(0, min(Wc - 1, c0));
    int r1 = min(Hc - 1, r0 + 1);
    int c1 = min(Wc - 1, c0 + 1);

    // Calculate flat indices for the 4 neighbors in HWC format
    size_t idx00 = ((size_t)r0 * Wc + c0) * C + chan;
    size_t idx10 = ((size_t)r1 * Wc + c0) * C + chan;
    size_t idx01 = ((size_t)r0 * Wc + c1) * C + chan;
    size_t idx11 = ((size_t)r1 * Wc + c1) * C + chan;

    // Get neighbor values
    T v00 = coarse_img_hwc[idx00];
    T v10 = coarse_img_hwc[idx10];
    T v01 = coarse_img_hwc[idx01];
    T v11 = coarse_img_hwc[idx11];

    // Perform bilinear interpolation
    T val = v00 * (1.0f - dr) * (1.0f - dc) +
            v10 * dr * (1.0f - dc) +
            v01 * (1.0f - dr) * dc +
            v11 * dr * dc;
    return val;
}


// --- 3x3 Linear Regression (Device Function) ---
// Calculates slope(a), intercept(b), and residual(r) for the center pixel
// Operates on HWC coarse padded data
__device__ inline void linear_regression_3x3_device(
    const T* __restrict__ X_pad_hwc, // Padded Coarse HWC (e.g., C_tb_coarse_pad)
    const T* __restrict__ Y_pad_hwc, // Padded Coarse HWC (e.g., C_tp_coarse_pad)
    int r_pad, int c_pad,         // Center indices in PADDED space
    int Hc_pad, int Wc_pad, int C, int chan, // Padded dims, target channel
    T& a, T& b, T& r)             // Output: slope, intercept, residual
{
    const int N = 9; // 3x3 window
    T sum_x = 0.0f, sum_y = 0.0f, sum_xy = 0.0f, sum_xx = 0.0f;

    // Loop over 3x3 window centered at (r_pad, c_pad)
    // Top-left corner of the window is (r_pad - 1, c_pad - 1)
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            size_t idx = ((size_t)(r_pad + i) * Wc_pad + (c_pad + j)) * C + chan;
            T x_val = X_pad_hwc[idx];
            T y_val = Y_pad_hwc[idx];
            // Simple check: Skip calculation if any neighbor is nodata?
            // Or assume padding handled nodata correctly. Let's assume valid for now.
            sum_x += x_val; sum_y += y_val;
            sum_xy += x_val * y_val; sum_xx += x_val * x_val;
        }
    }

    T denominator = static_cast<T>(N) * sum_xx - sum_x * sum_x;

    if (fabsf(denominator) < 1e-9f) { // Handle zero denominator
        a = 0.0f;
        b = sum_y / static_cast<T>(N);
    } else {
        a = (static_cast<T>(N) * sum_xy - sum_x * sum_y) / denominator;
        b = (sum_y - a * sum_x) / static_cast<T>(N);
    }

    // Calculate residual at the center pixel
    size_t center_idx = ((size_t)r_pad * Wc_pad + c_pad) * C + chan;
    T center_x = X_pad_hwc[center_idx];
    T center_y = Y_pad_hwc[center_idx];
    r = center_y - (a * center_x + b);
}


// ================================================================
// === GPU KERNELS ================================================
// ================================================================

// --- Kernel 1: Scaling (Optional, assuming input is already [0,1]) ---
// If needed: Applies val = (raw + add_factor) * mul_factor
// Input: d_raw_chw, Output: d_scaled_chw
// ... (Implementation omitted for brevity, assume input is already scaled) ...

// --- Kernel 2: Downscale using Local Mean (CHW -> HWC) ---
// A simple implementation averaging within scale_factor x scale_factor blocks
__global__ void downscale_local_mean_kernel(
    const T* __restrict__ fine_chw,  // Scaled Fine CHW input
    T* __restrict__ coarse_hwc,      // Output Coarse HWC
    int C, int H, int W, int Hc, int Wc, int scale_factor)
{
    // Grid for Coarse output (Hc, Wc, C)
    int c = blockIdx.z;
    int wc = blockIdx.x * blockDim.x + threadIdx.x; // Coarse Width index
    int hc = blockIdx.y * blockDim.y + threadIdx.y; // Coarse Height index

    if (c >= C || hc >= Hc || wc >= Wc) {
        return;
    }

    // Calculate corresponding fine resolution window top-left corner
    int r_fine_start = hc * scale_factor;
    int c_fine_start = wc * scale_factor;

    T sum_val = 0.0f;
    int count = 0;

    // Loop over the scale_factor x scale_factor block in the fine image
    for (int i = 0; i < scale_factor; ++i) {
        int r_fine = r_fine_start + i;
        if (r_fine >= H) continue; // Boundary check

        for (int j = 0; j < scale_factor; ++j) {
            int c_fine = c_fine_start + j;
            if (c_fine >= W) continue; // Boundary check

            // Calculate flat index in CHW fine image
            size_t fine_idx = (size_t)c * H * W + (size_t)r_fine * W + c_fine;
            T val = fine_chw[fine_idx];

            // Include in mean only if valid (e.g., not NaN, or >= 0 if assuming scaled)
            // Using isnanf requires including <cmath> / <math.h> in device code context
            // Or use a specific nodata value if applicable
            if (!isnanf(val)) { // Simple validity check
                 sum_val += val;
                 count++;
            }
        }
    }

    // Calculate flat index in HWC coarse image
    size_t coarse_idx = ((size_t)hc * Wc + wc) * C + c;

    if (count > 0) {
        coarse_hwc[coarse_idx] = sum_val / static_cast<T>(count);
    } else {
        coarse_hwc[coarse_idx] = nanf(""); // Or some nodata value
    }
}


// --- Kernel 3 & 4: Padding and Mask Creation ---
// Reusing kernels from ESTARFM, but operating on HWC data now

// Pad HWC image based on HW mask -> HWC padded image
__global__ void pad_mask_hwc_kernel(
    const T* __restrict__ src_img_hwc,         // Raw input image (H, W, C)
    const unsigned char* __restrict__ mask_hw, // Raw mask (H, W) (1=valid)
    T* __restrict__ dst_img_padded_hwc,        // Output padded image (H_pad, W_pad, C)
    T no_data_val,
    int H, int W, int C, int H_pad, int W_pad, int mid_idx)
{
    // 3D Grid: (Padded W / BlockX, Padded H / BlockY, C)
    int c = blockIdx.z;
    int w_pad = blockIdx.x * blockDim.x + threadIdx.x;
    int r_pad = blockIdx.y * blockDim.y + threadIdx.y;

    if (c >= C || r_pad >= H_pad || w_pad >= W_pad) return;

    int r_src = r_pad - mid_idx;
    int w_src = w_pad - mid_idx;

    size_t dst_idx = ((size_t)r_pad * W_pad + w_pad) * C + c; // Index for HWC padded

    if (r_src >= 0 && r_src < H && w_src >= 0 && w_src < W) {
        size_t mask_idx = (size_t)r_src * W + w_src; // Index for HW mask
        if (mask_hw[mask_idx] == 1) {
            size_t src_idx = ((size_t)r_src * W + w_src) * C + c; // Index for HWC source
            dst_img_padded_hwc[dst_idx] = src_img_hwc[src_idx];
        } else {
            dst_img_padded_hwc[dst_idx] = no_data_val;
        }
    } else {
        dst_img_padded_hwc[dst_idx] = no_data_val;
    }
}

// Create padded boolean mask (HW -> Hpad Wpad)
// (Identical to ESTARFM version)
__global__ void create_padded_mask_kernel( /* ... same as before ... */ );


// --- Kernel 5: Select Similar Pixels ---
// Input: F_tb_pad (HWC padded), Output: indices (HWK), weights (HWK)
// K = similar_num
__global__ void select_similar_pixels_fitfc_kernel(
    const T* __restrict__ F_tb_pad_hwc,           // Padded Fine Base Image (H_pad, W_pad, C)
    const bool* __restrict__ mask_pad_valid,       // Padded Mask (H_pad, W_pad)
    const T* __restrict__ d_distances_flat,     // Precomputed spatial distances (win*win)
    unsigned short* __restrict__ similar_indices,  // Output: Similar neighbor indices (H, W, K) flattened? Or (H, W, K)? Let's use H, W, K.
    T* __restrict__ similar_weights,            // Output: Similar neighbor weights (H, W, K)
    int H, int W, int C, int H_pad, int W_pad,
    int window_size, int mid_idx, int k_similar) // k_similar = similar_num
{
    // 2D Grid: (W / BlockX, H / BlockY)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Fine W index
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Fine H index

    if (row >= H || col >= W) return;

    int center_row_pad = row + mid_idx;
    int center_col_pad = col + mid_idx;
    size_t center_pad_idx_mask = (size_t)center_row_padded * W_pad + center_col_pad;

    // Define max K for local arrays, use parameter similar_num (k_similar)
    // Ensure k_similar is reasonably small for local memory
    constexpr int MAX_K_LOCAL = 50; // Example limit
    if (k_similar > MAX_K_LOCAL) { /* Error or alternative */ return; }
    T local_top_k_dist[MAX_K_LOCAL];
    unsigned short local_top_k_indices[MAX_K_LOCAL]; // Store flat index within window (0 to win*win-1)

    // Initialize top-k arrays
    // Use a value larger than any possible MAD (e.g., C * range + 1)
    // Assuming range is [0,1], max MAD is C. Use C+1.
    T init_val = static_cast<T>(C + 1.0f);
    for (int k = 0; k < k_similar; ++k) {
        local_top_k_dist[k] = init_val;
        local_top_k_indices[k] = 0; // Default index
    }

    // --- Find K most similar pixels ---
    // Only proceed if center pixel itself is valid
    if (mask_pad_valid[center_pad_idx_mask]) {
        // Load center pixel values (all channels)
        T center_vals[MAX_C_LOCAL]; // Assuming C <= MAX_C_LOCAL
        if (C > MAX_C_LOCAL) return; // Guard
        size_t center_pad_idx_data_base = ((size_t)center_row_pad * W_pad + center_col_pad) * C;
        for (int c_ = 0; c_ < C; ++c_) {
            center_vals[c_] = F_tb_pad_hwc[center_pad_idx_data_base + c_];
        }

        // Loop through similarity window
        for (int i = 0; i < window_size; ++i) {
            int neighbor_row_pad = row + i; // Window relative to original top-left
            for (int j = 0; j < window_size; ++j) {
                int neighbor_col_pad = col + j;
                size_t neighbor_pad_idx_mask = (size_t)neighbor_row_pad * W_pad + neighbor_col_pad;

                // Skip if neighbor is invalid
                if (!mask_pad_valid[neighbor_pad_idx_mask]) continue;

                // Calculate MAD
                T mad = 0.0f;
                size_t neighbor_pad_idx_data_base = ((size_t)neighbor_row_pad * W_pad + neighbor_col_pad) * C;
                for (int c_ = 0; c_ < C; ++c_) {
                    mad += fabsf(center_vals[c_] - F_tb_pad_hwc[neighbor_pad_idx_data_base + c_]);
                }
                mad /= static_cast<T>(C);

                // Insertion sort into top-k list (smallest MAD first)
                if (mad < local_top_k_dist[k_similar - 1]) {
                    int pos = k_similar - 1;
                    while (pos > 0 && mad < local_top_k_dist[pos - 1]) {
                        local_top_k_dist[pos] = local_top_k_dist[pos - 1];
                        local_top_k_indices[pos] = local_top_k_indices[pos - 1];
                        pos--;
                    }
                    local_top_k_dist[pos] = mad;
                    // Store flat index relative to window (0 to win_size*win_size - 1)
                    local_top_k_indices[pos] = static_cast<unsigned short>(i * window_size + j);
                }
            } // end j loop
        } // end i loop
    } // end if center valid

    // --- Calculate Weights ---
    T sum_reciprocal_dist = 0.0f;
    T temp_weights[MAX_K_LOCAL]; // Store weights before normalization

    for (int k = 0; k < k_similar; ++k) {
        // If center was invalid, top_k arrays weren't filled, handle this?
        // Let's assume if center invalid, weights/indices remain default/zero.
        unsigned short idx_k = local_top_k_indices[k];
        size_t out_base_idx = ((size_t)row * W + col) * k_similar; // Base index for HWC layout
        similar_indices[out_base_idx + k] = idx_k; // Store flat window index

        // Use precomputed flat spatial distance weights
        // d_distances_flat contains 1 / (1 + d/d_max), so higher value means closer
        // Or if it contains distance+1 (like STARFM), need 1/value. Assume dist+1.
        // Python code: spatial_dist_weight = cfg.T_FLOAT(1.0) / d_distances_flat[idx_k]
        // Let's assume d_distances_flat stores dist+1.
        T spatial_dist_val = d_distances_flat[idx_k];
        T weight_k = (spatial_dist_val > 1e-9f) ? (1.0f / spatial_dist_val) : 0.0f;
        temp_weights[k] = weight_k;
        sum_reciprocal_dist += weight_k;
    }

    // Normalize weights
    if (sum_reciprocal_dist > 1e-9f) {
        T inv_sum = 1.0f / sum_reciprocal_dist;
        for (int k = 0; k < k_similar; ++k) {
             size_t out_base_idx = ((size_t)row * W + col) * k_similar;
             similar_weights[out_base_idx + k] = temp_weights[k] * inv_sum;
        }
    } else { // Handle case where all distances are zero or invalid
        T equal_weight = (k_similar > 0) ? (1.0f / static_cast<T>(k_similar)) : 0.0f;
        for (int k = 0; k < k_similar; ++k) {
            size_t out_base_idx = ((size_t)row * W + col) * k_similar;
            similar_weights[out_base_idx + k] = equal_weight;
        }
    }
}


// --- Kernel 6: Coarse Regression ---
// Input: Padded coarse HWC images. Output: Coarse HWC a, b, r images.
__global__ void regression_fitfc_kernel(
    const T* __restrict__ C_tb_coarse_pad_hwc, // Padded Coarse Base (H_pad, W_pad, C)
    const T* __restrict__ C_tp_coarse_pad_hwc, // Padded Coarse Target (H_pad, W_pad, C)
    T* __restrict__ a_coarse_hwc,            // Output slope (Hc, Wc, C)
    T* __restrict__ b_coarse_hwc,            // Output intercept (Hc, Wc, C)
    T* __restrict__ r_coarse_hwc,            // Output residual (Hc, Wc, C)
    int Hc, int Wc, int C,                   // Coarse dimensions (original)
    int Hc_pad, int Wc_pad, int mid_idx_rm)  // Padded coarse dimensions, regression mid_idx (e.g., 1 for 3x3)
{
    // 3D Grid: (Wc / BlockX, Hc / BlockY, C) - covering ORIGINAL coarse size
    int c = blockIdx.z;
    int wc = blockIdx.x * blockDim.x + threadIdx.x; // Coarse Width index (original)
    int hc = blockIdx.y * blockDim.y + threadIdx.y; // Coarse Height index (original)

    if (c >= C || hc >= Hc || wc >= Wc) {
        return;
    }

    // Calculate center index in PADDED coarse space
    int r_pad = hc + mid_idx_rm;
    int c_pad = wc + mid_idx_rm;

    // Call device function for regression
    T a, b, r;
    linear_regression_3x3_device(
        C_tb_coarse_pad_hwc, C_tp_coarse_pad_hwc,
        r_pad, c_pad,           // Pass center indices in padded space
        Hc_pad, Wc_pad, C, c,   // Padded dims, target channel
        a, b, r);               // Outputs

    // Write results to output arrays (original coarse size, HWC)
    size_t out_idx = ((size_t)hc * Wc + wc) * C + c;
    a_coarse_hwc[out_idx] = a;
    b_coarse_hwc[out_idx] = b;
    r_coarse_hwc[out_idx] = r;
}


// --- Kernel 7: Upscale Coarse Regression Results ---
// Input: Coarse HWC a, b, r. Output: Fine HWC a, b, r_padded
__global__ void upscale_kernel(
    const T* __restrict__ coarse_a_hwc, // Coarse slope (Hc, Wc, C)
    const T* __restrict__ coarse_b_hwc, // Coarse intercept (Hc, Wc, C)
    const T* __restrict__ coarse_r_hwc, // Coarse residual (Hc, Wc, C)
    T* __restrict__ fine_a_hwc,         // Output Fine slope (H, W, C)
    T* __restrict__ fine_b_hwc,         // Output Fine intercept (H, W, C)
    T* __restrict__ fine_r_pad_hwc,     // Output PADDED Fine residual (H_pad, W_pad, C)
    int C, int H, int W, int Hc, int Wc, // Fine & Coarse Dims
    int H_pad, int W_pad, int mid_idx_sim) // Fine Padded Dims & Mid Idx for Residual Padding
{
    // 3D Grid: (W / BlockX, H / BlockY, C) - covering FINE output size
    int c = blockIdx.z;
    int w = blockIdx.x * blockDim.x + threadIdx.x; // Fine Width index
    int r = blockIdx.y * blockDim.y + threadIdx.y; // Fine Height index

    if (c >= C || r >= H || w >= W) {
        return;
    }

    // Use bilinear interpolation to get fine-resolution a and b
    T a_fine = bilinear_interp_hwc(coarse_a_hwc, static_cast<float>(r), static_cast<float>(w), Hc, Wc, C, c);
    T b_fine = bilinear_interp_hwc(coarse_b_hwc, static_cast<float>(r), static_cast<float>(w), Hc, Wc, C, c);

    // Calculate output index for fine a and b (HWC)
    size_t fine_idx = ((size_t)r * W + w) * C + c;
    fine_a_hwc[fine_idx] = a_fine;
    fine_b_hwc[fine_idx] = b_fine;

    // Interpolate residual AND place it in the PADDED fine residual buffer
    T r_fine = bilinear_interp_hwc(coarse_r_hwc, static_cast<float>(r), static_cast<float>(w), Hc, Wc, C, c);

    // Calculate output index for padded fine residual (HWC padded)
    int r_fine_pad = r + mid_idx_sim; // Use similarity mid_idx for residual padding
    int c_fine_pad = w + mid_idx_sim;
    size_t fine_r_pad_idx = ((size_t)r_fine_pad * W_pad + c_fine_pad) * C + c;
    fine_r_pad_hwc[fine_r_pad_idx] = r_fine;

    // Optional: Fill the padding borders of fine_r_pad_hwc with 0 or NaN?
    // Currently only fills the center. Padding borders remain uninitialized unless cleared before kernel launch.
}


// --- Kernel 8: Final Prediction ---
// Input: Fine HWC F_tb, Fine HWC a, Fine HWC b, PADDED Fine HWC r, Indices (HWK), Weights (HWK)
// Output: Fine CHW Preds
__global__ void prediction_fitfc_kernel(
    const T* __restrict__ F_tb_hwc,        // Fine Base Image (H, W, C) - UNPADDED
    const T* __restrict__ a_fine_hwc,      // Upscaled Slope (H, W, C)
    const T* __restrict__ b_fine_hwc,      // Upscaled Intercept (H, W, C)
    const T* __restrict__ r_fine_pad_hwc,  // PADDED Upscaled Residual (H_pad, W_pad, C)
    const unsigned short* __restrict__ similar_indices, // Indices (H, W, K) flat
    const T* __restrict__ similar_weights, // Weights (H, W, K) flat
    T* __restrict__ F_tp_pred_chw,       // Output Prediction (C, H, W)
    int H, int W, int C, int H_pad, int W_pad, // Fine & Padded Dims
    int window_size, int mid_idx_sim, int k_similar, // Sim window params
    float clip_min, float clip_max)       // Clipping range
{
    // 3D Grid: (W / BlockX, H / BlockY, C)
    int chan = blockIdx.z;
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Fine W index
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Fine H index

    if (chan >= C || row >= H || col >= W) return;

    // Get upscaled coefficients for the center pixel
    size_t center_hwc_idx = ((size_t)row * W + col) * C + chan;
    T a = a_fine_hwc[center_hwc_idx];
    T b = b_fine_hwc[center_hwc_idx];

    // Residual Model prediction for the center pixel
    T f_tb_center = F_tb_hwc[center_hwc_idx];
    // T rm_pred_center = f_tb_center * a + b; // Not directly used in final sum

    T sf_sum = 0.0f; // Weighted sum of neighbor residual model predictions
    T rc_sum = 0.0f; // Weighted sum of neighbor residuals

    // Base index for reading this pixel's similar indices/weights
    size_t sim_base_idx = ((size_t)row * W + col) * k_similar;

    // Loop over K similar neighbors
    for (int k = 0; k < k_similar; ++k) {
        size_t k_idx = sim_base_idx + k;
        unsigned short neighbor_flat_idx = similar_indices[k_idx]; // Flat index within window
        T weight_k = similar_weights[k_idx];

        // Convert flat window index back to 2D window offset (i, j)
        int offset_i = neighbor_flat_idx / window_size;
        int offset_j = neighbor_flat_idx % window_size;

        // Calculate neighbor's original fine coordinates (unpadded)
        // Need clipping as neighbor might be outside image bounds relative to center
        int neighbor_row_unpad = row + offset_i - mid_idx_sim;
        int neighbor_col_unpad = col + offset_j - mid_idx_sim;

        // Clamp neighbor coordinates to valid original image range [0, H-1], [0, W-1]
        neighbor_row_unpad = max(0, min(H - 1, neighbor_row_unpad));
        neighbor_col_unpad = max(0, min(W - 1, neighbor_col_unpad));

        // Index for reading neighbor's data from UNPADDED fine arrays (a, b, F_tb)
        size_t neighbor_hwc_idx = ((size_t)neighbor_row_unpad * W + neighbor_col_unpad) * C + chan;

        // Calculate neighbor's residual model prediction
        T f_tb_neighbor = F_tb_hwc[neighbor_hwc_idx];
        T a_n = a_fine_hwc[neighbor_hwc_idx];
        T b_n = b_fine_hwc[neighbor_hwc_idx];
        T rm_pred_neighbor = f_tb_neighbor * a_n + b_n;
        sf_sum += weight_k * rm_pred_neighbor;

        // Index for reading neighbor's residual from PADDED residual array
        // Use the original window offsets (i, j) relative to the center's PADDED coordinates
        int neighbor_row_pad_r = row + i; // Same as current_row_padded in select_similar
        int neighbor_col_pad_r = col + j; // Same as current_col_padded in select_similar
        size_t neighbor_r_pad_idx = ((size_t)(row + offset_i) * W_pad + (col + offset_j)) * C + chan; // Index in r_fine_pad_hwc
        T r_neighbor = r_fine_pad_hwc[neighbor_r_pad_idx];
        rc_sum += weight_k * r_neighbor;

    } // End k loop

    // Final prediction = weighted neighbor RM preds + weighted neighbor residuals
    T final_val = sf_sum + rc_sum;

    // Clip final value
    final_val = fmaxf(clip_min, fminf(clip_max, final_val));

    // Write to output (CHW format)
    size_t out_idx = (size_t)chan * H * W + (size_t)row * W + col;
    F_tp_pred_chw[out_idx] = final_val;
}


// ================================================================
// === HOST CLASS IMPLEMENTATION ==================================
// ================================================================

// --- Constructor ---
FitFCModel::FitFCModel(int rm_win_size, int similar_win_size, int similar_num, T im_nodata,
                       const std::vector<int>& block_dims_pred, float clip_min, float clip_max) :
    rm_win_size_(rm_win_size), similar_win_size_(similar_win_size), similar_num_(similar_num),
    im_nodata_(im_nodata), cuda_block_dims_pred_(block_dims_pred),
    internal_min_val_(clip_min), internal_max_val_(clip_max),
    rm_mid_idx_(rm_win_size / 2), sim_mid_idx_(similar_win_size / 2)
{
    // --- Validation ---
    if (rm_win_size_ <= 0 || rm_win_size_ % 2 == 0) throw std::invalid_argument("[FitFCModel] rm_win_size must be positive odd integer.");
    if (similar_win_size_ <= 0 || similar_win_size_ % 2 == 0) throw std::invalid_argument("[FitFCModel] similar_win_size must be positive odd integer.");
    if (similar_num_ <= 0) throw std::invalid_argument("[FitFCModel] similar_num must be positive.");
    if (cuda_block_dims_pred_.size() != 3) throw std::invalid_argument("[FitFCModel] block_dims_pred must be size 3 (x, y, z).");
    // ... (Add block dim product validation if needed, depends on prediction kernel's needs) ...

    // --- Precompute Similarity Spatial Distance Weights ---
    std::vector<T> sim_dist_weights_host = calculate_sim_distance_weights_cpu(similar_win_size_);
    size_t sim_weights_bytes = sim_dist_weights_host.size() * sizeof(T);

    T* temp_sim_dist = nullptr;
    try {
        CHECK_CUDA(cudaMalloc(&temp_sim_dist, sim_weights_bytes));
        CHECK_CUDA(cudaMemcpy(temp_sim_dist, sim_dist_weights_host.data(), sim_weights_bytes, cudaMemcpyHostToDevice));
        d_sim_distances_flat_ = temp_sim_dist;
    } catch (...) {
        if (temp_sim_dist) cudaFree(temp_sim_dist);
        d_sim_distances_flat_ = nullptr;
        throw;
    }
     std::cout << "[FitFCModel] Initialized. Sim Window=" << similar_win_size_ << ", RM Window=" << rm_win_size_ << std::endl;
}

// --- Destructor ---
FitFCModel::~FitFCModel() {
    if (d_sim_distances_flat_) cudaFree(d_sim_distances_flat_);
     // std::cout << "[FitFCModel] Destroyed." << std::endl;
}

// --- CPU Helper: Calculate Similarity Distance Weights ---
// Returns 1D vector of weights (1 / (dist+1)) for the similarity window
std::vector<T> FitFCModel::calculate_sim_distance_weights_cpu(int win_size) {
    int mid = win_size / 2;
    std::vector<T> weights(win_size * win_size);
    T max_dist = static_cast<T>(sqrtf(2.0f * mid * mid)); // Max possible distance in window
    if (max_dist <= 0.0f) max_dist = 1.0f;

    for (int i = 0; i < win_size; ++i) {
        for (int j = 0; j < win_size; ++j) {
            T dx = static_cast<T>(i - mid);
            T dy = static_cast<T>(j - mid);
            T dist = sqrtf(dx * dx + dy * dy);
            // Weight calculation might differ, Python code uses 1.0 / d_distances_flat[idx_k]
            // Let's assume d_distances_flat stores (dist + 1) for consistency?
            // Or maybe just the spatial distance weight used in weighting: 1 / (1 + d / d_max) ?
            // Python ref: spatial_dist_weight = cfg.T_FLOAT(1.0) / d_distances_flat[idx_k]
            // where d_distances_flat seems to be precomputed spatial_distance_weights(win_size).flatten()
            // Let's implement spatial_distance_weights assuming it returns dist+1 for now, matching STARFM style.
            T dist_plus_1 = dist / max_dist + 1.0f; // Normalize and add 1
            // Store this value, the kernel will take reciprocal if needed.
            weights[i * win_size + j] = dist_plus_1;
        }
    }
    return weights;
}


// --- Main Prediction Method ---
std::pair<std::vector<T>, std::map<std::string, float>> FitFCModel::predict(
    const T* F_tb_chw_ptr, const T* C_tb_chw_ptr, const T* C_tp_chw_ptr, // Raw CHW inputs
    const unsigned char* combined_mask_ptr, // Raw HW mask
    int C, int H, int W, int Hc, int Wc)   // Fine & Coarse dims
{
    // --- Validation ---
    if (!F_tb_chw_ptr || !C_tb_chw_ptr || !C_tp_chw_ptr || !combined_mask_ptr) { /* Error */ }
    if (C <= 0 || H <= 0 || W <= 0 || Hc <= 0 || Wc <= 0) { /* Error */ }
    if (!d_sim_distances_flat_) { /* Error */ }
    int scale_factor_h = H / Hc; int scale_factor_w = W / Wc;
    if (H % Hc != 0 || W % Wc != 0 || scale_factor_h != scale_factor_w || scale_factor_h <= 0) {
         throw std::invalid_argument("[FitFCModel] Dimensions H, W must be integer multiples of Hc, Wc with the same scale factor.");
    }
    int scale_factor = scale_factor_h; // Assuming uniform scale factor

    std::map<std::string, float> timings;
    CudaTimer overall_timer("CPU: Overall Predict", false); overall_timer.start();

    // === 1. Allocate GPU Memory ===
    CudaTimer alloc_timer("GPU: Allocations", true); alloc_timer.start();

    T *d_F_tb_chw=nullptr, *d_C_tb_chw=nullptr, *d_C_tp_chw=nullptr; // Raw inputs CHW
    T *d_F_tb_hwc=nullptr, *d_C_tb_coarse_hwc=nullptr, *d_C_tp_coarse_hwc=nullptr; // Scaled/Downscaled HWC
    T *d_F_tb_pad_hwc=nullptr, *d_C_tb_coarse_pad_hwc=nullptr, *d_C_tp_coarse_pad_hwc=nullptr; // Padded HWC
    unsigned char* d_mask_hw = nullptr; // Raw mask HW
    bool* d_mask_pad_valid_fine = nullptr; // Padded mask for Fine grid
    bool* d_mask_pad_valid_coarse = nullptr; // Padded mask for Coarse grid (smaller padding)
    unsigned short* d_similar_indices = nullptr; // Similar pixel results
    T* d_similar_weights = nullptr;
    T *d_a_coarse=nullptr, *d_b_coarse=nullptr, *d_r_coarse=nullptr; // Coarse regression results HWC
    T *d_a_fine=nullptr, *d_b_fine=nullptr, *d_r_fine_pad=nullptr; // Upscaled results HWC/Padded HWC
    T* d_preds_chw = nullptr; // Final output CHW

    size_t fine_pixels = (size_t)H * W; size_t coarse_pixels = (size_t)Hc * Wc;
    size_t fine_chw_bytes = (size_t)C * fine_pixels * sizeof(T);
    size_t coarse_chw_bytes = (size_t)C * coarse_pixels * sizeof(T); // Although input is C_tb/tp
    size_t fine_hwc_bytes = fine_chw_bytes; size_t coarse_hwc_bytes = coarse_chw_bytes;
    size_t mask_hw_bytes = fine_pixels * sizeof(unsigned char);

    int H_pad_fine = H + 2 * sim_mid_idx_; int W_pad_fine = W + 2 * sim_mid_idx_;
    int H_pad_coarse = Hc + 2 * rm_mid_idx_; int W_pad_coarse = Wc + 2 * rm_mid_idx_; // Use RM window for coarse padding
    size_t fine_pad_pixels = (size_t)H_pad_fine * W_pad_fine;
    size_t coarse_pad_pixels = (size_t)H_pad_coarse * W_pad_coarse;
    size_t fine_pad_hwc_bytes = fine_pad_pixels * C * sizeof(T);
    size_t coarse_pad_hwc_bytes = coarse_pad_pixels * C * sizeof(T);
    size_t fine_mask_pad_bytes = fine_pad_pixels * sizeof(bool);
    size_t coarse_mask_pad_bytes = coarse_pad_pixels * sizeof(bool); // Need separate padded mask for coarse regression window

    size_t similar_idx_bytes = fine_pixels * similar_num_ * sizeof(unsigned short);
    size_t similar_wgt_bytes = fine_pixels * similar_num_ * sizeof(T);

    // Allocate all buffers (add try-catch)
    try {
        CHECK_CUDA(cudaMalloc(&d_F_tb_chw, fine_chw_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tb_chw, fine_chw_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tp_chw, fine_chw_bytes));
        CHECK_CUDA(cudaMalloc(&d_mask_hw, mask_hw_bytes));
        // Allocate HWC intermediates (can reuse after transpose/downscale)
        CHECK_CUDA(cudaMalloc(&d_F_tb_hwc, fine_hwc_bytes));
        CHECK_CUDA(cudaMalloc(&d_C_tb_coarse_hwc, coarse_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tp_coarse_hwc, coarse_hwc_bytes));
        // Allocate Padded buffers
        CHECK_CUDA(cudaMalloc(&d_F_tb_pad_hwc, fine_pad_hwc_bytes));
        CHECK_CUDA(cudaMalloc(&d_C_tb_coarse_pad_hwc, coarse_pad_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_C_tp_coarse_pad_hwc, coarse_pad_hwc_bytes));
        CHECK_CUDA(cudaMalloc(&d_mask_pad_valid_fine, fine_mask_pad_bytes)); CHECK_CUDA(cudaMalloc(&d_mask_pad_valid_coarse, coarse_mask_pad_bytes));
        // Allocate intermediate results
        CHECK_CUDA(cudaMalloc(&d_similar_indices, similar_idx_bytes)); CHECK_CUDA(cudaMalloc(&d_similar_weights, similar_wgt_bytes));
        CHECK_CUDA(cudaMalloc(&d_a_coarse, coarse_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_b_coarse, coarse_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_r_coarse, coarse_hwc_bytes));
        CHECK_CUDA(cudaMalloc(&d_a_fine, fine_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_b_fine, fine_hwc_bytes)); CHECK_CUDA(cudaMalloc(&d_r_fine_pad, fine_pad_hwc_bytes)); // Padded residual
        // Allocate Final Output
        CHECK_CUDA(cudaMalloc(&d_preds_chw, fine_chw_bytes));
    } catch (...) { /* Cleanup partially allocated buffers */ throw; }
    timings["GPU: Allocations"] = alloc_timer.stop();

    // === 2. Copy RAW Inputs H2D ===
    CudaTimer h2d_timer("GPU: H2D Raw Inputs", true); h2d_timer.start();
    try {
        CHECK_CUDA(cudaMemcpy(d_F_tb_chw, F_tb_chw_ptr, fine_chw_bytes, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_C_tb_chw, C_tb_chw_ptr, fine_chw_bytes, cudaMemcpyHostToDevice)); // Copy full fine res C_tb
        CHECK_CUDA(cudaMemcpy(d_C_tp_chw, C_tp_chw_ptr, fine_chw_bytes, cudaMemcpyHostToDevice)); // Copy full fine res C_tp
        CHECK_CUDA(cudaMemcpy(d_mask_hw, combined_mask_ptr, mask_hw_bytes, cudaMemcpyHostToDevice));
    } catch (...) { /* Cleanup */ throw; }
    timings["GPU: H2D Raw Inputs"] = h2d_timer.stop();

    // === 3. GPU Preprocessing: Scaling(Optional) -> Downscaling -> Padding ===
    CudaTimer gpu_prep_timer("GPU: Preprocessing Kernels", true); gpu_prep_timer.start();

    // --- Assuming inputs are already scaled [0, 1] ---
    // If scaling needed, launch scale_kernel here on d_F/C_tb/tp_chw

    // --- Downscaling C_tb, C_tp (CHW -> HWC) ---
    dim3 coarse_grid( (Wc + 15)/16, (Hc + 15)/16, C ); // Grid for coarse output HWC
    dim3 coarse_block(16, 16, 1);
    downscale_local_mean_kernel<<<coarse_grid, coarse_block>>>(d_C_tb_chw, d_C_tb_coarse_hwc, C, H, W, Hc, Wc, scale_factor);
    CHECK_CUDA(cudaGetLastError());
    downscale_local_mean_kernel<<<coarse_grid, coarse_block>>>(d_C_tp_chw, d_C_tp_coarse_hwc, C, H, W, Hc, Wc, scale_factor);
    CHECK_CUDA(cudaGetLastError());

    // --- Transpose F_tb (CHW -> HWC) ---
    // This requires a dedicated transpose kernel or library (e.g., cuBLAS, cuTENSOR)
    // Simple kernel implementation (can be optimized):
    // transpose_chw_to_hwc_kernel<<<...>>>(d_F_tb_chw, d_F_tb_hwc, C, H, W);
    // For now, let's assume d_F_tb_hwc is populated correctly after scaling if needed.
    // If F_tb_chw is used directly, padding needs CHW input. Let's assume we have d_F_tb_hwc.
    // *** Placeholder: Assume F_tb is available in HWC format on GPU (d_F_tb_hwc) ***
    // If scaling wasn't done, copy d_F_tb_chw might be needed after transpose if reusing buffer
    // This transpose step is a missing piece here. For now, proceed assuming d_F_tb_hwc exists.


    // --- Padding and Mask Creation (using HWC inputs) ---
    dim3 pad_block_fine(16, 16, 1); // Block for padding fine HWC -> HWCpad
    dim3 pad_grid_fine( (W_pad_fine + 15)/16, (H_pad_fine + 15)/16, C);
    pad_mask_hwc_kernel<<<pad_grid_fine, pad_block_fine>>>(d_F_tb_hwc, d_mask_hw, d_F_tb_pad_hwc, im_nodata_, H, W, C, H_pad_fine, W_pad_fine, sim_mid_idx_);
    CHECK_CUDA(cudaGetLastError());

    dim3 pad_block_coarse(16, 16, 1); // Block for padding coarse HWC -> HWCpad
    dim3 pad_grid_coarse( (W_pad_coarse + 15)/16, (H_pad_coarse + 15)/16, C);
    pad_mask_hwc_kernel<<<pad_grid_coarse, pad_block_coarse>>>(d_C_tb_coarse_hwc, d_mask_hw, d_C_tb_coarse_pad_hwc, im_nodata_, Hc, Wc, C, H_pad_coarse, W_pad_coarse, rm_mid_idx_); // Use coarse dims/mask
    CHECK_CUDA(cudaGetLastError());
    pad_mask_hwc_kernel<<<pad_grid_coarse, pad_block_coarse>>>(d_C_tp_coarse_hwc, d_mask_hw, d_C_tp_coarse_pad_hwc, im_nodata_, Hc, Wc, C, H_pad_coarse, W_pad_coarse, rm_mid_idx_);
    CHECK_CUDA(cudaGetLastError());


    // --- Create Padded Masks ---
    dim3 mask_pad_block(16, 16);
    dim3 mask_pad_grid_fine( (W_pad_fine + 15)/16, (H_pad_fine + 15)/16 );
    create_padded_mask_kernel<<<mask_pad_grid_fine, mask_pad_block>>>(d_mask_hw, d_mask_pad_valid_fine, H, W, H_pad_fine, W_pad_fine, sim_mid_idx_);
    CHECK_CUDA(cudaGetLastError());

    dim3 mask_pad_grid_coarse( (W_pad_coarse + 15)/16, (H_pad_coarse + 15)/16 );
    create_padded_mask_kernel<<<mask_pad_grid_coarse, mask_pad_block>>>(d_mask_hw, d_mask_pad_valid_coarse, Hc, Wc, H_pad_coarse, W_pad_coarse, rm_mid_idx_); // Use coarse dims/mask
    CHECK_CUDA(cudaGetLastError());


    // Free raw inputs now that padded versions exist (if transpose allows reuse)
    // CHECK_CUDA(cudaFree(d_F_tb_chw)); // Keep if needed by prediction kernel
    CHECK_CUDA(cudaFree(d_C_tb_chw)); CHECK_CUDA(cudaFree(d_C_tp_chw));
    CHECK_CUDA(cudaFree(d_mask_hw));
    // Free HWC intermediates if padded versions are sufficient
    // CHECK_CUDA(cudaFree(d_F_tb_hwc)); // Keep if needed by prediction kernel
    CHECK_CUDA(cudaFree(d_C_tb_coarse_hwc)); CHECK_CUDA(cudaFree(d_C_tp_coarse_hwc));


    CHECK_CUDA(cudaDeviceSynchronize()); // Sync after prep kernels
    timings["GPU: Preprocessing Kernels"] = gpu_prep_timer.stop();


    // === 4. Run Main GPU Computations ===
    std::vector<T> preds_host; // Final result host vector
    run_fitfc_gpu( // Call helper function with GPU pointers
        d_F_tb_pad_hwc,         // Use padded fine HWC
        d_C_tb_coarse_pad_hwc, d_C_tp_coarse_pad_hwc, // Use padded coarse HWC
        d_mask_pad_valid_fine,  // Use padded fine mask
        d_mask_pad_valid_coarse, // Separate padded coarse mask might be needed by regression? Assume fine for now.
        d_similar_indices, d_similar_weights, // Intermediate buffers
        d_a_coarse, d_b_coarse, d_r_coarse,       // Coarse results
        d_a_fine, d_b_fine, d_r_fine_pad,         // Fine results
        d_preds_chw,           // Final Output buffer CHW
        preds_host,            // Host vector to fill
        C, H, W, Hc, Wc, H_pad_fine, W_pad_fine, H_pad_coarse, W_pad_coarse, scale_factor,
        timings
    );


    // === 5. Free Remaining GPU Buffers ===
     CudaTimer free_timer("GPU: Final Free", true); free_timer.start();
     // Free padded inputs and all intermediates
     cudaFree(d_F_tb_pad_hwc); cudaFree(d_C_tb_coarse_pad_hwc); cudaFree(d_C_tp_coarse_pad_hwc);
     cudaFree(d_mask_pad_valid_fine); cudaFree(d_mask_pad_valid_coarse); // Free both masks
     cudaFree(d_similar_indices); cudaFree(d_similar_weights);
     cudaFree(d_a_coarse); cudaFree(d_b_coarse); cudaFree(d_r_coarse);
     cudaFree(d_a_fine); cudaFree(d_b_fine); cudaFree(d_r_fine_pad);
     cudaFree(d_preds_chw);
     // Free raw inputs if not done earlier
     cudaFree(d_F_tb_chw); // Free the remaining raw input

    timings["GPU: Final Free"] = free_timer.stop();

    timings["CPU: Overall Predict"] = overall_timer.stop();
    return {std::move(preds_host), timings};
}


// --- Helper: GPU Kernel Execution Stage ---
void FitFCModel::run_fitfc_gpu(
    const T* d_F_tb_pad_hwc, const T* d_C_tb_coarse_pad_hwc, const T* d_C_tp_coarse_pad_hwc,
    const bool* d_mask_pad_valid_fine, const bool* d_mask_pad_valid_coarse, // Separate masks? Assume fine used by kernel 5?
    // Intermediate buffers (allocated by caller now)
    unsigned short* d_similar_indices, T* d_similar_weights,
    T* d_a_coarse, T* d_b_coarse, T* d_r_coarse,
    T* d_a_fine, T* d_b_fine, T* d_r_fine_pad,
    T* d_preds_chw, // Output buffer CHW
    std::vector<T>& preds_host, // Host vector to fill
    int C, int H, int W, int Hc, int Wc, int H_pad_fine, int W_pad_fine, int H_pad_coarse, int W_pad_coarse, int scale_factor,
    std::map<std::string, float>& timings)
{
    CudaTimer gpu_kernel_timer("GPU: Kernel Stage", true); gpu_kernel_timer.start();

    // Similarity spatial weights (d_sim_distances_flat_) are member, already on GPU

    // === Kernel 5: Select Similar Pixels ===
    CudaTimer k5_timer("GPU: K5 SelectSimilar", true); k5_timer.start();
    dim3 sim_block(16, 16); // 2D block
    dim3 sim_grid( (W + sim_block.x - 1) / sim_block.x, (H + sim_block.y - 1) / sim_block.y ); // 2D grid for Fine output
    select_similar_pixels_fitfc_kernel<<<sim_grid, sim_block>>>(
        d_F_tb_pad_hwc, d_mask_pad_valid_fine, d_sim_distances_flat_,
        d_similar_indices, d_similar_weights,
        H, W, C, H_pad_fine, W_pad_fine,
        similar_win_size_, sim_mid_idx_, similar_num_
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize()); // Sync needed before next kernel uses results
    timings["GPU: K5 SelectSimilar"] = k5_timer.stop();


    // === Kernel 6: Coarse Regression ===
    CudaTimer k6_timer("GPU: K6 CoarseRegression", true); k6_timer.start();
    dim3 coarse_reg_block(8, 8, 4); // Example 3D block for coarse grid, tune this
     if (C<4) coarse_reg_block.z = C; // Adjust Z dim if C is small
    dim3 coarse_reg_grid( (Wc + coarse_reg_block.x - 1)/coarse_reg_block.x, (Hc + coarse_reg_block.y - 1)/coarse_reg_block.y, (C + coarse_reg_block.z -1)/coarse_reg_block.z );
    regression_fitfc_kernel<<<coarse_reg_grid, coarse_reg_block>>>(
        d_C_tb_coarse_pad_hwc, d_C_tp_coarse_pad_hwc,
        d_a_coarse, d_b_coarse, d_r_coarse,
        Hc, Wc, C, H_pad_coarse, W_pad_coarse, rm_mid_idx_
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize()); // Sync needed before upscaling
    timings["GPU: K6 CoarseRegression"] = k6_timer.stop();


    // === Kernel 7: Upscale Regression Results ===
    CudaTimer k7_timer("GPU: K7 Upscale", true); k7_timer.start();
    dim3 upscale_block(16, 16, 1); // Example 3D block for fine grid, Z dim processes channels
    if(C<1) upscale_block.z=C; // Adjust Z if needed
    dim3 upscale_grid( (W + upscale_block.x -1)/upscale_block.x, (H + upscale_block.y - 1)/upscale_block.y, (C + upscale_block.z - 1)/upscale_block.z );
    // Clear padded residual buffer before kernel? Assume kernel writes only valid center area.
    // CHECK_CUDA(cudaMemset(d_r_fine_pad, 0, (size_t)H_pad_fine * W_pad_fine * C * sizeof(T))); // Optional clear
    upscale_kernel<<<upscale_grid, upscale_block>>>(
        d_a_coarse, d_b_coarse, d_r_coarse, // Inputs (Hc, Wc, C)
        d_a_fine, d_b_fine, d_r_fine_pad,   // Outputs (H,W,C) / (Hpad,Wpad,C)
        C, H, W, Hc, Wc,
        H_pad_fine, W_pad_fine, sim_mid_idx_ // Use sim padding for residual
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize()); // Sync needed before prediction kernel
    timings["GPU: K7 Upscale"] = k7_timer.stop();

    // === Kernel 8: Final Prediction ===
    CudaTimer k8_timer("GPU: K8 Prediction", true); k8_timer.start();
    // Use prediction block dims from member
    dim3 pred_block(cuda_block_dims_pred_[0], cuda_block_dims_pred_[1], cuda_block_dims_pred_[2]);
    dim3 pred_grid( (W + pred_block.x -1)/pred_block.x, (H + pred_block.y - 1)/pred_block.y, (C + pred_block.z - 1)/pred_block.z );

    // Need UNPADDED F_tb_hwc for this kernel as implemented
    // Requires the transpose kernel mentioned earlier, or pass d_F_tb_chw and transpose inside?
    // For now, assume d_F_tb_hwc (unpadded) was somehow created earlier.
    // *** Placeholder: This needs the unpadded d_F_tb_hwc ***
    T* d_F_tb_hwc_unpadded_placeholder = nullptr; // This pointer needs to be valid!

    prediction_fitfc_kernel<<<pred_grid, pred_block>>>(
        d_F_tb_hwc_unpadded_placeholder, // *** Needs unpadded HWC F_tb ***
        d_a_fine, d_b_fine, d_r_fine_pad,
        d_similar_indices, d_similar_weights,
        d_preds_chw, // Output CHW
        H, W, C, H_pad_fine, W_pad_fine,
        similar_win_size_, sim_mid_idx_, similar_num_,
        internal_min_val_, internal_max_val_
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize()); // Sync before final D2H copy
    timings["GPU: K8 Prediction"] = k8_timer.stop();


    // === Copy Final Result D2H ===
    CudaTimer d2h_timer("GPU: D2H Result", true); d2h_timer.start();
    size_t preds_bytes = (size_t)C * H * W * sizeof(T);
    preds_host.resize((size_t)C * H * W);
    CHECK_CUDA(cudaMemcpy(preds_host.data(), d_preds_chw, preds_bytes, cudaMemcpyDeviceToHost));
    timings["GPU: D2H Result"] = d2h_timer.stop();

    timings["GPU: Kernel Stage"] = gpu_kernel_timer.stop(); // Includes D2H
}

// === Device & Kernel Implementations ===
// (Need full implementations for all kernels: pad_mask_hwc_kernel, create_padded_mask_kernel,
//  select_similar_pixels_fitfc_kernel, regression_fitfc_kernel, upscale_kernel,
//  prediction_fitfc_kernel, and the device function linear_regression_3x3_device)
// ... implementations based on previous code snippets and plan ...