#ifndef FITFC_CUDA_CORE_H
#define FITFC_CUDA_CORE_H

#include "cuda_utils.h" // Shared: T, CHECK_CUDA, CudaTimer
#include <vector>
#include <string>
#include <map>
#include <stdexcept>
#include <numeric>

class FitFCModel {
private:
    // --- Parameters ---
    int rm_win_size_;             // Regression window size (coarse)
    int similar_win_size_;        // Similarity window size (fine)
    int similar_num_;             // K - Number of similar pixels
    T im_nodata_;                 // Nodata value (used for initial padding/masking)
    std::vector<int> cuda_block_dims_pred_; // Block dims for final prediction kernel (e.g., 3D)
    // Block dims for other 2D kernels can be fixed or derived
    float internal_min_val_ = 0.0f; // Internal clipping range
    float internal_max_val_ = 1.0f; // Internal clipping range


    // --- Precomputed GPU Data ---
    int rm_mid_idx_;
    int sim_mid_idx_;
    T* d_sim_distances_flat_ = nullptr; // Similarity spatial distance weights

    // --- Internal Helper Functions ---
    // CPU function called by constructor
    std::vector<T> calculate_sim_distance_weights_cpu(int win_size);

    // GPU execution helper (contains kernel launches)
    void run_fitfc_gpu(
        // Pointers to RAW data on GPU
        const T* d_F_tb_chw, const T* d_C_tb_chw, const T* d_C_tp_chw,
        const unsigned char* d_mask_hw, // Raw mask (HW) on GPU
        // Output buffer pointer
        T* d_preds_chw,
        // Dimensions
        int C, int H, int W, int Hc, int Wc, int scale_factor,
        // Output timings map
        std::map<std::string, float>& timings);

public:
    // --- Constructor ---
    FitFCModel(int rm_win_size = 3, // Default regression window (often small)
               int similar_win_size = 51,
               int similar_num = 20,
               T im_nodata = -99.0f,
               const std::vector<int>& block_dims_pred = {8, 8, 8}, // 3D block for prediction kernel
               float clip_min = 0.0f, float clip_max = 1.0f
               );

    // --- Destructor ---
    ~FitFCModel();

    // --- Prediction Function ---
    // Takes pointers to raw host data (CHW format) and raw combined mask (HW)
    std::pair<std::vector<T>, std::map<std::string, float>> predict(
        const T* F_tb_chw_ptr,
        const T* C_tb_chw_ptr,
        const T* C_tp_chw_ptr,
        const unsigned char* combined_mask_ptr, // Combined HxW raw mask host pointer (uchar)
        int C, int H, int W, // Fine dimensions
        int Hc, int Wc      // Coarse dimensions
        );

    // --- Getters ---
    int get_rm_window_size() const { return rm_win_size_; }
    int get_similar_window_size() const { return similar_win_size_; }
    int get_similar_num() const { return similar_num_; }
    const std::vector<int>& get_block_dims() const { return cuda_block_dims_pred_; }
};

#endif // FITFC_CUDA_CORE_H