#ifndef STARFM_CUDA_CORE_H
#define STARFM_CUDA_CORE_H

#include "cuda_utils.h" // <<< INCLUDE SHARED UTILS
#include <vector>
#include <string>
#include <map>


// Main class encapsulating STARFM logic
class StarFMModel {
private:
    // --- Parameters ---
    int window_size;
    float im_nodata;
    int number_class;
    int mid_idx;
    float spec_uncertainty;
    float temp_uncertainty;
    std::vector<int> cuda_block_dims_; // <<< Store block dimensions

    // --- Precomputed Data ---
    std::vector<T> spat_dist_host;
    T* d_spat_dist = nullptr;

    // --- Internal Helper Functions ---
    std::vector<T> calculate_spatial_distance_cpu(int ws, int mid);
    std::vector<T> calculate_similarity_threshold_cpu(
        const T* f0_ptr, int C, int H, int W);

    // <<< Removed block_dims from signature >>>
    void prepare_input_and_predict_gpu(
        const T* matrix_host_ptr,
        const std::vector<T>& sim_threshold_vec,
        std::vector<T>& preds_host,
        int C, int H, int W, int H_pad, int W_pad,
        std::map<std::string, float>& timings);

public:
    // --- Constructor ---
    // <<< Added block_dims argument >>>
    StarFMModel(int ws = 51, T nodata = -99.0f, int num_class = 5,
                T uncertainty_fine = 0.03f, T uncertainty_coarse = 0.03f,
                const std::vector<int>& block_dims = {16, 16, 1}); // <<< ADDED

    // --- Destructor ---
    ~StarFMModel();

    // --- Prediction Function ---
    // <<< Changed to accept single combined mask pointer >>>
    std::pair<std::vector<T>, std::map<std::string, float>> predict(
        const T* c0_ptr, const T* f0_ptr, const T* c1_ptr,
        const unsigned char* combined_mask_ptr, // <<< CHANGED
        int C, int H, int W);
    // <<< ------------------------------------------------ >>>

    // --- Getters ---
    int get_window_size() const { return window_size; }
    T get_nodata() const { return im_nodata; }
    const std::vector<int>& get_block_dims() const { return cuda_block_dims_; } // Optional getter
};

#endif // STARFM_CUDA_CORE_H