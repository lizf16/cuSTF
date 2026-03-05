// estarfm_cuda_core.h
#ifndef ESTARFM_CUDA_CORE_H
#define ESTARFM_CUDA_CORE_H

#include "cuda_utils.h" // <<< INCLUDE SHARED UTILS
#include <vector>
#include <map>
#include <string>
#include <numeric>

// <<< REMOVE T, CHECK_CUDA, CudaTimer definitions >>>

// Main class encapsulating ESTARFM logic
class ESTARFMModel {
private:
    // --- Parameters ---
    int window_size_; T im_nodata_; int number_class_;
    T dn_min_; T dn_max_; int min_pixel_threshold_;
    std::vector<int> cuda_block_dims_; // <<< Expects 2D block dims
    int max_f_table_idx_; int mid_idx_;
    // --- Precomputed Data ---
    std::vector<T> spat_dist_host_; T* d_spat_dist_ = nullptr; T* d_f_table_ = nullptr;
    // --- Internal Helpers ---
    std::vector<T> calculate_spatial_distance_cpu(int ws, int mid);
    std::vector<T> calculate_similarity_threshold_cpu(const T* f_ptr, int C, int H, int W);
    void prepare_input_and_predict_gpu(const T* matrix_host_ptr, const unsigned char* mask_pad_valid_host_ptr,
                                       const std::vector<T>& sim_threshold_vec, std::vector<T>& preds_host,
                                       int C, int H, int W, int H_pad, int W_pad, std::map<std::string, float>& timings);
public:
    ESTARFMModel(int window_size = 51, T im_nodata = -99.0f, int number_class = 4,
                 T dn_min = 0.0f, T dn_max = 1.0f, int min_pixel_threshold = 5,
                 const std::vector<int>& block_dims = {16, 16}, // <<< Default 2D block
                 const std::vector<T>& f_table_data = {});
    ~ESTARFMModel();
    std::pair<std::vector<T>, std::map<std::string, float>> predict(
        const T* c0_ptr, const T* f0_ptr, const T* c1_ptr, const T* f1_ptr, const T* c2_ptr,
        const unsigned char* combined_mask_ptr, int C, int H, int W);
    // --- Getters ---
    int get_window_size() const { return window_size_; }
    T get_nodata() const { return im_nodata_; }
    const std::vector<int>& get_block_dims() const { return cuda_block_dims_; }
};
#endif // ESTARFM_CUDA_CORE_H