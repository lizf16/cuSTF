// bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <limits> // Required for numeric_limits

#include "cuda_utils.h"       // Shared utilities (T, CHECK_CUDA, CudaTimer)
#include "starfm_cuda_core.h" // Include STARFM model definition
#include "estarfm_cuda_core.h" // Include ESTARFM model definition

namespace py = pybind11;
// using T defined in cuda_utils.h

// --- check_numpy_array function ---
// Ensures signature takes 4 arguments, including py::ssize_t for ndim
void check_numpy_array(const py::buffer_info& info, const std::string& name, py::ssize_t expected_ndim, const std::string& expected_dtype_char) {
    bool dtype_match = false;
    // Check dtype based on expected_dtype_char ("T", "uint8", "bool")
    if (expected_dtype_char == "T") { dtype_match = info.format == py::format_descriptor<T>::format(); }
    else if (expected_dtype_char == "uint8") { dtype_match = info.format == py::format_descriptor<unsigned char>::format(); }
    else if (expected_dtype_char == "bool") { dtype_match = (info.format == py::format_descriptor<bool>::format() || info.format == py::format_descriptor<unsigned char>::format()); } // Allow uint8 for bool masks

    if (!dtype_match) { throw std::runtime_error(name + " must be a NumPy array with dtype compatible with '" + expected_dtype_char + "'. Found format: " + info.format); }
    if (info.ndim != expected_ndim) { throw std::runtime_error(name + " must have " + std::to_string(expected_ndim) + " dimensions (got " + std::to_string(info.ndim) + ")."); }

    // Check contiguity
    py::ssize_t expected_stride = info.itemsize;
    bool is_c_contiguous = true;
    for (py::ssize_t i = info.ndim - 1; i >= 0; --i) {
        if (static_cast<py::ssize_t>(info.strides[i]) != expected_stride) { is_c_contiguous = false; break; }
        if (info.shape[i] == 0) { break; } // Allow zero-sized dimensions if strides match so far
        // Check for potential overflow before multiplication
        if (info.shape[i] > 0 && expected_stride > (std::numeric_limits<py::ssize_t>::max() / info.shape[i])) { is_c_contiguous = false; break; }
        expected_stride *= info.shape[i];
    }
    if (!is_c_contiguous) { throw std::runtime_error(name + " must be C-style contiguous. Try using np.ascontiguousarray()."); }
}
// --- End check_numpy_array ---


// --- Module Definition ---
PYBIND11_MODULE(cuSTF_backend, m) {
    m.doc() = "CUDA-accelerated STARFM and ESTARFM implementations";
    py::add_ostream_redirect(m, "ostream_redirect");

    // --- Bind StarFMModel ---
    py::class_<StarFMModel>(m, "StarFMModel_cpp")
        .def(py::init<int, T, int, T, T, const std::vector<int>&>(),
             py::arg("window_size") = 51,
             py::arg("im_nodata") = -99.0f,
             py::arg("number_class") = 5,
             py::arg("uncertainty_fine") = 0.03f,
             py::arg("uncertainty_coarse") = 0.03f,
             py::arg("block_dims") = std::vector<int>{16, 16, 1}) // 3D Block default
        .def("predict",
             [](StarFMModel &self,
                py::array_t<T, py::array::c_style | py::array::forcecast> c0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c1_py,
                py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask_py) // Single mask
             {
                 // Request buffer info for STARFM inputs
                 py::buffer_info c0_info = c0_py.request();
                 py::buffer_info f0_info = f0_py.request(); // <<< Declare f0_info
                 py::buffer_info c1_info = c1_py.request(); // <<< Declare c1_info
                 py::buffer_info mask_info = mask_py.request();

                 // Input Validation for STARFM (Calls have 4 args)
                 check_numpy_array(c0_info, "c0", 3, "T"); // <<< Call with 4 args
                 check_numpy_array(f0_info, "f0", 3, "T"); // <<< Call with 4 args
                 check_numpy_array(c1_info, "c1", 3, "T"); // <<< Call with 4 args
                 check_numpy_array(mask_info, "mask", 2, "uint8"); // <<< Call with 4 args

                 // Shape checking for STARFM
                 if (!(c0_info.shape[0] == f0_info.shape[0] && c0_info.shape[0] == c1_info.shape[0])) {
                    throw std::runtime_error("[STARFM] Input array channel counts (C) must match.");
                 }
                 if (!(c0_info.shape[1] == f0_info.shape[1] && c0_info.shape[1] == c1_info.shape[1] &&
                       c0_info.shape[1] == mask_info.shape[0])) {
                     throw std::runtime_error("[STARFM] Input array heights (H) and mask height must match.");
                 }
                 if (!(c0_info.shape[2] == f0_info.shape[2] && c0_info.shape[2] == c1_info.shape[2] &&
                       c0_info.shape[2] == mask_info.shape[1])) {
                    throw std::runtime_error("[STARFM] Input array widths (W) and mask width must match.");
                 }

                 py::ssize_t C = c0_info.shape[0]; py::ssize_t H = c0_info.shape[1]; py::ssize_t W = c0_info.shape[2];
                 // Cast dimensions safely
                 if (C < 0 || H < 0 || W < 0 || C > std::numeric_limits<int>::max() || H > std::numeric_limits<int>::max() || W > std::numeric_limits<int>::max()) { throw std::runtime_error("[STARFM] Input dimensions invalid."); }
                 int C_int = static_cast<int>(C); int H_int = static_cast<int>(H); int W_int = static_cast<int>(W);
                 // Get pointers
                 T* c0_ptr = static_cast<T*>(c0_info.ptr); T* f0_ptr = static_cast<T*>(f0_info.ptr); T* c1_ptr = static_cast<T*>(c1_info.ptr); unsigned char* mask_ptr = static_cast<unsigned char*>(mask_info.ptr);

                 // Call C++ predict
                 std::pair<std::vector<T>, std::map<std::string, float>> result_pair = self.predict(
                     c0_ptr, f0_ptr, c1_ptr, mask_ptr, C_int, H_int, W_int);

                 // Prepare result tuple
                 std::vector<T>& preds_vec = result_pair.first; std::map<std::string, float>& timings = result_pair.second;
                 py::array_t<T> preds_py = py::array_t<T>({C, H, W}, preds_vec.data());
                 return py::make_tuple(preds_py, timings);
             },
             py::arg("c0"), py::arg("f0"), py::arg("c1"), py::arg("mask"),
             "Run the STARFM prediction."
        )
        .def_property_readonly("window_size", &StarFMModel::get_window_size)
        .def_property_readonly("nodata", &StarFMModel::get_nodata)
        .def_property_readonly("block_dims", &StarFMModel::get_block_dims);


    // --- Bind ESTARFMModel ---
    py::class_<ESTARFMModel>(m, "ESTARFMModel_cpp")
        .def(py::init<int, T, int, T, T, int, const std::vector<int>&, const std::vector<T>&>(),
             py::arg("window_size") = 51,
             py::arg("im_nodata") = -99.0f,
             py::arg("number_class") = 4,
             py::arg("dn_min") = 0.0f,
             py::arg("dn_max") = 1.0f,
             py::arg("min_pixel_threshold") = 5,
             py::arg("block_dims") = std::vector<int>{16, 16}, // 2D Block default
             py::arg("f_table_data"))
        .def("predict",
             [](ESTARFMModel &self,
                py::array_t<T, py::array::c_style | py::array::forcecast> c0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c1_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f1_py, // <<< Declare f1_py
                py::array_t<T, py::array::c_style | py::array::forcecast> c2_py, // <<< Declare c2_py
                py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask_py)
             {
                 // Request buffer info for ESTARFM inputs
                 py::buffer_info c0_info = c0_py.request();
                 py::buffer_info f0_info = f0_py.request(); // <<< Declare f0_info
                 py::buffer_info c1_info = c1_py.request(); // <<< Declare c1_info
                 py::buffer_info f1_info = f1_py.request(); // <<< Declare f1_info
                 py::buffer_info c2_info = c2_py.request(); // <<< Declare c2_info
                 py::buffer_info mask_info = mask_py.request();

                 // Input Validation for ESTARFM (Calls have 4 args)
                 check_numpy_array(c0_info, "c0", 3, "T");
                 check_numpy_array(f0_info, "f0", 3, "T");
                 check_numpy_array(c1_info, "c1", 3, "T");
                 check_numpy_array(f1_info, "f1", 3, "T"); // <<< Validate f1_info
                 check_numpy_array(c2_info, "c2", 3, "T"); // <<< Validate c2_info
                 check_numpy_array(mask_info, "mask", 2, "uint8");

                 // Shape checking for ESTARFM
                 // Check Channels (C) across all 5 images
                 if (!(c0_info.shape[0] == f0_info.shape[0] && c0_info.shape[0] == c1_info.shape[0] &&
                       c0_info.shape[0] == f1_info.shape[0] && c0_info.shape[0] == c2_info.shape[0])) { // <<< Check all 5
                     throw std::runtime_error("[ESTARFM] Input image channel counts (C) must match.");
                 }
                 // Check Height (H) across all 5 images and mask
                 if (!(c0_info.shape[1] == f0_info.shape[1] && c0_info.shape[1] == c1_info.shape[1] &&
                       c0_info.shape[1] == f1_info.shape[1] && c0_info.shape[1] == c2_info.shape[1] && // <<< Check all 5
                       c0_info.shape[1] == mask_info.shape[0])) {
                      throw std::runtime_error("[ESTARFM] Input image heights (H) and mask height must match.");
                 }
                 // Check Width (W) across all 5 images and mask
                 if (!(c0_info.shape[2] == f0_info.shape[2] && c0_info.shape[2] == c1_info.shape[2] &&
                       c0_info.shape[2] == f1_info.shape[2] && c0_info.shape[2] == c2_info.shape[2] && // <<< Check all 5
                       c0_info.shape[2] == mask_info.shape[1])) {
                      throw std::runtime_error("[ESTARFM] Input image widths (W) and mask width must match.");
                 }

                 py::ssize_t C = c0_info.shape[0]; py::ssize_t H = c0_info.shape[1]; py::ssize_t W = c0_info.shape[2];
                 // Cast dimensions safely
                 if (C < 0 || H < 0 || W < 0 || C > std::numeric_limits<int>::max() || H > std::numeric_limits<int>::max() || W > std::numeric_limits<int>::max()) { throw std::runtime_error("[ESTARFM] Input dimensions invalid."); }
                 int C_int = static_cast<int>(C); int H_int = static_cast<int>(H); int W_int = static_cast<int>(W);
                 // Get pointers
                 T* c0_ptr = static_cast<T*>(c0_info.ptr); T* f0_ptr = static_cast<T*>(f0_info.ptr); T* c1_ptr = static_cast<T*>(c1_info.ptr); T* f1_ptr = static_cast<T*>(f1_info.ptr); T* c2_ptr = static_cast<T*>(c2_info.ptr); unsigned char* mask_ptr = static_cast<unsigned char*>(mask_info.ptr);

                 // Call C++ predict
                 std::pair<std::vector<T>, std::map<std::string, float>> result_pair = self.predict(
                     c0_ptr, f0_ptr, c1_ptr, f1_ptr, c2_ptr, mask_ptr, C_int, H_int, W_int);

                 // Prepare result tuple
                 std::vector<T>& preds_vec = result_pair.first; std::map<std::string, float>& timings = result_pair.second;
                 py::array_t<T> preds_py = py::array_t<T>({C, H, W}, preds_vec.data());
                 return py::make_tuple(preds_py, timings);
             },
             py::arg("c0"), py::arg("f0"), py::arg("c1"), py::arg("f1"), py::arg("c2"), py::arg("mask"),
             "Run the ESTARFM prediction."
             )
        .def_property_readonly("window_size", &ESTARFMModel::get_window_size)
        .def_property_readonly("nodata", &ESTARFMModel::get_nodata)
        .def_property_readonly("block_dims", &ESTARFMModel::get_block_dims);
} // End PYBIND11_MODULE