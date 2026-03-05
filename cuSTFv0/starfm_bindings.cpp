#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <limits>
#include "starfm_cuda_core.h"

namespace py = pybind11;

// Helper function to check NumPy array properties
// <<< Changed expected_ndim to py::ssize_t >>>
void check_numpy_array(const py::buffer_info& info, const std::string& name, py::ssize_t expected_ndim, const std::string& expected_dtype_char) {
    bool dtype_match = false;
    if (expected_dtype_char == "T") {
        dtype_match = info.format == py::format_descriptor<T>::format();
    } else if (expected_dtype_char == "uint8") {
        dtype_match = info.format == py::format_descriptor<unsigned char>::format();
    } else if (expected_dtype_char == "bool") {
         dtype_match = info.format == py::format_descriptor<bool>::format();
         if (!dtype_match) {
            dtype_match = info.format == py::format_descriptor<unsigned char>::format();
         }
    }

    if (!dtype_match) {
         throw std::runtime_error(name + " must be a NumPy array with dtype compatible with '" + expected_dtype_char + "'. Found format: " + info.format);
    }

    // <<< Use py::ssize_t for ndim comparison >>>
    if (info.ndim != expected_ndim) {
        throw std::runtime_error(name + " must have " + std::to_string(expected_ndim) + " dimensions (got " + std::to_string(info.ndim) + ").");
    }

    // Check for C-style contiguous memory layout
    py::ssize_t expected_stride = info.itemsize;
    bool is_c_contiguous = true;
    for (py::ssize_t i = info.ndim - 1; i >= 0; --i) { // Use py::ssize_t for loop var
        if (static_cast<py::ssize_t>(info.strides[i]) != expected_stride) {
            is_c_contiguous = false;
            break;
        }
         if (info.shape[i] == 0) {
             break;
         }
         if (info.shape[i] > 0 && expected_stride > (std::numeric_limits<py::ssize_t>::max() / info.shape[i])) {
             is_c_contiguous = false;
             break;
         }
        expected_stride *= info.shape[i];
    }

    if (!is_c_contiguous) {
        throw std::runtime_error(name + " must be C-style contiguous. Try using np.ascontiguousarray().");
    }
}


PYBIND11_MODULE(cuSTF_backend, m) {
    m.doc() = "CUDA-accelerated STARFM implementation";
    py::add_ostream_redirect(m, "ostream_redirect");

    py::class_<StarFMModel>(m, "StarFMModel_cpp")
        .def(py::init<int, T, int, T, T, const std::vector<int>&>(),
             py::arg("window_size") = 51,
             py::arg("im_nodata") = -99.0f,
             py::arg("number_class") = 5,
             py::arg("uncertainty_fine") = 0.03f,
             py::arg("uncertainty_coarse") = 0.03f,
             py::arg("block_dims") = std::vector<int>{16, 16, 1})
        .def("predict",
             [](StarFMModel &self,
                py::array_t<T, py::array::c_style | py::array::forcecast> c0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c1_py,
                py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask_py
               )
             {
                 py::buffer_info c0_info = c0_py.request();
                 py::buffer_info f0_info = f0_py.request();
                 py::buffer_info c1_info = c1_py.request();
                 py::buffer_info mask_info = mask_py.request();

                 // --- Input Validation ---
                 // <<< Calls now match the 4-argument definition >>>
                 check_numpy_array(c0_info, "c0", 3, "T");
                 check_numpy_array(f0_info, "f0", 3, "T");
                 check_numpy_array(c1_info, "c1", 3, "T");
                 check_numpy_array(mask_info, "mask", 2, "uint8");


                 // --- Shape Checks ---
                 // <<< Explicitly use indices [0], [1], [2] for clarity >>>
                 if (!(c0_info.shape[0] == f0_info.shape[0] && c0_info.shape[0] == c1_info.shape[0])) {
                     throw std::runtime_error("Input array channel counts (C) must match.");
                 }
                 // Compare Height (dimension 1 for images, 0 for mask)
                 if (!(c0_info.shape[1] == f0_info.shape[1] && c0_info.shape[1] == c1_info.shape[1] &&
                       c0_info.shape[1] == mask_info.shape[0])) {
                      throw std::runtime_error("Input array heights (H) and mask height must match.");
                 }
                 // Compare Width (dimension 2 for images, 1 for mask)
                  if (!(c0_info.shape[2] == f0_info.shape[2] && c0_info.shape[2] == c1_info.shape[2] &&
                       c0_info.shape[2] == mask_info.shape[1])) {
                      throw std::runtime_error("Input array widths (W) and mask width must match.");
                 }

                 // Use py::ssize_t for dimensions from buffer_info
                 py::ssize_t C = c0_info.shape[0];
                 py::ssize_t H = c0_info.shape[1];
                 py::ssize_t W = c0_info.shape[2];

                 // Cast dimensions safely for C++ function call (expects int)
                 if (C < 0 || H < 0 || W < 0 || C > std::numeric_limits<int>::max() || H > std::numeric_limits<int>::max() || W > std::numeric_limits<int>::max()) {
                    throw std::runtime_error("Input dimensions are too large or invalid for int conversion.");
                 }
                 int C_int = static_cast<int>(C);
                 int H_int = static_cast<int>(H);
                 int W_int = static_cast<int>(W);

                 T* c0_ptr = static_cast<T*>(c0_info.ptr);
                 T* f0_ptr = static_cast<T*>(f0_info.ptr);
                 T* c1_ptr = static_cast<T*>(c1_info.ptr);
                 unsigned char* mask_ptr = static_cast<unsigned char*>(mask_info.ptr);

                 // Call C++ Core Logic
                 std::pair<std::vector<T>, std::map<std::string, float>> result_pair = self.predict(
                     c0_ptr, f0_ptr, c1_ptr, mask_ptr, C_int, H_int, W_int);

                 // Prepare Python Output
                 std::vector<T>& preds_vec = result_pair.first;
                 std::map<std::string, float>& timings = result_pair.second;
                 py::array_t<T> preds_py = py::array_t<T>({C, H, W}, preds_vec.data()); // Use py::ssize_t C,H,W
                 return py::make_tuple(preds_py, timings);
             },
             py::arg("c0"), py::arg("f0"), py::arg("c1"), py::arg("mask"),
             R"(Run the STARFM prediction...)" // Docstring
             )
        .def_property_readonly("window_size", &StarFMModel::get_window_size)
        .def_property_readonly("nodata", &StarFMModel::get_nodata)
        .def_property_readonly("block_dims", &StarFMModel::get_block_dims)
        ;
}