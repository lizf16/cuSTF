// bindings.cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <limits>

#include "cuda_utils.h" // Shared utilities
#include "starfm_cuda_core.h" // Include STARFM model definition
#include "estarfm_cuda_core.h" // Include ESTARFM model definition

namespace py = pybind11;
// using T defined in cuda_utils.h

// --- check_numpy_array function ---
// (Use the version from the last successful build)
void check_numpy_array(const py::buffer_info& info, const std::string& name, py::ssize_t expected_ndim, const std::string& expected_dtype_char) { /* ... */ }

// --- Module Definition ---
PYBIND11_MODULE(cuSTF_backend, m) {
    m.doc() = "CUDA-accelerated STARFM and ESTARFM implementations";
    py::add_ostream_redirect(m, "ostream_redirect");

    // --- Bind StarFMModel ---
    py::class_<StarFMModel>(m, "StarFMModel_cpp") // Exposed name
        .def(py::init<int, T, int, T, T, const std::vector<int>&>(), // Constructor
             py::arg("window_size") = 51,
             py::arg("im_nodata") = -99.0f,
             py::arg("number_class") = 5,
             py::arg("uncertainty_fine") = 0.03f,
             py::arg("uncertainty_coarse") = 0.03f,
             py::arg("block_dims") = std::vector<int>{16, 16, 1}) // Default 3D block
        .def("predict",
             [](StarFMModel &self, // Lambda function for predict
                py::array_t<T, py::array::c_style | py::array::forcecast> c0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c1_py,
                py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask_py) // Single mask
             {
                 // ... (Validation using check_numpy_array for c0, f0, c1, mask) ...
                 py::buffer_info c0_info = c0_py.request(); /* ... get all infos ... */ py::buffer_info mask_info = mask_py.request();
                 check_numpy_array(c0_info, "c0", 3, "T"); /* ... check all ... */ check_numpy_array(mask_info, "mask", 2, "uint8");
                 // ... (Shape checking) ...
                 // ... (Dimension casting C_int, H_int, W_int) ...
                 // ... (Get pointers c0_ptr, f0_ptr, c1_ptr, mask_ptr) ...
                 T* c0_ptr = static_cast<T*>(c0_info.ptr); T* f0_ptr = static_cast<T*>(f0_info.ptr); T* c1_ptr = static_cast<T*>(c1_info.ptr); unsigned char* mask_ptr = static_cast<unsigned char*>(mask_info.ptr);
                 int C_int = /*...*/; int H_int = /*...*/; int W_int = /*...*/; // Get/cast dimensions

                 // Call C++ predict
                 std::pair<std::vector<T>, std::map<std::string, float>> result_pair = self.predict(
                     c0_ptr, f0_ptr, c1_ptr, mask_ptr, C_int, H_int, W_int);

                 // ... (Prepare result tuple) ...
                  py::ssize_t C = c0_info.shape[0]; py::ssize_t H = c0_info.shape[1]; py::ssize_t W = c0_info.shape[2];
                  std::vector<T>& preds_vec = result_pair.first; std::map<std::string, float>& timings = result_pair.second;
                  py::array_t<T> preds_py = py::array_t<T>({C, H, W}, preds_vec.data());
                  return py::make_tuple(preds_py, timings);
             },
             py::arg("c0"), py::arg("f0"), py::arg("c1"), py::arg("mask"), // Args
             "Run the STARFM prediction." // Docstring
        )
        // Properties
        .def_property_readonly("window_size", &StarFMModel::get_window_size)
        .def_property_readonly("nodata", &StarFMModel::get_nodata)
        .def_property_readonly("block_dims", &StarFMModel::get_block_dims);


    // --- Bind ESTARFMModel ---
    py::class_<ESTARFMModel>(m, "ESTARFMModel_cpp") // Exposed name
        .def(py::init<int, T, int, T, T, int, const std::vector<int>&, const std::vector<T>&>(), // Constructor
             py::arg("window_size") = 51,
             py::arg("im_nodata") = -99.0f,
             py::arg("number_class") = 4,
             py::arg("dn_min") = 0.0f,
             py::arg("dn_max") = 1.0f,
             py::arg("min_pixel_threshold") = 5,
             py::arg("block_dims") = std::vector<int>{16, 16}, // Default 2D block
             py::arg("f_table_data")) // F-Table is mandatory
        .def("predict",
             [](ESTARFMModel &self, // Lambda for predict
                py::array_t<T, py::array::c_style | py::array::forcecast> c0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f0_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c1_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> f1_py,
                py::array_t<T, py::array::c_style | py::array::forcecast> c2_py,
                py::array_t<unsigned char, py::array::c_style | py::array::forcecast> mask_py) // Single mask
             {
                 // ... (Validation using check_numpy_array for c0,f0,c1,f1,c2, mask) ...
                  py::buffer_info c0_info = c0_py.request(); /*...*/ py::buffer_info mask_info = mask_py.request();
                  check_numpy_array(c0_info, "c0", 3, "T"); /*...*/ check_numpy_array(mask_info, "mask", 2, "uint8");
                 // ... (Shape checking) ...
                 // ... (Dimension casting C_int, H_int, W_int) ...
                 // ... (Get pointers c0..c2_ptr, f0..f1_ptr, mask_ptr) ...
                  T* c0_ptr = static_cast<T*>(c0_info.ptr); T* f0_ptr = static_cast<T*>(f0_info.ptr); T* c1_ptr = static_cast<T*>(c1_info.ptr); T* f1_ptr = static_cast<T*>(f1_info.ptr); T* c2_ptr = static_cast<T*>(c2_info.ptr); unsigned char* mask_ptr = static_cast<unsigned char*>(mask_info.ptr);
                  int C_int = /*...*/; int H_int = /*...*/; int W_int = /*...*/; // Get/cast dimensions

                 // Call C++ predict
                 std::pair<std::vector<T>, std::map<std::string, float>> result_pair = self.predict(
                     c0_ptr, f0_ptr, c1_ptr, f1_ptr, c2_ptr, mask_ptr, C_int, H_int, W_int);

                 // ... (Prepare result tuple) ...
                 py::ssize_t C = c0_info.shape[0]; py::ssize_t H = c0_info.shape[1]; py::ssize_t W = c0_info.shape[2];
                 std::vector<T>& preds_vec = result_pair.first; std::map<std::string, float>& timings = result_pair.second;
                 py::array_t<T> preds_py = py::array_t<T>({C, H, W}, preds_vec.data());
                 return py::make_tuple(preds_py, timings);
             },
             py::arg("c0"), py::arg("f0"), py::arg("c1"), py::arg("f1"), py::arg("c2"), py::arg("mask"), // Args
             "Run the ESTARFM prediction." // Docstring
             )
        // Properties
        .def_property_readonly("window_size", &ESTARFMModel::get_window_size)
        .def_property_readonly("nodata", &ESTARFMModel::get_nodata)
        .def_property_readonly("block_dims", &ESTARFMModel::get_block_dims); // Expose block dims
}