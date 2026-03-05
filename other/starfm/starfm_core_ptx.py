# starfm_core_runtime.py (或者你选择的文件名)
import numpy as np
import os
import cupy as cp # 导入 CuPy
from utils import Timer
import config as cfg

# --- 加载 CUDA C++ 源代码 ---
kernel_name = "starfm_prediction_kernel" # 必须与 .cu 文件中的 __global__ 函数名匹配
cu_file = "starfm_kernel.cu" # 指定源代码文件名
kernel_path = os.path.join(os.path.dirname(__file__), cu_file)

if not os.path.exists(kernel_path):
    raise FileNotFoundError(f"CUDA 源代码文件 '{cu_file}' 在 {os.path.dirname(__file__)} 未找到。")

print(f"从以下路径加载 CUDA C++ 源代码: {kernel_path}")
with open(kernel_path, 'r') as f:
    cuda_source_code = f.read() # 读取 .cu 文件内容

# --- 使用 RawModule 加载并编译源代码 ---
print(f"使用 RawModule 编译源代码并加载内核 '{kernel_name}'...")
# CuPy 会在第一次运行时调用 NVRTC 编译，并缓存结果
try:
    # backend='nvcc' 选项有时可以解决 NVRTC 的问题，但通常默认即可
    # options=('-arch=sm_XX',) 可以强制指定架构，但通常让 CuPy 自动检测更好
    ptx_module = cp.RawModule(code=cuda_source_code,
                              # options=('--use_fast_math',), # 可选：开启快速数学库
                              # backend='nvrtc', # 默认是 nvrtc
                              )
    # 从编译好的模块中获取内核函数
    cuda_kernel = ptx_module.get_function(kernel_name)
    print(f"成功编译并加载内核函数: {kernel_name}")
except cp.cuda.compiler.CompileException as e:
    print("CUDA 源代码编译失败!")
    print(e) # 打印详细的编译错误信息
    raise
except Exception as e:
    print(f"加载或编译 CUDA 模块时发生错误: {e}")
    raise

# --- 使用 CuPy 的启动器函数 (与之前 PTX 版本几乎相同) ---
def starfm_prediction_cuda_runtime_compile(Ma, sim_threshold, spat_dist_weights, original_shape, num_channels):
    """
    使用 CuPy 运行时编译并启动 STARFM CUDA 内核。

    Args:
        Ma (np.ndarray): 输入矩阵 (C, 4, H_pad, W_pad), C-连续.
        sim_threshold (np.ndarray): 各通道相似性阈值 (C,).
        spat_dist_weights (np.ndarray): 空间距离权重 (Win, Win).
        original_shape (tuple): 原始图像形状 (H, W).
        num_channels (int): 通道数.

    Returns:
        np.ndarray: 预测图像 (C, H, W).
    """
    H, W = original_shape
    C, _, H_pad, W_pad = Ma.shape # 获取所有维度

    # --- 1. 数据传输到 GPU (NumPy -> CuPy) ---
    with Timer("CUDA 数据传输 (NumPy -> CuPy)", indent=2):
        Ma_cp = cp.asarray(Ma)
        Sim_cp = cp.asarray(np.ascontiguousarray(sim_threshold, dtype=np.float32))
        SpatDist_cp = cp.asarray(np.ascontiguousarray(spat_dist_weights, dtype=np.float32))
        preds_cp = cp.zeros((num_channels, H, W), dtype=cfg.T_FLOAT)

    # --- 2. 配置 Grid 和 Block 维度 ---
    # 使用与 .cu 文件中 #define 值匹配的块维度
    threads_per_block = (8, 8, 1) # 必须与 .cu 文件中的 BLOCK_DIM_X/Y 匹配

    blocks_per_grid_x = (W + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (H + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid_z = num_channels
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y, blocks_per_grid_z)

    print(f"\tCUDA 启动配置 (运行时编译 via CuPy RawModule):") # 更新了信息
    print(f"\t\tGrid 维度: {blocks_per_grid}")
    print(f"\t\tBlock 维度: {threads_per_block}")

    # --- 3. 启动内核 ---
    # 参数与之前相同
    with Timer("CUDA 内核执行 (运行时编译 via CuPy RawModule)", indent=2): # 更新了计时器名称
         # 调用从 RawModule 获取的内核函数
         cuda_kernel(
             grid=blocks_per_grid,
             block=threads_per_block,
             args=(
                 Ma_cp,                      # const float* Ma
                 SpatDist_cp,                # const float* SpatDist
                 preds_cp,                   # float* d_preds
                 Sim_cp,                     # const float* sim
                 np.float32(cfg.IMG_NODATA), # const float nodata_val
                 np.float32(cfg.SPEC_UNCERTAINTY), # const float spec_uncertainty
                 np.float32(cfg.TEMP_UNCERTAINTY), # const float temp_uncertainty
                 np.int32(num_channels),     # const int C_total
                 np.int32(H),                # const int H
                 np.int32(W),                # const int W
                 np.int32(H_pad),            # const int H_pad
                 np.int32(W_pad)             # const int W_pad
             )
         )
         cp.cuda.stream.get_current_stream().synchronize()

    # --- 4. 结果传输回 CPU (CuPy -> NumPy) ---
    with Timer("CUDA 数据传输 (CuPy -> NumPy)", indent=2):
        preds = cp.asnumpy(preds_cp)

    # --- 5. 清理 GPU 内存 (可选) ---
    # del Ma_cp, Sim_cp, SpatDist_cp, preds_cp
    # cp.get_default_memory_pool().free_all_blocks()

    return preds