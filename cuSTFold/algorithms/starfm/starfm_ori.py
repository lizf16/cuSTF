import os
import time
import numpy as np
import numba as nb
import numba.cuda

# Parameters
windowSize = 51
logWeight = True
im_nodata = -99
numberClass = 5
uncertaintyFineRes = 0.03
uncertaintyCoarseRes = 0.03

# Other global variables
CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"]
T = np.float32
mid_idx = windowSize // 2
specUncertainty = T(np.sqrt(uncertaintyFineRes ** 2 + uncertaintyCoarseRes ** 2))
tempUncertainty = T(np.sqrt(2 * uncertaintyCoarseRes ** 2))
image_shape = None
channels = None


class Timer:
    def __init__(self, name="Timer", start_comment=""):
        self.name = name
        self.start_comment = start_comment

    def __enter__(self):
        # 记录开始时间
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 计算并输出用时
        elapsed_time = time.time() - self.start_time
        print(f"{self.start_comment}{self.name} use time: {elapsed_time:.4f} seconds.")


# 实例化 Timer 类并通过 with 语句使用
def time_module(name="Timer", start_comment=""):
    return Timer(name, start_comment)


# Calculate the spectral distance
def spectral_distance(im0, im1):
    spec_diff = im0 - im1
    spec_dist = np.abs(spec_diff) + 1
    return spec_diff, spec_dist


# Calculate the spatial distance
def spatial_distance():
    coord = np.sqrt((np.mgrid[0:windowSize, 0:windowSize] - mid_idx) ** 2)
    sd = np.sqrt((coord[0] ** 2 + coord[1] ** 2))
    rel_spat_dist = sd / mid_idx + 1
    return rel_spat_dist


# 标准差是根据整景影像计算的，而不是在移动窗口计算的
# Define the threshold used in the dynamic classification process
def similarity_threshold(fine_image_t0):
    fine_image_t0 = np.where(fine_image_t0 < 0, np.nan, fine_image_t0)
    st_dev = np.nanstd(fine_image_t0, axis=(1, 2))
    sim_threshold = st_dev * 2 / numberClass
    # print('Similarity Threshold:', sim_threshold)
    return sim_threshold


@nb.cuda.jit(device=False, inline=True, cache=True)
def starfm_prediction_kernel_3D(Ma, SpatDist, d_preds, sim):
    row, col, c = nb.cuda.grid(3)

    if row < image_shape[0] and col < image_shape[1] and c < channels:
        Ma_window = Ma[c, :, row:row + windowSize, col:col + windowSize]
        sim_c = sim[c]

        if Ma_window[1, mid_idx, mid_idx] == 1 or Ma_window[2, mid_idx, mid_idx] == 1:
            tmp = Ma_window[0, mid_idx, mid_idx] + Ma_window[3, mid_idx, mid_idx]
            d_preds[c, row, col] = tmp if tmp > 0 else 0

        else:
            # 计算最大光谱和时间距离
            max_spec_dist = Ma_window[1, mid_idx, mid_idx] + specUncertainty
            max_temp_dist = Ma_window[2, mid_idx, mid_idx] + tempUncertainty

            # 核心计算部分
            mid_pixel = Ma_window[0, mid_idx, mid_idx]
            sum_reverse_weights = T(0)
            weighted_pred_window = T(0)

            for i in range(windowSize):
                for j in range(windowSize):
                    tmp0 = Ma_window[0, i, j] + Ma_window[3, i, j]
                    similar_pixel = (
                        (abs(Ma_window[0, i, j] - mid_pixel) <= sim_c) and
                        (Ma_window[1, i, j] < max_spec_dist) and
                        (Ma_window[2, i, j] < max_temp_dist) and
                        (tmp0 > 0)
                    )
                    if not similar_pixel:
                        continue

                    tmp1 = 1 / (Ma_window[1, i, j] * Ma_window[2, i, j] * SpatDist[i, j])
                    sum_reverse_weights += tmp1
                    tmp = tmp0 * tmp1
                    weighted_pred_window += tmp if tmp > 0 else 0

            if sum_reverse_weights == 0:
                d_preds[c, row, col] = 0
            else:
                d_preds[c, row, col] = weighted_pred_window / sum_reverse_weights


def starfm_prediction_cu_3D(Ma, sim_threshold):
    Ma_cuda = nb.cuda.to_device(Ma)
    Sim_cuda = nb.cuda.to_device(sim_threshold)

    # CUDA 配置
    threads_per_block = (32, 32, 1)  # 每个块 32x32x1 线程
    blocks_per_grid_x = (image_shape[0] + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (image_shape[1] + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid_z = channels
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y, blocks_per_grid_z)

    # 调用核函数，支持3D并行
    preds_cuda = nb.cuda.device_array((channels, *image_shape), dtype=T)
    starfm_prediction_kernel_3D[blocks_per_grid, threads_per_block](
        Ma_cuda, spat_dist_cu, preds_cuda, Sim_cuda)

    # 获取结果
    preds = preds_cuda.copy_to_host()
    return preds


def prepare_input(T0, T1, LR="M", HR="L"):
    c0_path = os.path.join(T0, f"{LR}.npy")
    c1_path = os.path.join(T1, f"{LR}.npy")
    f0_path = os.path.join(T0, f"{HR}.npy")

    # Read image
    with time_module("Load Data", "\t"):
        coarse_image_t0 = np.load(c0_path).astype(T)
        coarse_image_t1 = np.load(c1_path).astype(T)
        fine_image_t0 = np.load(f0_path).astype(T)

        mask0 = np.load(os.path.join(T0, "mask.npy")).astype(np.bool_)
        mask1 = np.load(os.path.join(T1, "mask.npy")).astype(np.bool_)
        mask = mask0 * mask1
        coarse_image_t0[:, mask] = im_nodata
        coarse_image_t1[:, mask] = im_nodata
        fine_image_t0[:, mask] = im_nodata

    global channels, image_shape
    channels = coarse_image_t0.shape[0]
    image_shape = coarse_image_t0.shape[1:]

    # Edge Pad With 0
    with time_module("Pad Data", "\t"):
        coarse_image_t0_pad = np.pad(
            coarse_image_t0, ((0, 0), (mid_idx, mid_idx), (mid_idx, mid_idx)),
            mode='constant', constant_values=im_nodata
        )
        coarse_image_t1_pad = np.pad(
            coarse_image_t1, ((0, 0), (mid_idx, mid_idx), (mid_idx, mid_idx)),
            mode='constant', constant_values=im_nodata
        )
        fine_image_t0_pad = np.pad(
            fine_image_t0, ((0, 0), (mid_idx, mid_idx), (mid_idx, mid_idx)),
            mode='constant', constant_values=im_nodata
        )

    # Distance
    with time_module("Spectral Distance", "\t"):
        _, spec_dist = spectral_distance(fine_image_t0_pad, coarse_image_t0_pad)
        temp_diff, temp_dist = spectral_distance(coarse_image_t1_pad, coarse_image_t0_pad)

    # combine matrix
    with time_module("Combine Matrix", "\t"):
        matrix = np.ascontiguousarray(np.stack(
            [fine_image_t0_pad, spec_dist, temp_dist, temp_diff], axis=1))

    # Similarity Threshold
    with time_module("Similarity Threshold", "\t"):
        sim_threshold = similarity_threshold(fine_image_t0).astype(T)

    return matrix, sim_threshold


def starfm_main():
    stime = time.time()
    LR = "M"
    HR = "L"

    Matrix, sim = prepare_input(t0_path, t1_path, LR, HR)

    with time_module("Process Data", "\t"):
        preds = starfm_prediction_cu_3D(Matrix, sim)

    if not os.path.exists(os.path.dirname(prediction_output_path)):
        os.makedirs(os.path.dirname(prediction_output_path))
    np.save(prediction_output_path, preds)

    etime = time.time()
    print(f"\tTotal Time: {(etime - stime):.4f} seconds!")


# Main Function
if __name__ == '__main__':
    spat_dist = spatial_distance().astype(T)
    spat_dist_cu = nb.cuda.to_device(spat_dist)

    # Path
    t0_path = f"test_data/20041126"
    t1_path = f"test_data/20041212"
    # 注意，这里的文件名是输出在前，输入在后
    prediction_output_path = 'starfm_preds_acc.npy'
    starfm_main()
