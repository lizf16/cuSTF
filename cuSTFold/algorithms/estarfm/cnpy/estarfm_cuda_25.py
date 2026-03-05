import numpy as np
import os
import time
import math
import tqdm
from scipy.stats import f as F
import numba as nb
from numba import cuda

# Hyperparameters
# set the half window size, if 25, the window size is 25*2+1=51 fine pixels
windowSize = 51
mid_idx = windowSize // 2
# set the estimated number of classes, please set a larger value if blending images with very few bands
numberClass = 4
min_pixel = 5
# set the range of DN value of the image
DN_min = 0.0
DN_max = 1.0
# set the value of background pixels.
im_nodata = -99
Algorithm = "ESTARFMori"
T = np.float32
preds_path = "preds_cuda"
# BasePath = "F:/DF_Datasets"
BasePath = "F:/DF_Datasets"
image_shape = None
channels = None
cx2 = None
MAX_NUM = 51 * 51
MAX_NUMx2 = 2 * MAX_NUM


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


class TotalTimer:
    def __init__(self, name="Timer"):
        self.name = name
        self.total_time = 0.0
        self.n = 0

    def __enter__(self):
        # 记录开始时间
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type=None, exc_val=None, exc_tb=None):
        # 计算并输出用时
        self.total_time += time.time() - self.start_time
        self.n += 1


def read_data(t1_path, t2_path, t3_path, LR="M", HR="L"):
    t1_lr = np.load(os.path.join(t1_path, f"{LR}.npy"))
    t1_hr = np.load(os.path.join(t1_path, f"{HR}.npy"))
    t2_lr = np.load(os.path.join(t2_path, f"{LR}.npy"))
    t2_hr = np.load(os.path.join(t2_path, f"{HR}.npy"))
    t3_lr = np.load(os.path.join(t3_path, f"{LR}.npy"))

    mask1 = np.load(os.path.join(t1_path, "mask.npy")).astype(np.bool_)
    mask2 = np.load(os.path.join(t2_path, "mask.npy")).astype(np.bool_)
    mask3 = np.load(os.path.join(t3_path, "mask.npy")).astype(np.bool_)
    mask = ~(mask1 * mask2 * mask3)

    matrix = np.ascontiguousarray(np.stack(
        [t3_lr, t1_lr, t2_lr, t1_hr, t2_hr], axis=0))
    matrix[:, :, mask] = im_nodata
    # matrix: (5, C, H, W) -> (5, C, H+2*mid_idx, W+2*mid_idx)
    matrix = np.pad(matrix, ((0, 0), (0, 0), (mid_idx, mid_idx), (mid_idx, mid_idx)),
                     mode='constant', constant_values=im_nodata
    ).astype(T)

    mask_pad = np.pad(mask, mid_idx, mode='constant', constant_values=True)

    global image_shape, channels, cx2
    channels = matrix.shape[1]
    cx2 = 2 * channels
    image_shape = mask.shape

    return matrix, ~mask_pad


def similarity_threshold(f_img):
    f_img = np.where(f_img < 0, np.nan, f_img)
    st_dev = np.nanstd(f_img, axis=(1, 2))
    sim_threshold = st_dev * 2 / numberClass
    # print('Similarity Threshold:', sim_threshold)
    return sim_threshold


def spatial_distance():
    coord = np.sqrt((np.mgrid[0:windowSize, 0:windowSize] - mid_idx) ** 2)
    sd = np.sqrt((coord[0] ** 2 + coord[1] ** 2))
    rel_spat_dist = sd / mid_idx + 1
    return rel_spat_dist.astype(T)


@nb.cuda.jit(device=True, inline=True, cache=True)
def regress_cu2_device(ma_win, mask_win, num_similar_pixels, chan, f_table, window_size):
    """
    Performs regression and F-test based on original ESTARFM script logic.
    根据原始 ESTARFM 脚本逻辑执行回归和 F 检验。

    Args:
        ma_win: Windowed data slice (5, C, Win, Win) from the input matrix. 输入矩阵的窗口数据切片。
        mask_win: Boolean mask for similar pixels in the window (Win, Win). 窗口中相似像素的布尔掩码。
        num_similar_pixels (int): Number of similar pixels found (num). 找到的相似像素数量。
        chan (int): Current channel index (c). 当前通道索引。
        f_table (array): Precomputed F-table on GPU. GPU 上的预计算 F 表。
        window_size (int): Full window dimension (e.g., 51). 完整窗口维度。
        num_channels_x2 (int): 2 * number of channels (cx2). 2 * 通道数。

    Returns:
        float: Regression coefficient (Beta_1) if test passes, otherwise 1.0. 如果检验通过则返回回归系数 (Beta_1)，否则返回 1.0。
    """
    n2 = 2 * num_similar_pixels # Total number of points (pairs)

    # Calculate sums using only *similar* pixels
    sum_X = T(0)
    sum_Y = T(0)
    sum_XY = T(0)
    sum_X2 = T(0)
    sum_Y2 = T(0)

    for i in range(window_size):
        for j in range(window_size):
            if mask_win[i, j]: # Only use pixels marked as similar
                # Indices based on original matrix layout:
                # 0: C_t2 (coarse @ pred time t3 in original script) -> Not used in regression
                # 1: C_t0 (coarse @ ref time t1 in original script) -> X1
                # 2: C_t1 (coarse @ ref time t2 in original script) -> X2
                # 3: F_t0 (fine @ ref time t1 in original script)   -> Y1
                # 4: F_t1 (fine @ ref time t2 in original script)   -> Y2
                x1 = ma_win[1, chan, i, j] # C_t0
                x2 = ma_win[2, chan, i, j] # C_t1
                y1 = ma_win[3, chan, i, j] # F_t0
                y2 = ma_win[4, chan, i, j] # F_t1

                sum_X += (x1 + x2)
                sum_Y += (y1 + y2)
                sum_XY += (x1 * y1 + x2 * y2)
                sum_X2 += (x1 * x1 + x2 * x2)
                sum_Y2 += (y1 * y1 + y2 * y2)

    # Calculate means
    X_mean = sum_X / n2
    Y_mean = sum_Y / n2

    # Calculate regression coefficient (Beta_1)
    numerator = sum_XY - n2 * X_mean * Y_mean
    denominator = sum_X2 - n2 * X_mean * X_mean
    if denominator == 0.0:
        Beta_1 = T(0)
    else:
        Beta_1 = numerator / denominator

    # Check Beta_1 range condition
    if not (T(0) < Beta_1 <= T(5)):
        return T(1)

    # Calculate Beta_0
    Beta_0 = Y_mean - Beta_1 * X_mean

    # Calculate SSE and SSR using sums
    sigma_Y_hat_pow2 = Beta_1 * Beta_1 * sum_X2 + 2 * Beta_0 * Beta_1 * sum_X + n2 * Beta_0 * Beta_0
    SSE = sum_Y2 - 2 * Beta_1 * sum_XY - 2 * Beta_0 * sum_Y + sigma_Y_hat_pow2
    SSE = max(T(0.0), SSE) # Ensure non-negative
    if SSE == T(0):
        return T(1) # No variation in data, return default

    # F-test calculation
    df_model = 1
    df_resid = n2 - 2

    SSR = sigma_Y_hat_pow2 - 2 * Beta_0 * sum_Y - 2 * Beta_1 * Y_mean * sum_X + n2 * Y_mean * Y_mean
    F_value = (SSR * df_resid) / (SSE * df_model)
    if F_value >= f_table[n2]:
        return Beta_1
    else:
        return T(1) # Return default


@nb.cuda.jit(fastmath=False)
def estarfm_prediction_kernel(
    matrix, mask_pad_valid, sim_thresh, spat_dist, dF_Table, d_preds,
    H, W, C, window_size, mid_idx, num_channels_x2, min_pixel_threshold
):
    row, col = nb.cuda.grid(2)
    if row < H and col < W:
        if not mask_pad_valid[row + mid_idx, col + mid_idx]:
            return

        # part 1
        m_win = matrix[:, :, row : row + window_size, col : col + window_size]
        d1 = nb.cuda.local.array(channels, dtype=T)
        d1.fill(0)
        d2 = nb.cuda.local.array(channels, dtype=T)
        d2.fill(0)
        T1 = nb.cuda.local.array(channels, dtype=T)
        T2 = nb.cuda.local.array(channels, dtype=T)
        f1_pixel = m_win[3, :, mid_idx, mid_idx]
        f2_pixel = m_win[4, :, mid_idx, mid_idx]

        num_similar_pixels = 0
        n_valid_neighbors = 0
        mask_win_similar = nb.cuda.local.array((windowSize, windowSize), dtype=nb.bool_)

        for i in range(window_size):
            for j in range(window_size):
                is_valid = mask_pad_valid[row + i, col + j]
                is_similar = True
                if is_valid:
                    n_valid_neighbors += 1
                    for c_ in range(C):
                        d1[c_] += m_win[0, c_, i, j] - m_win[1, c_, i, j]
                        d2[c_] += m_win[0, c_, i, j] - m_win[2, c_, i, j]
                    for c_ in range(C):
                        # f1_neighbor = m_win[3, c_, i, j]; f2_neighbor = m_win[4, c_, i, j]
                        sim_ok_t0 = abs(m_win[3, c_, i, j] - f1_pixel[c_]) <= sim_thresh[0, c_]
                        sim_ok_t2 = abs(m_win[4, c_, i, j] - f2_pixel[c_]) <= sim_thresh[1, c_]
                        if not (sim_ok_t0 and sim_ok_t2):
                            is_similar = False
                            break
                is_valid_and_similar = is_valid and is_similar
                mask_win_similar[i, j] = is_valid_and_similar
                if is_valid_and_similar:
                    num_similar_pixels += 1

        for c_ in range(C):
            d1_abs = abs(d1[c_])
            d2_abs = abs(d2[c_])
            d_abs_sum = d1_abs + d2_abs
            if d_abs_sum != 0:
                T1[c_] = d2_abs / d_abs_sum
                T2[c_] = d1_abs / d_abs_sum
            else:
                T1[c_] = 0.5
                T2[c_] = 0.5
        # part 1 end

        if num_similar_pixels >= min_pixel_threshold:
            # part 2
            sum_weight = T(0.0)
            coarse_change = nb.cuda.local.array(channels, dtype=T)
            f_planA = nb.cuda.local.array(channels, dtype=T)
            f_planB = nb.cuda.local.array(channels, dtype=T)
            coarse_change.fill(0)
            f_planA.fill(0)
            f_planB.fill(0)

            for i in range(window_size):
                for j in range(window_size):
                    if mask_win_similar[i, j]:
                        x_sum = T(0)
                        y_sum = T(0)
                        tmp_sum = T(0)
                        for c_ in range(C):
                            x_sum += m_win[1, c_, i, j] + m_win[2, c_, i, j]
                            y_sum += m_win[3, c_, i, j] + m_win[4, c_, i, j]
                            tmp_sum += m_win[1, c_, i, j] * m_win[3, c_, i, j]
                            tmp_sum += m_win[2, c_, i, j] * m_win[4, c_, i, j]
                            coarse_change[c_] += (m_win[1, c_, i, j] - m_win[2, c_, i, j])
                        x_mean = x_sum / num_channels_x2
                        y_mean = y_sum / num_channels_x2
                        tmp_sum = tmp_sum - num_channels_x2 * x_mean * y_mean

                        x_sum = T(0)
                        y_sum = T(0)
                        for c_ in range(C):
                            x_sum += (m_win[1, c_, i, j] - x_mean) ** 2
                            x_sum += (m_win[2, c_, i, j] - x_mean) ** 2
                            y_sum += (m_win[3, c_, i, j] - y_mean) ** 2
                            y_sum += (m_win[4, c_, i, j] - y_mean) ** 2
                        tmp = 1 - tmp_sum / T(math.sqrt(x_sum * y_sum))
                        tmp_w = 1 / (tmp * spat_dist[i, j])
                        sum_weight += tmp_w

                        for c_ in range(C):
                            f_planA[c_] += (T1[c_] * (m_win[0, c_, i, j] - m_win[1, c_, i, j]) +
                                           T2[c_] * (m_win[0, c_, i, j] - m_win[2, c_, i, j])) * tmp_w
                            f_planB[c_] += (T1[c_] * m_win[3, c_, i, j] + T2[c_] * m_win[4, c_, i, j]) * tmp_w
            # part 2 end

            for c_ in range(C):
                # part 3: Compute V
                if abs(coarse_change[c_]) < 0.02 * num_similar_pixels:
                    V_cand = T(1)
                else:
                    # Use mask_win_valid (all valid pixels) for regression
                    V_cand = regress_cu2_device(m_win, mask_win_similar, n_valid_neighbors, c_, dF_Table, window_size)
                # part 3 end
                # part 4: compute the temporal weight
                tmp = f_planA[c_] * V_cand / sum_weight + f1_pixel[c_] * T1[c_] + f2_pixel[c_] * T2[c_]
                # revise the abnormal prediction
                if tmp < 0 or tmp > 1:
                    d_preds[c_, row, col] = f_planB[c_] / sum_weight
                else:
                    d_preds[c_, row, col] = tmp

        else:
            # part 5: for the case of no enough similar pixel selected
            for c_ in range(C):
                tmp = T1[c_] * (f1_pixel[c_] + d1[c_] / n_valid_neighbors) + T2[c_] * (f2_pixel[c_] + d2[c_] / n_valid_neighbors)
                if tmp < 0 or tmp > 1:
                    d_preds[c_, row, col] = T1[c_] * f1_pixel[c_] + T2[c_] * f2_pixel[c_]
                else:
                    d_preds[c_, row, col] = tmp
            # part 5 end


def estarfm_prediction_cu(matrix, mask_pad, sim):
    preds = np.zeros((channels, *image_shape), dtype=T)
    spat_dist = spatial_distance()

    ma_cuda = nb.cuda.to_device(matrix)
    sim_cuda = nb.cuda.to_device(sim)
    sp_cuda = nb.cuda.to_device(spat_dist)
    mask_cuda = nb.cuda.to_device(mask_pad)
    preds_cuda = nb.cuda.to_device(preds)

    threadsperblock = (16, 16)
    blockspergrid_x = (image_shape[0] + threadsperblock[0] - 1) // threadsperblock[0]
    blockspergrid_y = (image_shape[1] + threadsperblock[1] - 1) // threadsperblock[1]
    blockspergrid = (blockspergrid_x, blockspergrid_y)
    estarfm_prediction_kernel[blockspergrid, threadsperblock](ma_cuda, mask_cuda, sim_cuda, sp_cuda,F_Table_cuda, preds_cuda,
                                                              image_shape[0], image_shape[1], channels, windowSize, mid_idx, cx2, min_pixel)

    preds = preds_cuda.copy_to_host()
    return preds


def estarfm_main_cuda(t1_path, t2_path, t3_path, LR="M", HR="L"):
    # matrix: (c0, c1, c2, f1, f2) × channels × nl × ns
    with Timer("Read Data", "\t"):
        matrix, mask_pad = read_data(t1_path, t2_path, t3_path, LR, HR)

    # compute the threshold of similar pixel seeking
    with Timer("Compute Threshold and Distance", "\t"):
        sim1 = similarity_threshold(matrix[3])
        sim2 = similarity_threshold(matrix[4])
        sim = np.stack([sim1, sim2], axis=0)

    st = time.time()
    preds = estarfm_prediction_cu(matrix, mask_pad, sim)
    print(f"\tCore calculation use time: {time.time() - st:.4f} seconds.")
    np.save(prediction_output_path, preds)


if __name__ == '__main__':
    t1_path = f"test_data/npy/20041126"
    t2_path = f"test_data/npy/20041228"
    t3_path = f"test_data/npy/20041212"
    F_Table = np.load("F_table_estarfm_51.npy")
    F_Table_cuda = nb.cuda.to_device(F_Table)
    prediction_output_path = f"test_data/preds.npy"
    estarfm_main_cuda(t1_path, t2_path, t3_path, LR="M", HR="L")
