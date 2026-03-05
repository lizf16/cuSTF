import warnings
import os

from sklearn.linear_model import LinearRegression
from skimage.transform import resize
from tqdm import tqdm

from skimage.transform import downscale_local_mean
import time

warnings.filterwarnings('ignore', category=DeprecationWarning)
import numba as nb
import rasterio
from rasterio.windows import Window
import numpy as np


def clip_raster(dataset, row_start, row_stop, col_start, col_stop):
    window = Window.from_slices((row_start, row_stop), (col_start, col_stop))
    transform = dataset.window_transform(window)
    clipped_raster = dataset.read(window=window)
    clipped_raster = np.transpose(clipped_raster, (1, 2, 0))
    clipped_profile = dataset.profile
    clipped_profile.update({'width': col_stop - col_start,
                            'height': row_stop - row_start,
                            'transform': transform})

    return clipped_raster, clipped_profile


def color_composite(image, bands_idx):
    image = np.stack([image[:, :, i] for i in bands_idx], axis=2)
    return image


def color_composite_ma(image, bands_idx):
    image = np.ma.stack([image[:, :, i] for i in bands_idx], axis=2)
    return image


def linear_pct_stretch(img, pct=2, max_out=1, min_out=0):
    def gray_process(gray):
        truncated_down = np.percentile(gray, pct)
        truncated_up = np.percentile(gray, 100 - pct)
        gray = (gray - truncated_down) / (truncated_up - truncated_down) * (max_out - min_out) + min_out
        gray[gray < min_out] = min_out
        gray[gray > max_out] = max_out
        return gray

    bands = []
    for band_idx in range(img.shape[2]):
        band = img[:, :, band_idx]
        band_strch = gray_process(band)
        bands.append(band_strch)
    img_pct_strch = np.stack(bands, axis=2)
    return img_pct_strch


def linear_pct_stretch_ma(img, pct=2, max_out=1, min_out=0):
    def gray_process(gray):
        truncated_down = np.percentile(gray, pct)
        truncated_up = np.percentile(gray, 100 - pct)
        gray = (gray - truncated_down) / (truncated_up - truncated_down) * (max_out - min_out) + min_out
        gray[gray < min_out] = min_out
        gray[gray > max_out] = max_out
        return gray

    out = img.copy()
    for band_idx in range(img.shape[2]):
        band = img.data[:, :, band_idx]
        mask = img.mask[:, :, band_idx]
        band_strch = gray_process(band[~mask])
        out.data[:, :, band_idx][~mask] = band_strch
    return out


class Fit_FC:
    def __init__(self, F_t1, C_t1, C_t2, RM_win_size=3, scale_factor=16, similar_win_size=17, similar_num=20):
        self.F_t1 = F_t1.astype(np.float32)
        self.C_t1 = C_t1.astype(np.float32)
        self.C_t2 = C_t2.astype(np.float32)
        self.RM_win_size = RM_win_size
        self.scale_factor = scale_factor
        self.similar_win_size = similar_win_size
        self.similar_num = similar_num

    def regression_model_fitting(self, band_idx):
        C_t1_band = self.C_t1[:, :, band_idx]
        C_t2_band = self.C_t2[:, :, band_idx]

        C_t1_band_pad = np.pad(C_t1_band,
                               pad_width=((self.RM_win_size // 2, self.RM_win_size // 2),
                                          (self.RM_win_size // 2, self.RM_win_size // 2)),
                               mode="reflect")
        C_t2_band_pad = np.pad(C_t2_band,
                               pad_width=((self.RM_win_size // 2, self.RM_win_size // 2),
                                          (self.RM_win_size // 2, self.RM_win_size // 2)),
                               mode="reflect")

        a = np.empty(shape=(self.C_t1.shape[0], self.C_t1.shape[1]), dtype=np.float32)
        b = np.empty(shape=(self.C_t1.shape[0], self.C_t1.shape[1]), dtype=np.float32)

        for row_idx in range(self.C_t1.shape[0]):
            for col_idx in range(self.C_t1.shape[1]):
                C_t1_win = C_t1_band_pad[row_idx:row_idx + self.RM_win_size,
                           col_idx:col_idx + self.RM_win_size]
                C_t2_win = C_t2_band_pad[row_idx:row_idx + self.RM_win_size,
                           col_idx:col_idx + self.RM_win_size]
                reg = LinearRegression().fit(C_t1_win.flatten().reshape(-1, 1), C_t2_win.flatten().reshape(-1, 1))

                a[row_idx, col_idx] = reg.coef_
                b[row_idx, col_idx] = reg.intercept_

        C_t2_RM_pred = C_t1_band * a + b
        r = C_t2_band - C_t2_RM_pred

        return a, b, r

    def calculate_distances(self):
        rows = np.linspace(start=0, stop=self.similar_win_size - 1, num=self.similar_win_size)
        cols = np.linspace(start=0, stop=self.similar_win_size - 1, num=self.similar_win_size)
        xx, yy = np.meshgrid(rows, cols, indexing='ij')

        central_row = self.similar_win_size // 2
        central_col = self.similar_win_size // 2
        distances = np.sqrt(np.square(xx - central_row) + np.square(yy - central_col))

        return distances

    def select_similar_pixels(self):
        F_t1_pad = np.pad(self.F_t1,
                          pad_width=((self.similar_win_size // 2, self.similar_win_size // 2),
                                     (self.similar_win_size // 2, self.similar_win_size // 2),
                                     (0, 0)),
                          mode="reflect")
        F_t1_similar_weights = np.empty(shape=(self.F_t1.shape[0], self.F_t1.shape[1], self.similar_num),
                                        dtype=np.float32)
        F_t1_similar_indices = np.empty(shape=(self.F_t1.shape[0], self.F_t1.shape[1], self.similar_num),
                                        dtype=np.uint32)

        distances = self.calculate_distances().flatten()
        for row_idx in tqdm(range(self.F_t1.shape[0]), desc='select_similar_pixels'):
            for col_idx in range(self.F_t1.shape[1]):
                central_pixel_vals = self.F_t1[row_idx, col_idx, :]
                neighbor_pixel_vals = F_t1_pad[row_idx:row_idx + self.similar_win_size,
                                      col_idx:col_idx + self.similar_win_size, :]
                D = np.mean(np.abs(neighbor_pixel_vals - central_pixel_vals), axis=2).flatten()
                similar_indices = np.argsort(D)[:self.similar_num]

                similar_distances = 1 + distances[similar_indices] / (self.similar_win_size // 2)
                similar_weights = (1 / similar_distances) / np.sum(1 / similar_distances)

                F_t1_similar_indices[row_idx, col_idx, :] = similar_indices
                F_t1_similar_weights[row_idx, col_idx, :] = similar_weights

        return F_t1_similar_indices, F_t1_similar_weights

    def spatial_filtering(self, F_t2_RM_pred, F_t1_similar_indices, F_t1_similar_weights):
        F_t2_RM_pred_pad = np.pad(F_t2_RM_pred,
                                  pad_width=((self.similar_win_size // 2, self.similar_win_size // 2),
                                             (self.similar_win_size // 2, self.similar_win_size // 2)),
                                  mode="reflect")
        SF_pred = np.empty(shape=(self.F_t1.shape[0], self.F_t1.shape[1]), dtype=np.float32)

        for row_idx in range(self.F_t1.shape[0]):
            for col_idx in range(self.F_t1.shape[1]):
                neighbor_pixel_RM_pred = F_t2_RM_pred_pad[row_idx:row_idx + self.similar_win_size,
                                         col_idx:col_idx + self.similar_win_size]

                similar_indices = F_t1_similar_indices[row_idx, col_idx, :]
                similar_weights = F_t1_similar_weights[row_idx, col_idx, :]

                similar_RM_pred = neighbor_pixel_RM_pred.flatten()[similar_indices]
                SF_pred[row_idx, col_idx] = np.sum(similar_weights * similar_RM_pred)

        return SF_pred

    def residual_compensation(self, F_t2_SF_pred, residuals, F_t1_similar_indices, F_t1_similar_weights):
        residuals_pad = np.pad(residuals,
                               pad_width=((self.similar_win_size // 2, self.similar_win_size // 2),
                                          (self.similar_win_size // 2, self.similar_win_size // 2)),
                               mode="reflect")
        Fit_FC_pred = F_t2_SF_pred.copy()

        pred_residuals = np.empty(shape=(self.F_t1.shape[0], self.F_t1.shape[1]), dtype=np.float32)

        for row_idx in range(residuals.shape[0]):
            for col_idx in range(residuals.shape[1]):
                neighbor_pixel_residuals = residuals_pad[row_idx:row_idx + self.similar_win_size,
                                           col_idx:col_idx + self.similar_win_size]
                similar_indices = F_t1_similar_indices[row_idx, col_idx, :]
                similar_residuals = neighbor_pixel_residuals.flatten()[similar_indices]
                similar_weights = F_t1_similar_weights[row_idx, col_idx, :]
                residual = np.sum(similar_residuals * similar_weights)

                pred_residuals[row_idx, col_idx] = residual

                Fit_FC_pred[row_idx, col_idx] += residual

        return Fit_FC_pred, pred_residuals

    def fit_fc(self):
        RM_pred = np.empty(shape=self.F_t1.shape, dtype=np.float32)
        SF_pred = np.empty(shape=self.F_t1.shape, dtype=np.float32)
        Fit_FC_pred = np.empty(shape=self.F_t1.shape, dtype=np.float32)

        similar_indices, similar_weights = self.select_similar_pixels()
        print("Selected similar pixels!")

        for band_idx in nb.prange(self.F_t1.shape[2]):
            a, b, r = self.regression_model_fitting(band_idx)
            a = resize(a, output_shape=(self.F_t1.shape[0], self.F_t1.shape[1]), order=0)
            b = resize(b, output_shape=(self.F_t1.shape[0], self.F_t1.shape[1]), order=0)
            r = resize(r, output_shape=(self.F_t1.shape[0], self.F_t1.shape[1]), order=3)
            band_RM_pred = self.F_t1[:, :, band_idx] * a + b
            print(f"Finished RM prediction of band {band_idx}!")

            band_SF_pred = self.spatial_filtering(band_RM_pred, similar_indices, similar_weights)
            # print(f"Finished spatial filtering of band {band_idx}!")

            band_Fit_FC_pred, pred_residuals = self.residual_compensation(band_SF_pred, r, similar_indices,
                                                                          similar_weights)
            # print(f"Finished final prediction of band {band_idx}!")

            RM_pred[:, :, band_idx] = band_RM_pred
            SF_pred[:, :, band_idx] = band_SF_pred
            Fit_FC_pred[:, :, band_idx] = band_Fit_FC_pred

        return RM_pred, SF_pred, Fit_FC_pred


###########################################################
#                  Parameters setting                     #
###########################################################
# RM_win_size = 51
# scale_factor = 20
# similar_win_size = 51
# similar_num = 400
RM_win_size = 3
scale_factor = 20
similar_win_size = 51
similar_num = 20


if __name__ == "__main__":
    dic = {
        "LGC": {
            "date_ref": ["20041126", "20041228"],
            "date_target": "20041212"
        },
        "CIA": {
            "date_ref": ["20011125", "20020222"],
            "date_target": "20020112"
        },
        "AHB": {
            "date_ref": ["20160131", "20161013"],
            "date_target": "20160607"
        },
        "Daxing": {
            "date_ref": ["20150822", "20161214"],
            "date_target": "20160214"
        },
        "Tianjin": {
            "date_ref": ["20150822", "20161214"],
            "date_target": "20160214"
        },
        "Wuhan": {
            "date_ref": ["20190522", "20210118"],
            "date_target": "20191114"
        },
    }

    preds_path = "preds"
    BasePath = "F:/DF_Datasets"
    # BasePath = "/dataSSD/ss/DF_Datasets"
    Algorithm = "FitFCv0"

    for DatasetType in dic:
        if DatasetType in ["LGC", "CIA"]:
            scale_factor = 20
        elif DatasetType in ["AHB", "Daxing", "Tianjin"]:
            scale_factor = 16
        else:
            scale_factor = 4

        if DatasetType == "Wuhan":
            HR = "G"
            LR = "L"
        else:
            HR = "L"
            LR = "M"

        for DateRef in dic[DatasetType]['date_ref']:
            st = time.time()
            DateTarget = dic[DatasetType]['date_target']
            F_tb_path = f"{BasePath}/{DatasetType}/valid/{DateRef}/{HR}.npy"
            C_tb_path = f"{BasePath}/{DatasetType}/valid/{DateRef}/{LR}.npy"
            C_tp_path = f"{BasePath}/{DatasetType}/valid/{DateTarget}/{LR}.npy"
            target_path = f"{BasePath}/{DatasetType}/valid/{DateTarget}/{HR}.npy"
            Fit_FC_path = (f"{BasePath}/{preds_path}/{DatasetType}/{Algorithm}/"
                           f"{DatasetType}_{Algorithm}_{DateTarget}_{DateRef}.npy")
            F_tb = ((np.load(F_tb_path) + 1) * 5000).transpose((1, 2, 0))
            C_tb = ((np.load(C_tb_path) + 1) * 5000).transpose((1, 2, 0))
            C_tb_coarse = downscale_local_mean(C_tb, factors=(scale_factor, scale_factor, 1))
            C_tp = ((np.load(C_tp_path) + 1) * 5000).transpose((1, 2, 0))
            C_tp_coarse = downscale_local_mean(C_tp, factors=(scale_factor, scale_factor, 1))
            # print("裁剪完成，正在处理中，请耐心等待")
            fit_fc = Fit_FC(F_tb, C_tb_coarse, C_tp_coarse,
                            RM_win_size=RM_win_size,
                            scale_factor=scale_factor,
                            similar_win_size=similar_win_size, similar_num=similar_num)
            # print("初始化成功，计算中")
            F_tp_RM, F_tp_SF, F_tp_Fit_FC = fit_fc.fit_fc()
            time_span = time.time() - st
            print(f"Used {time_span:.2f} seconds!")

            if not os.path.exists(os.path.dirname(Fit_FC_path)):
                os.makedirs(os.path.dirname(Fit_FC_path))
            F_tp_Fit_FC[F_tp_Fit_FC < 0] = 0
            F_tp_Fit_FC[F_tp_Fit_FC > 10000] = 10000.
            F_tp_Fit_FC /= 10000.
            F_tp_Fit_FC = F_tp_Fit_FC.transpose((2, 0, 1))
            # np.save(Fit_FC_path, F_tp_Fit_FC)

            target = np.load(target_path)
            target = (target + 1) * 0.5

            mask0 = np.load(f"{BasePath}/{DatasetType}/valid/{DateRef}/mask.npy")
            mask1 = np.load(f"{BasePath}/{DatasetType}/valid/{DateTarget}/mask.npy")
            mask = mask0 * mask1
            mask = np.all(mask, axis=0)

            channels = target.shape[0]
            Preds = (F_tp_Fit_FC * mask)
            Target = (target * mask)

            print(f"\tMetrics:")
            print(f"\t\tImage Shape: {Preds.shape[1:]}; Channels: {channels}")
            print(f"\t\tValid Pixels: {mask.sum()}; Valid Rate: {mask.mean() * 100.:.2f}%")
            print(f"\t\tTarget Statistics: Max is {Target.max():.4f}, Min is {Target.min():.4f}, "
                  f"Mean is {Target.mean():.4f}, Std is {Target.std():.4f}")
            print(f"\t\tPreds Statistics: Max is {Preds.max():.4f}, Min is {Preds.min():.4f}, "
                  f"Mean is {Preds.mean():.4f}, Std is {Preds.std():.4f}\n")

            SSIM_List = []
            RMSE_List = []
            from sewar import ssim, rmse

            CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"]

            for i in range(channels):
                SSIM = ssim(Target[i], Preds[i], MAX=1.0)[0]
                RMSE = rmse(Target[i], Preds[i])
                SSIM_List.append(SSIM)
                RMSE_List.append(RMSE)
                print(f"\t\tBand: {CHANNELS_NAME[i]}; RMSE: {RMSE:.4f}; SSIM: {SSIM:.4f}; "
                      f"MAE%: {np.mean(np.abs(Target[i] - Preds[i])) / np.mean(Target[i]) * 100:.2f}%")

            print(f"\t\tAverage SSIM: {np.mean(SSIM_List):.4f}; Average RMSE: {np.mean(RMSE_List):.4f}")

            exit()
