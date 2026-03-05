## cuSTF介绍

**cuSTF** 是一款高性能的 Python 工具包，专为遥感影像的**时空融合**而设计，通过 Numba 库利用 **NVIDIA CUDA** 进行加速。它提供了一个可扩展的框架，可以轻松实现、比较和应用各种融合算法（如 STARFM、ESTARFM、Fit-FC、FSDAF 等），与传统的 CPU 实现相比，速度显著提升。⚡️

无论您是探索新融合技术的研究人员，还是需要高效生成高分辨率时间序列数据的分析师，cuSTF 都致力于成为您的首选解决方案！✨

### ✨ 主要特性

*   **🚀 CUDA 加速:** 利用 Numba CUDA 在 NVIDIA GPU 上进行大规模并行处理，大幅缩短计算时间。
*   **🧩 模块化与可扩展:** 只需提供实现代码和一个简单的 YAML 定义文件，即可轻松添加新的融合算法或不同版本（CPU、CUDA）。
*   **⚙️ 多种算法:** 包含流行算法的优化实现：
    *   STARFM (时空自适应反射率融合模型)
    *   ESTARFM (增强型 STARFM)
    *   Fit-FC (基于系数拟合的融合)
    *   FSDAF (灵活时空数据融合 - *简化版*)
    *   *(为 STNLFFM, SFSDAF 预留接口)*
*   **💾 灵活 I/O:** 支持从 NumPy 数组 (`.npy`) 或 GDAL 兼容的光栅文件（如 GeoTIFF）加载数据。输出结果也可保存为任一格式。
*   **🔧 可配置:** 可通过简单的命令行参数或详细的 YAML 配置文件来运行融合任务。
*   **📊 验证功能:** 内置工具，可根据地面真值数据计算常用的验证指标（RMSE、SSIM、MAE%）。
*   **🎨 用户友好 GUI:** 直观的图形用户界面（使用 PyQt 构建），允许用户无需编写代码即可配置和运行融合任务。支持亮色/暗色模式切换！🌓
*   **钩子 (Hooks):** 支持通过 CLI 为高级用户提供自定义的预处理（输入钩子）和后处理（输出钩子）函数。

### ⏱️ 性能提升！

cuSTF显著加速了时空融合任务。以下是一个*代表性*的比较（实际时间取决于数据大小、GPU、参数）：

| 算法      | 原始 CPU 时间 (约) | GeoCAST CUDA 时间 (约) | 加速比 |
| :-------- | :----------------- | :--------------------- | :----- |
| STARFM    | 3360 秒         | 0.8 秒               | **~4200x** |
| ESTARFM   | 7440 秒           | 3.8 秒                | **~1958x** |
| Fit-FC    | 2027 秒          | 6.2 秒               | **~327x** |
| FSDAF     | 4166 秒         | 12.2 秒              | **~341x** |



### 🛠️ 安装

1.  **先决条件:**
    *   与 CUDA 兼容的 NVIDIA 驱动程序
    *   CUDA Toolkit (检查 Numba 兼容性, 例如 11.x, 12.x)
    *   Python (例如 3.9+) 和 Pip 或 Conda

2.  **创建环境 (推荐):**
    ```bash
    conda create -n cuSTF python=3.10 -y
    conda activate cuSTF
    ```
    或
    ```bash
    python -m venv venv
    source venv/bin/activate # Linux/macOS
    # venv\Scripts\activate # Windows
    ```

3.  **安装依赖:**
    ```bash
    pip install numpy numba scikit-image sewar pyyaml pyqt6 qdarkstyle
    ```
    *   **Numba CUDA:** 确保 Numba 能正确检测到您的 CUDA 工具包。如果 pip 安装不顺利，您可能需要通过 conda 安装 `cudatoolkit`：
        ```bash
        # Conda 安装 CUDA 11.8 示例
        conda install numpy numba cudatoolkit=11.8 scikit-image sewar pyyaml pyqt6 qdarkstyle -c conda-forge -y
        ```
    *   **GDAL (可选但推荐):** 用于 GeoTIFF 支持。强烈推荐使用 Conda 安装：
        ```bash
        conda install gdal -c conda-forge -y
        ```

4.  **克隆仓库:**
    ```bash
    git clone https://github.com/lizf16/cuSTF.git
    cd cuSTF
    ```

5.  **(可选) 安装包:** 以便在其他项目中轻松导入。
    ```bash
    pip install .
    ```

### ▶️ 快速开始

#### 1. 命令行界面 (CLI)

*   **列出可用算法:**
    ```bash
    python examples/run_fusion_cli.py --list_algorithms
    ```
*   **使用 YAML 配置文件运行 (推荐):**
    *(请参考 `examples/configs/` 中的模板)*
    ```bash
    python examples/run_fusion_cli.py --config examples/configs/starfm_example.yaml --verbose
    ```
*   **使用直接参数运行:**
    ```bash
    python examples/run_fusion_cli.py ^
        --algorithm starfm --version cuda_v1 ^
        --paths "{'F_t0': 'path/F_t0.npy', 'C_t0': 'path/C_t0.npy', 'C_t1': 'path/C_t1.npy', 'mask_t0': 'path/mask_t0.npy', 'mask_t1': 'path/mask_t1.npy'}" ^
        --params "{'window_size': 51}" ^
        --output results/starfm_pred.npy ^
        --loader numpy --saver numpy --verbose
    ```
    *(注意: Windows 命令行使用 `^` 进行换行)*

#### 2. 图形用户界面 (GUI)

启动 GUI:
```bash
python examples/run_fusion_gui.py
```
使用界面进行以下操作:
*   选择算法。
*   选择数据加载器类型 (NumPy/GDAL)。
*   浏览选择输入文件 (必填项标有 `*`)。
*   调整算法参数。
*   指定输出文件和格式。
*   可选地启用验证和裁剪。
*   切换亮色/暗色主题。🌓
*   点击 "Run Fusion" 运行！

### 🤝 贡献与支持

欢迎贡献！请参考贡献指南 (TODO: 添加指南)。如果您觉得这个工具有用，请考虑通过 GUI 中的“捐赠”按钮支持开发者！🙏

### 📜 许可证

(TODO: 添加您选择的许可证，例如 MIT, Apache 2.0)
