"""
Step 3: Generate EEG Images - Improved Version (Paper Standard Style)

Improvements:
1. 波形完全填满255×255画布 (无空白边距)
2. 精确符合论文要求的图像尺寸和风格
3. 批处理以减少内存使用
4. 优化图像保存参数
5. 添加进度显示和内存管理
6. 支持多通道数据自动提取第一通道

论文要求 (Paper Requirements):
- 图像尺寸: 精确255×255像素
- 图像类型: 2D时域波形图
- 风格: 波形填满整个区域，无坐标轴
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非GUI后端
import matplotlib.pyplot as plt
from tqdm import tqdm
import gc
from PIL import Image

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 改进: 生成论文标准风格的EEG波形图
def make_waveform_image(window, save_path):
    """
    生成论文标准风格的EEG波形图

    改进 (根据论文要求):
    - 波形完全填满整个255×255区域
    - 无坐标轴、无边框、无空白
    - 自动处理多通道数据(提取第一通道)
    - y轴范围设为信号实际范围，使波形填满垂直空间
    """
    try:
        # 如果是多通道数据，只取第一个通道 (改进: 支持3通道数据)
        if window.ndim == 2:
            window = window[:, 0]

        # 创建figure - 精确2.55×2.55英寸, 100 DPI = 255×255像素
        fig = plt.figure(figsize=(2.55, 2.55), dpi=100)
        ax = fig.add_subplot(111)

        # 完全移除所有边距 (改进: 波形填满画布)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0, wspace=0)

        # 创建x轴
        x = np.arange(len(window))

        # 绘制波形 - 使用原始信号值
        ax.plot(x, window, 'b-', linewidth=1.0, antialiased=True)

        # 设置x轴范围
        ax.set_xlim(0, len(window)-1)

        # 设置y轴范围为信号的实际范围 (改进: 使波形填满垂直空间)
        y_min = np.min(window)
        y_max = np.max(window)
        y_range = y_max - y_min
        # 稍微扩展y轴范围(上下各留2%空间，避免线条被裁切)
        ax.set_ylim(y_min - 0.02*y_range, y_max + 0.02*y_range)

        # 完全移除坐标轴、刻度、边框
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_frame_on(False)

        # 设置白色背景
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')

        # 保存为精确255×255
        plt.savefig(save_path,
                    dpi=100,
                    facecolor='white',
                    edgecolor='none',
                    bbox_inches='tight',
                    pad_inches=0)
        plt.close(fig)

        # 后处理: 确保精确255×255 (改进: 严格保证尺寸)
        img = Image.open(save_path)

        if img.size != (255, 255):
            # 如果尺寸不对，裁剪或调整
            img = img.convert('RGB')

            # 先裁剪到正方形
            width, height = img.size
            if width != height:
                size = min(width, height)
                left = (width - size) // 2
                top = (height - size) // 2
                img = img.crop((left, top, left + size, top + size))

            # 调整到255×255
            img = img.resize((255, 255), Image.Resampling.LANCZOS)
            img.save(save_path, quality=95, optimize=True)

        return True

    except Exception as e:
        print(f"❌ Error creating image {save_path}: {e}")
        return False

# 改进: 生成频谱图(备选方法)
def make_spectrogram_image(window, save_path):
    """
    生成EEG信号的频谱图
    Generate spectrogram image of EEG signal
    """
    try:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=config.IMAGE_DPI)

        # 生成频谱图
        ax.specgram(window,
                    NFFT=256,
                    Fs=config.SAMPLING_RATE,
                    noverlap=128,
                    cmap='viridis')

        # 移除坐标轴
        ax.axis('off')

        # 保存
        plt.tight_layout(pad=0)
        plt.savefig(save_path,
                    dpi=config.IMAGE_DPI,
                    bbox_inches='tight',
                    pad_inches=0)
        plt.close(fig)

        # 调整大小
        from PIL import Image
        img = Image.open(save_path).convert('RGB')
        img_resized = img.resize((config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
                                 Image.Resampling.LANCZOS)
        img_resized.save(save_path, quality=95, optimize=True)

        return True

    except Exception as e:
        print(f"❌ Error creating spectrogram {save_path}: {e}")
        return False
        
# 改进: 处理单个被试
def process_one_subject(window_file, subject_id):
    """
    为单个被试生成所有窗口的图像
    Generate images for all windows of one subject

    改进:
    - 批处理窗口以减少内存使用
    - 定期清理内存
    """
    try:
        if config.VERBOSE:
            print(f"→ Processing subject {subject_id}")

        # 加载窗口数据
        windows = np.load(window_file)

        # 创建被试图像文件夹
        subject_img_dir = os.path.join(config.IMAGE_DATA_PATH, subject_id)
        os.makedirs(subject_img_dir, exist_ok=True)

        # 生成图像
        success_count = 0
        total_windows = len(windows)

        # 选择图像生成函数
        if config.IMAGE_TYPE == "waveform":
            image_func = make_waveform_image
        else:
            image_func = make_spectrogram_image

        # 处理每个窗口
        for i, window in enumerate(windows):
            img_path = os.path.join(subject_img_dir, f"{subject_id}_{i:04d}.png")

            if os.path.exists(img_path):
                success_count += 1
                continue

            if image_func(window, img_path):
                success_count += 1

            # 改进: 每处理10个窗口清理一次内存
            if (i + 1) % 10 == 0:
                gc.collect()

        if config.VERBOSE:
            print(f"✓ Generated {success_count}/{total_windows} images for {subject_id}")

        return subject_id

    except Exception as e:
        print(f"❌ Error processing subject {subject_id}: {e}")
        return None
        
# 主函数
def main():
    """
    主处理流程
    Main processing pipeline
    """
    print("=" * 60)
    print("Step 3: 生成EEG图像 (Generate EEG Images)")
    print("=" * 60)
    print(f"窗口数据路径: {config.WINDOWED_DATA_PATH}")
    print(f"输出路径: {config.IMAGE_DATA_PATH}")
    print(f"图像类型: {config.IMAGE_TYPE}")
    print(f"图像尺寸: {config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}")
    print("=" * 60)

    # 查找所有窗口文件
    window_files = sorted([f for f in os.listdir(config.WINDOWED_DATA_PATH)
                           if f.endswith('_windows.npy')])

    print(f"\n找到 {len(window_files)} 个窗口文件")

    if len(window_files) == 0:
        print("❌ 没有找到窗口数据,请先运行 step2_window_improved.py")
        return

    # 处理所有文件
    successful = 0
    failed = 0

    for filename in tqdm(window_files, desc="处理进度"):
        subject_id = filename.replace('_windows.npy', '')
        file_path = os.path.join(config.WINDOWED_DATA_PATH, filename)

        result = process_one_subject(file_path, subject_id)
        if result is not None:
            successful += 1
        else:
            failed += 1

        # 改进: 每处理5个被试清理一次内存
        if (successful + failed) % 5 == 0:
            gc.collect()

    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"成功: {successful} 个被试")
    print(f"失败: {failed} 个被试")
    print("=" * 60)


if __name__ == "__main__":
    main()
