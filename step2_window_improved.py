"""
Step 2: Window Segmentation - Improved Version

改进点 (Improvements):
1. 支持可配置的窗口大小和步长
2. 限制每个被试的最大窗口数(防止内存溢出)
3. 添加重叠采样以增加数据量
4. 内存优化处理大数据集
5. 添加进度显示
"""

import os
import sys
import numpy as np
from tqdm import tqdm

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 改进: 窗口分割函数
def segment_signal(signal, window_size, step_size, max_windows=None):
    """
    将信号分割成多个窗口
    Segment signal into multiple windows

    改进:
    - 支持重叠窗口
    - 限制最大窗口数
    """
    n_samples = len(signal)
    windows = []

    # 计算可能的窗口数
    n_possible_windows = (n_samples - window_size) // step_size + 1

    # 限制窗口数
    if max_windows is not None and n_possible_windows > max_windows:
        # 改进: 均匀采样以获得max_windows个窗口
        indices = np.linspace(0, n_possible_windows - 1, max_windows, dtype=int)
        selected_starts = indices * step_size
    else:
        selected_starts = range(0, n_samples - window_size + 1, step_size)

    # 提取窗口
    for start in selected_starts:
        window = signal[start:start + window_size]
        if len(window) == window_size:  # 确保窗口完整
            windows.append(window)

    return np.array(windows)

# 改进: 处理单个被试
def process_one_subject(cleaned_file, subject_id):
    """
    处理单个被试的数据
    Process one subject's data

    改进: 添加错误处理和验证
    """
    try:
        # 加载清洗后的信号
        signal = np.load(cleaned_file)

        if config.VERBOSE:
            print(f"→ Processing subject {subject_id}")
            print(f"  Signal length: {len(signal)} samples ({len(signal) / config.SAMPLING_RATE:.1f}s)")

        # 分割成窗口
        windows = segment_signal(
            signal,
            config.WINDOW_SIZE_SAMPLES,
            config.WINDOW_STEP_SAMPLES,
            config.MAX_WINDOWS_PER_SUBJECT
        )

        if len(windows) == 0:
            print(f"⚠️  Subject {subject_id}: No valid windows extracted (signal too short)")
            return None

        # 保存窗口数据
        out_file = os.path.join(config.WINDOWED_DATA_PATH, f"{subject_id}_windows.npy")
        np.save(out_file, windows)

        if config.VERBOSE:
            print(f"✓ Saved: {out_file}")
            print(f"  Number of windows: {len(windows)}")
            print(f"  Window shape: {windows.shape}")

        return subject_id

    except Exception as e:
        print(f"❌ Error processing {subject_id}: {e}")
        return None

# 主函数
def main():
    """
    主处理流程
    Main processing pipeline
    """
    print("=" * 60)
    print("Step 2: 窗口分割 (Window Segmentation)")
    print("=" * 60)
    print(f"清洗数据路径: {config.CLEANED_DATA_PATH}")
    print(f"输出路径: {config.WINDOWED_DATA_PATH}")
    print(f"窗口大小: {config.WINDOW_SIZE_SEC}s ({config.WINDOW_SIZE_SAMPLES} samples)")
    print(f"窗口步长: {config.WINDOW_STEP_SEC}s ({config.WINDOW_STEP_SAMPLES} samples)")
    print(f"每个被试最大窗口数: {config.MAX_WINDOWS_PER_SUBJECT}")
    print("=" * 60)

    # 查找所有清洗后的文件
    cleaned_files = sorted([f for f in os.listdir(config.CLEANED_DATA_PATH)
                            if f.endswith('.npy')])

    print(f"\n找到 {len(cleaned_files)} 个清洗后的文件")

    if len(cleaned_files) == 0:
        print("❌ 没有找到清洗后的数据,请先运行 step1_clean_improved.py")
        return

    # 处理所有文件
    successful = 0
    failed = 0

    for filename in tqdm(cleaned_files, desc="处理进度"):
        subject_id = filename.replace('.npy', '')
        file_path = os.path.join(config.CLEANED_DATA_PATH, filename)

        result = process_one_subject(file_path, subject_id)
        if result is not None:
            successful += 1
        else:
            failed += 1

    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"成功: {successful} 个被试")
    print(f"失败: {failed} 个被试")
    print("=" * 60)


if __name__ == "__main__":
    main()
