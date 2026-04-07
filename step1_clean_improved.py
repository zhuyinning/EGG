"""
Step 1: Data Cleaning - Improved Version

改进点 (Improvements):
1. 支持MAT格式的128通道数据
2. 支持TXT格式的3通道数据
3. 添加带通滤波和陷波滤波(根据论文)
4. 使用sym3小波进行7层分解(根据论文)
5. 批处理以减少内存使用
6. 提取Fp1通道数据
7. 添加进度显示和错误处理
"""

import os
import sys
import glob
import numpy as np
import scipy.io as sio
from scipy import signal
import pywt
from tqdm import tqdm

# 添加父目录到路径以导入config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) )
import config

# 改进: 带通滤波函数
def bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    应用带通滤波器
    Apply bandpass filter
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data

# 改进: 陷波滤波函数
def notch_filter(data, notch_freq, fs, quality_factor=30):
    """
    应用陷波滤波器去除工频干扰
    Apply notch filter to remove power line interference
    """
    nyq = 0.5 * fs
    w0 = notch_freq / nyq
    b, a = signal.iirnotch(w0, quality_factor)
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data

# 小波去噪 - 使用论文参数
def wavelet_denoise(eeg_signal, wavelet='sym3', level=7):
    """
    使用小波分解去噪
    Wavelet denoising using paper's parameters

    改进: 使用sym3小波和7层分解,根据论文方法
    """
    # 小波分解
    coeffs = pywt.wavedec(eeg_signal, wavelet, level=level)

    # 计算阈值 - 使用软阈值
    sigma = (1 / 0.6745) * np.median(np.abs(coeffs[-1]))
    threshold = sigma * np.sqrt(2 * np.log(len(eeg_signal)))

    # 对前4层细节系数应用阈值
    # 改进: 根据论文,只对前4层应用阈值
    denoised_coeffs = [coeffs[0]]  # 近似系数保持不变
    for i in range(1, len(coeffs)):
        if i <= 4:
            # 应用软阈值
            denoised_coeffs.append(pywt.threshold(coeffs[i], threshold, mode='soft'))
        else:
            # 其他层保持不变
            denoised_coeffs.append(coeffs[i])

    # 重构信号
    denoised_signal = pywt.waverec(denoised_coeffs, wavelet)

    # 确保长度匹配
    if len(denoised_signal) != len(eeg_signal):
        denoised_signal = denoised_signal[:len(eeg_signal)]

    return denoised_signal

# 改进: 加载MAT文件 (128通道)
def load_mat_file(file_path):
    """
    加载128通道MAT文件并提取Fp1通道
    Load 128-channel MAT file and extract Fp1 channel

    改进: 支持大数据集的MAT格式, 动态查找数据键
    """
    try:
        mat_data = sio.loadmat(file_path)

        # 查找EEG数据键
        data_key = None
        for key in mat_data.keys():
            if not key.startswith('__'):
                # 检查是否为数据矩阵
                # 期望形状: (129, N) 或 (N, 129)
                val = mat_data[key]
                if isinstance(val, np.ndarray) and val.ndim == 2:
                    if val.shape[0] == config.CHANNEL_COUNT or val.shape[1] == config.CHANNEL_COUNT:
                        data_key = key
                        break
        
        if data_key is None:
            # 尝试查找任何看起来像数据的矩阵
            for key in mat_data.keys():
                 if not key.startswith('__'):
                    val = mat_data[key]
                    if isinstance(val, np.ndarray) and val.ndim == 2:
                        # 假设较大的维度是时间点
                        if max(val.shape) > 1000: 
                            data_key = key
                            break

        if data_key is None:
            raise ValueError(f"Cannot find EEG data in {file_path}")

        # 获取数据 (channels, time_points)
        eeg_data = mat_data[data_key]

        # 确保格式为 (channels, time_points)
        if eeg_data.shape[0] != config.CHANNEL_COUNT:
            # 如果行数不是通道数，尝试转置
            if eeg_data.shape[1] == config.CHANNEL_COUNT:
                eeg_data = eeg_data.T
            else:
                 # 如果都不是，但我们找到了一个数据矩阵，尝试猜测
                 if eeg_data.shape[0] < eeg_data.shape[1]:
                     pass # 假设 (channels, time)
                 else:
                     eeg_data = eeg_data.T # 假设 (time, channels)

        # 提取Fp1通道
        # 注意: 检查索引是否越界
        if config.FP1_CHANNEL_IDX >= eeg_data.shape[0]:
             raise ValueError(f"Channel index {config.FP1_CHANNEL_IDX} out of bounds for data shape {eeg_data.shape}")

        fp1_data = eeg_data[config.FP1_CHANNEL_IDX, :]

        return fp1_data

    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None

# 加载TXT文件 (3通道)
def load_txt_file(file_path):
    """
    加载3通道TXT文件并提取Fp1通道
    Load 3-channel TXT file and extract Fp1 channel
    """
    try:
        data = np.loadtxt(file_path)
        if data.ndim == 1:
            raise ValueError("TXT appears to have < 3 columns.")
        if data.shape[1] != 3:
            raise ValueError(f"Expected 3 channels, got {data.shape[1]}")

        # 提取Fp1通道 (第一列)
        fp1_data = data[:, config.FP1_CHANNEL_IDX]
        return fp1_data

    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None

# 改进: 完整的信号处理流程
def process_signal(raw_signal, fs):
    """
    完整的信号处理流程:
    1. 陷波滤波 (去除工频干扰)
    2. 带通滤波 (1-45 Hz)
    3. 小波去噪

    Complete signal processing pipeline
    """
    # Step 1: 陷波滤波
    signal_notch = notch_filter(raw_signal, config.NOTCH_FREQ, fs)

    # Step 2: 带通滤波
    signal_bandpass = bandpass_filter(signal_notch,
                                       config.BANDPASS_LOW,
                                       config.BANDPASS_HIGH,
                                       fs)

    # Step 3: 小波去噪
    signal_clean = wavelet_denoise(signal_bandpass,
                                    wavelet=config.WAVELET_TYPE,
                                    level=config.WAVELET_LEVEL)

    return signal_clean

# 改进: 处理单个文件
def process_one_file(file_path):
    """
    处理单个文件
    Process one file

    改进: 统一处理MAT和TXT格式
    """
    # 提取被试ID
    basename = os.path.basename(file_path)
    if config.DATASET_TYPE == "128ch":
        # MAT文件格式: 02010006rest 20150528 0928..mat
        subject_id = basename.split('rest')[0].strip()
        subject_id = '0' + subject_id if not subject_id.startswith('0') else subject_id
    else:
        # TXT文件格式: 02010001_still.txt
        subject_id = basename.split('_')[0]

    if config.VERBOSE:
        print(f"→ Processing subject {subject_id} ...")

    # 加载数据
    if config.DATA_FORMAT == "mat":
        raw_signal = load_mat_file(file_path)
    else:
        raw_signal = load_txt_file(file_path)

    if raw_signal is None:
        print(f"⚠️  Skipping {subject_id} due to load error.")
        return None

    # 处理信号
    clean_signal = process_signal(raw_signal, config.SAMPLING_RATE)

    # 保存清洗后的数据
    out_file = os.path.join(config.CLEANED_DATA_PATH, f"{subject_id}.npy")
    np.save(out_file, clean_signal)

    if config.VERBOSE:
        print(f"✓ Saved: {out_file} (shape: {clean_signal.shape})")

    return subject_id

# 主函数
def main():
    """
    主处理流程
    Main processing pipeline

    改进: 添加批处理和进度显示
    """
    print("=" * 60)
    print("Step 1: 数据清洗 (Data Cleaning)")
    print("=" * 60)
    print(f"数据集类型: {config.DATASET_TYPE}")
    print(f"原始数据路径: {config.RAW_DATA_PATH}")
    print(f"输出路径: {config.CLEANED_DATA_PATH}")
    print("=" * 60)

    # 查找所有文件
    if config.DATA_FORMAT == "mat":
        file_pattern = os.path.join(config.RAW_DATA_PATH, "*.mat")
    else:
        file_pattern = os.path.join(config.RAW_DATA_PATH, "*.txt")

    all_files = glob.glob(file_pattern)
    print(f"\n找到 {len(all_files)} 个文件")

    if len(all_files) == 0:
        print("❌ 没有找到数据文件,请检查路径配置")
        return

    # 改进: 使用tqdm显示进度
    successful = 0
    failed = 0

    for file_path in tqdm(all_files, desc="处理进度"):
        result = process_one_file(file_path)
        if result is not None:
            successful += 1
        else:
            failed += 1

    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"成功: {successful} 个文件")
    print(f"失败: {failed} 个文件")
    print("=" * 60)


if __name__ == "__main__":
    main()
