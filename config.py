import os

# Dataset Configuration
# Options: "3ch" (original), "128ch" (new)
DATASET_TYPE = "128ch"

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if DATASET_TYPE == "128ch":
    # New 128-channel dataset
    RAW_DATA_PATH = "/Users/yinningzhu/Desktop/NTU/EEG/EEG_128channels_resting"
    DATA_FORMAT = "mat"
    CHANNEL_COUNT = 129  # 128 EEG + 1 Ref/Other
    FP1_CHANNEL_IDX = 21 # Fp1 index (0-based)
    SAMPLING_RATE = 250  # Hz
else:
    # Original 3-channel dataset
    RAW_DATA_PATH = os.path.join(BASE_DIR, "raw/3channels_resting")
    DATA_FORMAT = "txt"
    CHANNEL_COUNT = 3
    FP1_CHANNEL_IDX = 0
    SAMPLING_RATE = 250 # Assuming same sampling rate, or update if different

# Output Paths
CLEANED_DATA_PATH = os.path.join(BASE_DIR, "data/cleaned")
WINDOWED_DATA_PATH = os.path.join(BASE_DIR, "data/windowed")
IMAGE_DATA_PATH = os.path.join(BASE_DIR, "data/images")

# Create directories
os.makedirs(CLEANED_DATA_PATH, exist_ok=True)
os.makedirs(WINDOWED_DATA_PATH, exist_ok=True)
os.makedirs(IMAGE_DATA_PATH, exist_ok=True)

# Processing Parameters
# Filter
NOTCH_FREQ = 50.0       # Power line frequency
BANDPASS_LOW = 1.0      # Hz
BANDPASS_HIGH = 45.0    # Hz

# Wavelet Denoising
WAVELET_TYPE = 'sym3'
WAVELET_LEVEL = 7

# Windowing
WINDOW_SIZE_SEC = 4     # 4 seconds
WINDOW_SIZE_SAMPLES = 1000 # 4 seconds @ 250Hz
WINDOW_STEP_SEC = 2     # 50% overlap
WINDOW_STEP_SAMPLES = 500 # 50% overlap
MAX_WINDOWS_PER_SUBJECT = None # No limit

# Image Generation
IMAGE_TYPE = "waveform" # "waveform" or "spectrogram"
IMAGE_WIDTH = 255
IMAGE_HEIGHT = 255
IMAGE_DPI = 100

# Misc
VERBOSE = True
