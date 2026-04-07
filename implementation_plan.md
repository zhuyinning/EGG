# Implementation Plan - Adapt EEG Pipeline for 128-channel Dataset

This plan outlines the steps to adapt the existing EEG analysis pipeline to support the new 128-channel MODMA dataset.

## User Review Required

> [!IMPORTANT]
> **Channel Index**: Based on search results, Fp1 is channel 22 in the EGI 128-channel net. In Python (0-indexed), this corresponds to index **21**. I will use index 21.
> **Sampling Rate**: The inspection confirmed a sampling rate of **250 Hz**.

## Proposed Changes

### Configuration

#### [MODIFY] [config.py]
-   Update `RAW_DATA_PATH` to point to the new dataset directory.
-   Set `DATASET_TYPE` to "128ch".
-   Set `CHANNEL_COUNT` to 129 (128 EEG + 1 reference/other, based on inspection `(129, 78639)`).
-   Set `FP1_CHANNEL_IDX` to 21.
-   Set `SAMPLING_RATE` to 250.

### Preprocessing

#### [MODIFY] [step1_clean_improved.py]
-   Update `load_mat_file` to:
    -   Dynamically find the data key (it seems to be `a<filename>mat`).
    -   Handle the shape `(129, N)`.
    -   Extract the correct channel (index 21).
-   Ensure the file search pattern matches the new filenames.

#### [MODIFY] [step2_window_improved.py]
-   Verify it reads the output from Step 1 correctly. (Likely no major changes needed if Step 1 output format remains consistent).

#### [MODIFY] [step3_make_images_improved.py]
-   Verify it generates images correctly from the windowed data.

### Model Training

#### [MODIFY] [train_model.py]
-   Ensure `IMAGE_ROOT` points to the correct output directory of Step 3.
-   Update `load_labels` to handle the subject IDs from the new dataset (e.g., `02010006`).

## Verification Plan

### Automated Tests
-   Run `step1_clean_improved.py` on a subset of the new data.
-   Run `step2_window_improved.py`.
-   Run `step3_make_images_improved.py`.
-   Run `train_model.py` for a few epochs to verify the pipeline.

### Manual Verification
-   Inspect the generated images to ensure they look like valid EEG waveforms.
-   Check the console output for any errors during processing.
