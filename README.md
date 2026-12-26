# Kannada Handwritten Word Recognition using CNN–BiLSTM with Self-Attention

A word-level Handwritten Text Recognition (HTR) system for Kannada script using a CNN feature extractor, a four-layer Bidirectional LSTM (BiLSTM), multi-head self-attention, and Connectionist Temporal Classification (CTC).

The project is based on the research paper **“Kannada Handwritten Word Recognition Using CNN–BiLSTM with Self-Attention.”**

## Highlights

- Recognises handwritten Kannada words from grayscale word images.
- Uses a four-stage CNN backbone to extract visual features.
- Uses four bidirectional LSTM layers to model character sequences.
- Applies four-head self-attention with a residual connection.
- Uses CTC-based sequence learning and greedy decoding.
- Uses data augmentation, adaptive label smoothing, and Stochastic Weight Averaging (SWA).
- Supports multi-GPU training through PyTorch `DataParallel`.

## Reported Results

The research paper reports the following results on the held-out Kannada test subset:

| Model | Character Error Rate (CER) | Word Error Rate (WER) |
|---|---:|---:|
| Proposed CNN–BiLSTM–Attention + SWA | **0.95%** | **6.09%** |
| Reported baseline (with IAM pre-training) | 1.03% | 5.90% |

The proposed model achieves a lower CER without external pre-training. Its WER is close to, but does not surpass, the reported baseline.

> **Evaluation note:** The experiment moves 15% of the original test split into the validation set, leaving 13,371 samples as the held-out evaluation subset. The training script also evaluates this held-out subset during training. Keep this protocol in mind when interpreting the reported metrics; for a strict final benchmark, model selection should be completed using validation data only, followed by a single evaluation on an untouched test set.

## Model Architecture

The recognition pipeline is:

1. **Input preprocessing** – convert word images to grayscale, resize to `64 × 384`, and normalize.
2. **CNN feature extraction** – four convolutional stages with channel sizes `64 → 128 → 256 → 512`.
3. **Feature-to-sequence conversion** – collapse the feature-map height and convert the horizontal dimension into a sequence.
4. **BiLSTM encoder** – four stacked bidirectional LSTM layers with 512 hidden units per direction.
5. **Self-attention** – four-head multi-head self-attention with residual connection and layer normalization.
6. **Classification head** – project sequence features to character logits.
7. **CTC decoding** – greedy decoding removes blank tokens and repeated characters to produce the Kannada word.

The model contains approximately **30.5 million trainable parameters**, as reported in the paper.

## Dataset

This project uses the **Kannada subset of IIIT-INDIC-HW-WORDS**, released by the Centre for Visual Information Technology (CVIT), IIIT Hyderabad.

- **Official dataset page:** [IIIT-INDIC-HW-WORDS – CVIT, IIIT Hyderabad](https://cvit.iiit.ac.in/research/projects/cvit-projects/iiit-indic-hw-words)
- **Kannada dataset information/download page:** [IIIT-INDIC-HW-WORDS-Kannada](https://ilocr.iiit.ac.in/dataset/19/)

The dataset contains handwritten Kannada word images and their corresponding transcriptions. The paper describes 103,000 Kannada word images collected from 11 writers.

### Dataset split used in the experiment

| Split | Number of samples |
|---|---:|
| Training | 73,517 |
| Original validation | 13,752 |
| Original test | 15,730 |
| Validation after mixing 15% of original test | 16,111 |
| Remaining held-out test subset | 13,371 |

**Download and usage:** Download the Kannada subset from the official source and follow the dataset provider's terms and license. The dataset is not included in this repository. Do not upload the dataset or redistribute its images unless the dataset terms permit it.

### Expected directory structure

The training script expects the extracted dataset to be arranged as follows:

```text
kn_dataset/
├── vocab.txt
├── train.txt
├── val.txt
├── test.txt
├── train/
│   └── train/
│       └── *.jpg
├── val/
│   └── val/
│       └── *.jpg
└── test/
    └── test/
        └── *.jpg
```

The annotation files are expected to contain comma-separated image filename and vocabulary index pairs, one record per line:

```text
image_filename.jpg,vocabulary_index
```

The script reads the vocabulary from `vocab.txt` and resolves image files using their basenames. If your downloaded dataset has a different directory or annotation format, adapt the paths and `load_ann()` function in the training script accordingly.

## Requirements

- Python 3.9 or later
- PyTorch
- CUDA-enabled NVIDIA GPU recommended for training
- OpenCV
- NumPy
- Pandas
- Albumentations
- python-Levenshtein
- tqdm

Install the Python dependencies:

```bash
pip install torch torchvision
pip install numpy pandas opencv-python albumentations
pip install python-Levenshtein tqdm
```

Install a PyTorch build compatible with your CUDA version by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Running the Training Script

The uploaded `OCR.ipynb` file contains Python script code rather than a standard Jupyter Notebook JSON document. For a clearer GitHub repository, consider renaming it to `train.py`.

After placing the dataset in the expected `kn_dataset/` directory, run:

```bash
python train.py
```

The script automatically selects CPU or CUDA, detects the available GPUs, and adjusts batch size and data-loader workers based on GPU count. Multi-GPU execution uses `torch.nn.DataParallel`.

**Hardware:** The paper reports training on one NVIDIA A100 GPU for approximately 5 hours and 7 minutes, with a batch size of 32. The uploaded optimized script has hardware-dependent batch-size settings and may require adjustment for your GPU memory.

## Training Configuration

Key settings in the supplied training script include:

| Parameter | Setting |
|---|---:|
| Input image size | `64 × 384` |
| Maximum epochs | 75 |
| Initial learning rate | `6e-5` scaled by batch size |
| Optimizer | AdamW |
| Weight decay | 0.007 |
| Warm-up | 6 epochs |
| Label smoothing | 0.09 → 0.05 |
| SWA start | Epoch 35 |
| Gradient clipping | 1.2 |
| Early-stopping patience | 30 |
| CTC decoding | Greedy |

Training augmentation includes small rotations, affine shift/scale transformations, Gaussian noise, brightness/contrast changes, and Gaussian blur.

## Outputs

The script writes experiment artifacts to `final_optimal_research/`, including:

- `checkpoint_latest.pth` – latest training checkpoint.
- `training_history.csv` – epoch-level training history.
- `detailed_metrics.csv` – detailed evaluation metrics.
- `convergence_analysis.csv` – convergence-related measurements.
- `sample_predictions.csv` – saved sample predictions, when available.
- `final_summary.json` – training configuration and result summary.
- `char_mappings.pkl` – character-to-index mappings.
- `plots_data/plot_ready_data.json` – data prepared for plotting.

Generated checkpoints and result files are not included in this repository unless explicitly added.

## Limitations and Future Work

- The current system performs **word-level** recognition; it does not detect or segment text lines or full document pages.
- Greedy CTC decoding is used; beam search and language-model rescoring are not included.
- Performance can be affected by rare conjunct consonants, visually similar Kannada characters, handwriting variation, and low-quality images.
- Future work described in the paper includes Kannada character-level language-model decoding, testing generalisation to other Indic scripts, and exploring hybrid recurrent-transformer encoders.

## Published Paper

**Read the paper:** [Kannada Handwritten Word Recognition Using CNN–BiLSTM with Self-Attention](https://digital-library.theiet.org/doi/10.1049/icp.2026.3781)

## Citation

If you use the IIIT-INDIC-HW-WORDS dataset, please cite its original publication:

```bibtex
@inproceedings{gongidi2021iiit,
  title={IIIT-INDIC-HW-WORDS: A Dataset for Indic Handwritten Text Recognition},
  author={Gongidi, Santhoshini and Jawahar, C. V.},
  booktitle={Document Analysis and Recognition -- ICDAR 2021},
  pages={444--459},
  year={2021},
  organization={Springer}
}
```

For the model and experimental details, please refer to the project paper:

**Amogh Talawar, Ananya Hiregoudar, Anusha Shigihalli, and Vachanshree Patil.**  
*Kannada Handwritten Word Recognition Using CNN–BiLSTM with Self-Attention.*

## Acknowledgements

- KLE Technological University, Hubli, for research support and computational resources.
- CVIT, IIIT Hyderabad, for providing the IIIT-INDIC-HW-WORDS dataset.
