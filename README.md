# Classifying foid-bearing syenites with paired PPL/XPL images

**TÜBİTAK 2209-A research project**  
Mineralogical identification of foid-bearing syenites in rare earth element exploration and automated classification using explainable AI and PPL/XPL images

Each sample contains two images of the same field of view (FOV), one taken under plane-polarized light (PPL) and one under cross-polarized light (XPL). The model estimates the probability that the sample comes from a foid-bearing syenite.

The research target is a macro-F1 score of at least 0.90. Synthetic images test the software pipeline only. Performance on real thin sections remains to be measured.

## Installation and smoke test

Run the commands below from the repository root. The pipeline was tested on Linux with Python 3.12 and a CPU. For GPU training, replace the first pip command with the PyTorch 2.8.0 and torchvision 0.23.0 installation command for your CUDA version. Training uses CUDA when available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2
export NO_ALBUMENTATIONS_UPDATE=1
python scripts/create_dummy_data.py
python -m src.train configs/smoke.yaml
python -m src.evaluate runs/smoke
python -m src.explain runs/smoke
python -m unittest discover -s tests -v
```

The generator creates 10 thin sections with 4 image pairs each, 20 positive masks and a metadata file. It stops if raw data or metadata already exists. To simulate the full study, pass `--sections 60 --pairs 15 --root data_large` to the generator and set the data path in the YAML file to `data_large`.

The smoke test trains the classification head for one epoch per fold using 64 × 64 inputs and two frozen, randomly initialized ConvNeXt-Tiny backbones. Allow about 1.1 GiB for five checkpoints. Choose a new output directory for each run. Training preserves existing directories, including incomplete runs.

## Preparing real data

Move the synthetic data directory aside. Place the real images under `data/raw/ppl/` and `data/raw/xpl/` and expert masks under `data/raw/masks/`. Save `data/metadata.csv` as a UTF-8, comma-separated file.

```csv
pair_id,thin_section_id,label,ppl_path,xpl_path,mask_path,fov_index,magnification,notes
SYN01_FOV01,SYN01,0,raw/ppl/SYN01_FOV01.png,raw/xpl/SYN01_FOV01.png,,1,10x,
SYN02_FOV01,SYN02,1,raw/ppl/SYN02_FOV01.png,raw/xpl/SYN02_FOV01.png,raw/masks/SYN02_FOV01.png,1,10x,
```

The first five columns are required. Paths are relative to `data/`. Paired files may have different names. Each `pair_id` must be unique. All fields from one thin section must share a `thin_section_id` and label.

| Label | Class | Description |
| --- | --- | --- |
| 0 | `normal_syenite` | Foid-free syenite |
| 1 | `foid_syenite` | Foid-bearing syenite |

The planned dataset contains 30 thin sections per class and 15 fields per section, for 900 pairs or 1,800 images. Check for renamed duplicates and inconsistent identifiers before training.

Use aligned 8-bit RGB images of identical dimensions at a fixed magnification. The pipeline assumes that the two views are already registered. During training, both images receive the same rotation, flips, crop, scaling and mild brightness and contrast adjustments. Hue and saturation are preserved. Validation and test images undergo resizing and ImageNet normalization only.

For work package 5, provide single-channel binary masks for at least 30 pairs. Match each mask to the original image dimensions and coordinates. Zero denotes background and positive values mark the target mineral or texture. Masks are used only for evaluation. Keep the original image paths accessible when generating explanations.

## Training and ablation studies

```bash
python -m src.train configs/convnext_dual.yaml
python -m src.train configs/swin_dual.yaml
python -m src.evaluate runs/convnext_dual
python -m src.evaluate runs/swin_dual
python -m src.evaluate runs/convnext_dual --other runs/swin_dual
python -m src.explain runs/convnext_dual
python -m src.explain runs/swin_dual
```

On the first run, timm downloads the pretrained ImageNet weights. Both research configurations use 224 × 224 inputs. Reduce `batch_size` if GPU memory is limited. For each ablation, copy a YAML file and change both mode and output.

| Mode | Features passed to the classifier |
| --- | --- |
| `ppl_only` | One backbone processes three PPL channels |
| `xpl_only` | One backbone processes three XPL channels |
| `early_fusion` | One backbone processes six channels through an input layer adapted by timm |
| `dual_stream` | Two independent backbones produce feature vectors that are concatenated |

The MLP head returns a single logit. Set `freeze_backbone` to true to train only the head. Training uses AdamW, cosine learning rate annealing and BCEWithLogitsLoss with smoothed binary targets. Online augmentation samples new transformations each time an image pair is loaded. It does not save augmented copies to disk.

## Cross-validation and results

StratifiedGroupKFold assigns each thin section to one of five folds. The code checks the number of sections per class in each fold. In round k, fold k is held out for testing, the next fold is used for validation (wrapping around to fold 0), and the other three folds are used for training. With the full dataset, each round uses 36 training, 12 validation and 12 test sections. Each test fold contains six sections per class.

Training stops after the configured number of consecutive epochs without an improvement in validation macro-F1 (`patience`). The best weights are saved to `best_fold_{k}.pt`. Each pair appears once in `oof_predictions.csv`, with its out-of-fold (OOF) probability and a prediction at a threshold of 0.5.

### Metrics and model comparisons

The evaluation script writes per-fold metrics to `fold_metrics.csv`. It prints the mean and sample standard deviation across folds, pooled OOF metrics and the confusion matrix. Precision and recall refer to the positive class.

The 95% percentile bootstrap confidence interval for macro-F1 resamples whole sections within each class, keeping all fields from a section together. Paired comparisons use the same sampled sections for both models and report the first model's score minus the second model's score. Pair identifiers, paths, labels and folds must match. The exact McNemar test thresholds the mean probability for each section. The intervals describe uncertainty in the saved OOF predictions and exclude variability from retraining.

### Grad-CAM and expert masks

For `dual_stream` runs, the explanation script uses each pair's held-out checkpoint and saves two overlays per pair plus `overlap.csv` under `cam/`. Each branch uses the positive class logit. The script thresholds the normalized heatmap at `cam_threshold` to compute intersection over union (IoU). A pointing game hit means the peak falls inside the expert mask.

Missing masks are excluded from the averages. A hit is undefined for an empty target, and IoU is undefined for an empty union. A constant heatmap counts as a miss for a nonempty target. The final 7 × 7 feature grid at 224 × 224 input resolution limits localization accuracy for small grains.
