# ASL Alphabet Image Classification

Classifying static American Sign Language (ASL) alphabet hand gestures (26 letters) by fine-tuning pretrained image classifiers from Hugging Face.

> Team project at the Data Science Society **Parrot** (13th cohort), Sogang University, Nov.–Dec. 2025.
> The code was organized and uploaded in Nov. 2026.
> 📑 [Presentation slides](https://docs.google.com/presentation/d/1OCtj_IGZXEbULsXz41n0kr8iiGWP-dqOf8FFOHS7TFI/preview)

## Team

| Member | Role |
| --- | --- |
| Kangseok Oh | Model exploration, fine-tuning experiments, final model |
| Heewon Lee | Project plan, MediaPipe-based rotation normalization |
| Gyutae Park | Dataset research, data curation, ResNet baseline, in-house test set |
| Seongmin Choi | Model experiments, presentation script and delivery |
| Ingyo Yu ([@ingyo780](https://github.com/ingyo780)) | Topic proposal and problem framing, data curation, presentation slides |

<!-- 팀원 이름의 영문 표기와 공개 동의를 확인한 뒤 올리세요. -->


## Motivation

Sign language is a full language, but it gets far less attention and technical support than spoken languages. We wanted to apply image-based deep learning to this problem. Video-based recognition was out of reach for a 3-week project, so we started with **static, single-frame alphabet images**, with the goal of extending to sequence models later.

## Approach

1. **Model exploration**: fine-tuned ResNet-50, ViT-Base/16-224, ConvNeXt-Base-384, and ViT-Large/16-384.
2. **In-house test set**: models scored over 99% on an 80/20 split of the public dataset but failed on our own photos, so we built a common test set by augmenting our own hand photos to about 100 images per letter. This test set is **not included** in this repository because it contains photos of team members.
3. **Problems found with the in-house test set**
   - Confusion between visually similar gestures (e.g., G/P/Q, U/H, M/N/T, P/K).
   - Indiscriminate augmentation (e.g., rotation and flipping) in the public data destroyed the hand orientation that distinguishes some letters.
4. **What we tried**
   - Larger models (ViT-Base/224 → ViT-Large/384, ConvNeXt-Base/Large-384): ViT-Large/384 gave the largest overall F1 gain and better separation of G/P/Q and U/H.
   - Removing orientation-inconsistent samples among confusable letters.
   - Rotation normalization along the wrist-to-middle-finger axis using MediaPipe hand landmarks.
   - Data curation and rotation normalization helped some letter groups but did not improve overall F1, so the final model was trained on the data **without** sample removal.

## Results (in-house test set)

| Model | Accuracy | Weighted F1 |
| --- | --- | --- |
| ResNet-50 | 36.97% | 0.339 |
| ViT-Large/16-384, backbone frozen | 67.72% | 0.668 |
| ViT-Large/16-384, batch size 32 | 69.21% | 0.679 |
| **ViT-Large/16-384, full fine-tuning (final)** | **73.08%** | **0.723** |

Final training setup: 5 epochs, batch size 16, learning rate 5e-5, weight decay 0.01, warmup ratio 0.1, seed 42.

> **Note on drop path:** the training script sets `drop_path_rate=0.3`, but Hugging Face's `ViTConfig` does not support it, so it was ignored (the log prints `drop_path_rate not supported by this config; ignoring.`). The final model was therefore trained **without** stochastic depth.

### What we learned

- **Domain gap**: the final model reached 100% accuracy on the held-out split of the original dataset but 73% on our own photos. Clean benchmark images do not reflect real hand photos taken in different settings.
- **Static images cannot capture motion letters**: among the most frequent errors are J → I and Z → X. In ASL, J and Z are signed with motion, so a single frame looks almost identical to I and X. This supports extending the project to video or sequence models.

## Demo

The last notebook cell takes up to 10 images, predicts a letter for each, and joins them into a word (e.g., six images → `PARROT`).

## Notebook structure

`asl_vit_classification.ipynb` (Google Colab):

1. Install packages and mount Google Drive
2. Training pipeline (`Trainer`, F1-based model selection)
3. Single-image prediction
4. Accuracy, weighted F1, and confusion matrix on the test set
5. Group-wise F1 and confusion matrices for confusable letters (UH, MNT, GPQ)
6. Multi-image input → word output

## How to run

Run the notebook in Google Colab with a GPU runtime. Paths point to our Google Drive (`/content/drive/MyDrive/Parrot/DL_project/...`), so change `--dataset-dir`, `--output-dir`, and the checkpoint paths to your own. The dataset must be a `DatasetDict` with `train`/`test` splits saved with `save_to_disk()`.

Model checkpoints and datasets are not included because of their size.

## Requirements

`torch`, `torchvision`, `transformers`, `datasets`, `scikit-learn`, `pillow`, `matplotlib`, `seaborn`, `tqdm`
