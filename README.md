# Image2GPS on Penn's Engineering Campus

CIS 4190/5190 Fall 2026 final project, Zimu Yang (solo team, Group ID 962386).

Given one photo taken on the walkways between 33rd and 34th Street and between Walnut and Spruce Street, the model
predicts its latitude and longitude. The final submission reaches **11.35 m** mean haversine error on the hidden
120-photo leaderboard test set (course baseline 63.41 m), on CPU at about 1.95 s per photo.

## Method
1. **Retrieve.** Three descriptors are compared with all 1,528 own database photos by cosine similarity: a fine-tuned
   ConvNeXt-Tiny (image cells that match nothing in our photos are dropped before pooling), DINOv2-SALAD, and a VLAD of
   DINOv2 ViT-S patch tokens (64 words, PCA 256, fitted on our photos). Each score vector is z-scored and the three are summed.
2. **Verify.** LoFTR matches the query with the top 7 candidates (top 30 if at least 12 of 49 feature-map locations
   are unseen); fundamental-matrix RANSAC counts the inliers.
3. **Average.** The prediction is the inlier-weighted mean position of the candidates with at least max(20, half of the
   best) inliers (15 when gated); otherwise a softmax over the top-3 fused scores.

## Repository layout
| Path | Content |
|---|---|
| `submission/` | `model.py` and `preprocess.py` of the final leaderboard submission (v8b). LoFTR, DINOv2 and the SALAD head are vendored as plain torch inside `model.py`. |
| `experiments/v0`–`v3` | Training, evaluation and build scripts in the order they were written; `v1/` holds the retrieval pipeline, holdout experiments, submission builders (`build_v*.py`) and report figures (`report_*.py`). |
| `results/` | Text and CSV outputs of the experiments quoted in the report. |
| `report/overleaf/` | LaTeX source and figures of the written report. |

## Weights and data
`submission/model.pt` (224 MB, int8 weights plus the database descriptors and grey database photos) is above GitHub's
file size limit and is not stored here; it is part of the leaderboard submission. The photos and labels are on
Hugging Face: https://huggingface.co/datasets/ZimuYYY/penn-image2gps

## Running the final model
```python
from submission.model import get_model
from PIL import Image
m = get_model()                      # loads model.pt from the same folder
print(m.predict([Image.open("photo.jpg")]))   # [[lat, lon]]
```
Requires numpy, pandas, torch 2.9.1, torchvision, scikit-learn and OpenCV; runs on CPU.

## Use of AI assistance
The implementation was written with an AI coding assistant (Claude Code) under the author's direction; all photos,
research directions and design decisions are the author's.
