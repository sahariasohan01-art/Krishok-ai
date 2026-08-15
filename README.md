# Training the Disease Detection Model

## 1. Get datasets

- **PlantVillage** (base pretraining data, lab-condition images):
  https://www.kaggle.com/datasets/emmarex/plantdisease
- **PlantDoc** (real field-condition images, use for fine-tuning):
  https://github.com/pratikkayal/PlantDoc-Dataset
- **Rice Leaf Disease datasets** (Bangladesh-relevant, search Kaggle for
  "Rice Leaf Disease" — several BD-focused versions exist covering blast,
  brown spot, bacterial blight)
- Search **Mendeley Data** for "Bangladesh crop disease" for occasional
  datasets from BAU/BSMRAU covering jute, potato, brinjal, tomato

## 2. Arrange the data

```
data/
  train/
    rice_blast/
      img001.jpg
      img002.jpg
      ...
    rice_healthy/
      ...
    potato_early_blight/
      ...
  val/
    rice_blast/
      ...
    rice_healthy/
      ...
```

Use an 80/20 or 85/15 train/val split per class. Keep class folder names
identical to the `CLASS_NAMES` list in
`backend/app/models/disease_model.py` — the index order from
`ImageFolder` (alphabetical) must match what the backend expects.

## 3. Install dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install torch torchvision pillow
```

(Use a CUDA-enabled torch build if you have a GPU — see
https://pytorch.org/get-started/locally/ for the right install command.)

## 4. Train

```bash
python train.py --data-dir data --epochs 15 --batch-size 32
```

Watch the printed train/val accuracy each epoch. If val accuracy plateaus
early or is much lower than train accuracy, you likely need more data
augmentation or more field-condition (PlantDoc-style) images relative to
lab-condition (PlantVillage-style) ones.

## 5. Deploy the trained model

```bash
cp best_disease_model.pt ../backend/weights/
```

Then in `backend/.env`:
```
USE_STUB_MODEL=false
NUM_CLASSES=<number of classes you trained on>
```

Restart the backend — it will now load your real model instead of the
random stub predictor.

## Notes on data quality

- Merge overlapping classes across datasets carefully (e.g. "rice_blast"
  from two different sources must map to exactly one label).
- Confusing "healthy" with "early-stage disease" is the costliest error
  type in practice — consider oversampling early-stage examples.
- Export to ONNX after training for faster/cheaper inference:
  ```python
  import torch
  dummy = torch.randn(1, 3, 224, 224)
  torch.onnx.export(model, dummy, "model.onnx", opset_version=17)
  ```
