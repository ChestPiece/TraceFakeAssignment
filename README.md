# TraceFake: AI-Based Image Authenticity Checker (Prototype)

## Project layout

- dataset/real, dataset/fake: raw images
- dataset_processed/real, dataset_processed/fake: resized images (224x224)
- outputs/: saved reports, charts, and model
- scripts/: preprocessing, EXIF extraction, training

## Quick start

1. Install dependencies

```
pip install -r requirements.txt
```

2. Preprocess images
   If you already placed images in dataset/real and dataset/fake:

```
python scripts/preprocess.py
```

If you want to use the provided archive dataset:

```
python scripts/preprocess.py \
  --source-real archive/content/real_images \
  --source-fake archive/content/fake_images \
  --max-per-class 50
```

3. EXIF analysis (run on original images)

```
python scripts/exif_analysis.py \
  --source-real archive/content/real_images \
  --source-fake archive/content/fake_images
```

4. Train the CNN and generate outputs

```
python scripts/train_cnn.py
```

## Outputs

- outputs/exif_report.csv
- outputs/exif_summary.txt
- outputs/training_accuracy.png
- outputs/training_loss.png
- outputs/sample_predictions.png
- outputs/classification_report.txt
- outputs/model.h5
