# RetiNet-Pro: Diabetic Retinopathy Grading with a Swin Transformer

[![Docker build](https://github.com/Rafi-Uddin15/RetiNet-Pro/actions/workflows/docker.yml/badge.svg)](https://github.com/Rafi-Uddin15/RetiNet-Pro/actions/workflows/docker.yml)

Diabetic retinopathy is a leading cause of preventable blindness, and screening depends on
specialists reading fundus photographs. This project grades fundus images on the five-level
international scale (0 = no DR to 4 = proliferative DR) and shows a Grad-CAM map of the regions
behind each prediction, packaged as a local Streamlit application.

It is a research prototype trained on a public dataset, not a medical device.

## Model

- **Backbone**: Swin Transformer V2 (base, window 8, 256 px), ImageNet-pretrained, via `timm`.
  Shifted-window attention sees both small lesions (microaneurysms, haemorrhages) and the
  global layout of the retina.
- **Head**: dropout, 512-unit layer with batch normalisation and GELU, dropout, 5-way output.
- **Preprocessing**: the black border around the retina is cropped before resizing, identically
  in training and in the app.

## Evaluation

5-fold stratified cross-validation on [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
(3,662 images). Minority classes are oversampled only inside each training fold.

An earlier version oversampled before splitting, which put copies of the same images into both
training and validation and overstated the scores. The numbers below come from the corrected
run, with every image scored exactly once, by the model that did not train on it:

| Out-of-fold metric (3,662 images) | Score |
| :--- | :--- |
| 5-grade accuracy | 83.6% |
| Quadratic weighted kappa | 0.907 |
| Any DR (grade 1+): sensitivity / specificity | 99.1% / 98.1% |
| Referable DR (grade 2+): sensitivity / specificity | 89.9% / 96.0% |
| Severe (grade 3) / proliferative (grade 4) recall | 52.8% / 58.0% |

Detecting whether any retinopathy is present is reliable; telling the two most severe grades
apart is the weak point, which matches how few such images APTOS contains.

## Application

`app.py` (Streamlit) takes an uploaded fundus photograph and shows:

- the predicted grade with its class probabilities;
- a Grad-CAM heat map for the predicted class, computed on the model's last-but-one Swin stage
  and drawn on the original photograph, with the black border masked out;
- a downloadable PDF summary with the grade and a referral suggestion.

Everything runs locally; no image leaves the machine.

## Running it

```bash
# Docker (the model weights are stored with Git LFS: run `git lfs pull` after cloning)
docker build -t retinet-app .
docker run -p 8501:8501 retinet-app
# then open http://localhost:8501

# or directly
pip install -r requirements.txt
streamlit run app.py
```

## Repository

```
app.py                                   Streamlit app: inference, Grad-CAM, PDF report
best_model.pth                           trained weights (Git LFS, 350 MB)
RetiNet_Research_Main.ipynb              Swin V2 (base) training and 5-fold cross-validation (the app's model)
dr_detection_custom.ipynb                Swin V2 (tiny) + coordinate attention, EyePACS 2015
dr_detection_transfer_learning.ipynb     Swin V2 (small) pre-trained on EyePACS 2015, fine-tuned on APTOS
dr_detection_v2_sota.ipynb               MaxViT (base, 384 px) comparison
kaggle_setup.py                          dataset download on Kaggle
Dockerfile                               container for the app
```

## Limitations

- One public dataset from one source; performance on other cameras and populations is untested.
- Grade 3 and 4 recall (about 53% and 58%) is too low for unsupervised use.
- Grad-CAM shows where the model looked, not whether it looked for the right reason.
