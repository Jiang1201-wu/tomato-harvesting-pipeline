# Dataset

This release does **not** redistribute the Laboro Tomato images. They are
third-party data with their own license.

## Source

- Name: Laboro Tomato: Instance segmentation dataset
- Repository: https://github.com/laboroai/LaboroTomatoDatasets
- Download: http://assets.laboro.ai.s3.amazonaws.com/laborotomato/laboro_tomato.zip
- License: CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution)

The dataset contains 804 images (3024 x 4032 and 3120 x 4160) with six
annotation classes: `b_/l_` (big/little) crossed with `fully_ripened`,
`half_ripened`, and `green`.

## Split used in the paper

The official split has 643 training and 161 test images. We carved a
65-image validation set out of the official training set and merged the two
size groups, giving three maturity classes (0 = fully ripe, 1 = semi-ripe,
2 = unripe):

| Split | Images | Targets | Fully ripe | Semi-ripe | Unripe |
|---|---|---|---|---|---|
| train | 578 | 6981 | 1187 | 1185 | 4609 |
| val | 65 | 800 | 143 | 132 | 525 |
| test | 161 | 1996 | 341 | 339 | 1316 |

`dataset/split_manifest.csv` lists every image, its label file, and the
number of targets per class. It is the authoritative record of the split.

## Preparation

1. Download and unzip `laboro_tomato.zip` so that the annotations and images
   are under `data/laboro_raw/`.
2. From the repository root, run:

   ```bash
   python code/laboro_to_yolo.py --src data/laboro_raw --dst data/laboro_yolo
   ```

3. The converter writes `data/laboro_yolo/images/{train,val,test}` and
   `data/laboro_yolo/labels/{train,val,test}` in YOLO format.

The model weights in `weights/tomato_laboro_best.pt` were trained on this
split (seed 0). The validation and test splits were never used for training.

## Citation

Please cite the Laboro Tomato dataset repository in addition to the paper
when reusing the data.
