# Thyroid Nodule Detection: Evaluation of Object Detection Models on Ultrasound Imaging

Training and evaluation code for the paper *"Thyroid Nodule Detection: Evaluation of Leading Object Detection Models on Ultrasound Imaging"* (JMIR Formative Research, under review).

We compare five object detectors (Faster R-CNN, FCOS, RetinaNet, YOLOv12 and RT-DETRv2) for detecting thyroid nodules and six surrounding anatomical structures in ultrasound images from the [TN3K dataset](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation).

## Repository contents

| File / folder | Description |
|---|---|
| `train_torchvision.py` | Trains and evaluates Faster R-CNN, FCOS and RetinaNet (torchvision) |
| `det_metrics.py` | Evaluation metrics (precision, recall, mAP50, mAP50-95), used for all models |
| `rtdetrv2_training.ipynb` | Training and evaluation notebook for RT-DETRv2 |
| `yolov12_training.ipynb` | Training notebook for YOLOv12 (Google Colab) |
| `results/` | Evaluation output (`final_metrics.txt`)|
| `requirements.txt` | Packages for the torchvision models and RT-DETRv2 |
| `requirements-yolov12.txt` | Packages for YOLOv12 |

## Setup

The torchvision models and RT-DETRv2 were trained with PyTorch 2.5.1 and torchvision 0.20.1 (CUDA 11.8).

```
pip install -r requirements.txt
```

YOLOv12 was trained on PyTorch 2.8.0 using the [official YOLOv12 implementation](https://github.com/sunsmarterjie/yolov12), built on Ultralytics 8.3.63.

```
pip install -r requirements-yolov12.txt
```

## Data

The ultrasound images come from TN3K and can be downloaded from the [TN3K repository](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation).

The seven-class bounding-box annotations created for this study are **not included** in this repository. They are available from the corresponding author on reasonable request.

The scripts expect this layout in the same folder as the code:

```
trainval-image/            TN3K training images
test-image/                TN3K test images
annotations_train.json     training annotations (COCO format)
annotations_val.json       validation annotations (COCO format)
annotations_test.json      testing annotations (COCO format)
```

Annotations use COCO format with these category IDs:

| ID | Class |
|---|---|
| 1 | thyroid gland |
| 2 | thyroid nodule |
| 3 | trachea |
| 4 | esophagus |
| 5 | blood vessels |
| 6 | neck muscles |
| 7 | lymph node |

## Usage

### Train and evaluate the torchvision models

```
python train_torchvision.py --model fasterrcnn
python train_torchvision.py --model fcos
python train_torchvision.py --model retinanet
```

Default settings match the paper: SGD (learning rate 0.005, momentum 0.9, weight decay 0.0001), batch size 4, 50 epochs, 5-epoch warm-up followed by cosine decay, 640 × 640 input, COCO-pretrained weights and Albumentations augmentation. The checkpoint with the best validation mAP50-95 is kept and evaluated on the validation and testing sets at the end.

Results are saved to `runs/<model>/`: `best.pth`, `last.pth`, `log.csv`, `config.txt` and `final_metrics.txt`.

To evaluate a saved checkpoint without training:

```
python train_torchvision.py --model fcos --eval-only --weights runs/fcos/best.pth
```

Run `python train_torchvision.py --help` for all options.

### RT-DETRv2

Open `rtdetrv2_training.ipynb` and run the cells in order. The model (RT-DETRv2-R50) is initialised from COCO-pretrained weights.

### YOLOv12

Open `yolov12_training.ipynb` (written for Google Colab) and run the cells in order. It trains YOLOv12-X from COCO-pretrained weights. The dataset must be in YOLO format, with a `thyroid.yaml` file pointing to the image folders and listing the seven classes in the order above.

## Evaluation

All models are evaluated with the same metric code (`det_metrics.py`, adapted from Ultralytics). Overall metrics in the paper are the unweighted mean over six classes; lymph node is excluded because the testing set contains no lymph node instances. Precision and recall are reported at the confidence threshold that maximises the mean F1-score across classes.

## Results (testing set)

| Model | mAP50 | mAP50-95 |
|---|---|---|
| Faster R-CNN | 0.769 | 0.407 |
| FCOS | 0.698 | 0.392 |
| RetinaNet | 0.733 | 0.400 |
| YOLOv12 | 0.753 | 0.445 |
| RT-DETRv2 | 0.762 | 0.454 |

See the paper for full validation results, thyroid nodule results and per-class results.

## Acknowledgements

- `det_metrics.py` is adapted from the [Ultralytics](https://github.com/ultralytics/ultralytics) evaluation code (AGPL-3.0).
- The RT-DETRv2 notebook was adapted from an existing training template.
- TN3K dataset: Gong et al. (see the [TN3K repository](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation)).

## License

This project is licensed under the [GNU AGPL-3.0](LICENSE), as it includes code adapted from Ultralytics.
