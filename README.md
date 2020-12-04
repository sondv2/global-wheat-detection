# Image Classification in Keras
How to develop an Object Detection using torch backend.

## Getting Started
### Prerequisites
1. Torch

git clone https://github.com/ultralytics/yolov5

python yolov5/train.py --img 640 --batch 64 --epochs 50 --data ./data/wheat.yaml --cfg yolov5/models/yolov5m.yaml --name tutorial --notest

python yolov5/detect.py --weights runs/train/tutorial/weights/last.pt --img 416 --conf 0.4 --source data/images/test --save-txt
