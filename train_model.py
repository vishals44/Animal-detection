from ultralytics import YOLO
from multiprocessing import freeze_support

def main():

    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=200,
        imgsz=640,
        device=0,
        workers=0,
        batch=8,

        # Data augmentation parameters
        flipud=0.5,
        fliplr=0.5,
        degrees=15,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )

if __name__ == "__main__":
    freeze_support()
    main()