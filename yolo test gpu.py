import torch
from ultralytics import YOLO

print("CUDA disponible:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU detectada:", torch.cuda.get_device_name(0))

model = YOLO("yolov8n.pt")  # modelo pequeño para probar
results = model("https://ultralytics.com/images/bus.jpg")

print("Predicción completada.")
