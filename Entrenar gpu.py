from ultralytics import YOLO
import os

if __name__ == "__main__":
    dataset_yaml = "C:/Users/solra/Downloads/Base de datos gpu/dataset.yaml"
    save_dir = "C:/Users/solra/Downloads/Base de datos gpu/resultados"

    os.makedirs(save_dir, exist_ok=True)

    # Crear modelo YOLOv8 (detector)
    model = YOLO("yolov8n.pt")  # usa la versión nano, rápida para entrenamiento

    # Entrenar
    model.train(
        data=dataset_yaml,      # dataset
        epochs=50,              # número de épocas (ajusta según tu GPU)
        imgsz=640,              # tamaño de las imágenes
        batch=4,                # tamaño de batch (ajusta según tu VRAM)
        device=0,               # usa GPU 0
        project=save_dir,       # carpeta para guardar resultados
        name="fire_detector",   # nombre del experimento
        exist_ok=True           # sobrescribe si ya existe
    )

    print("✅ Entrenamiento finalizado, resultados en:", save_dir)
