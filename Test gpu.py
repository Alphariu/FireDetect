from ultralytics import YOLO
import os
from PIL import Image
import cv2  # para la conversión de color

if __name__ == "__main__":
    model_path = "C:/Users/solra/Downloads/Base de datos gpu/resultados/fire_detector/weights/best.pt"
    model = YOLO(model_path)

    test_images_dir = "C:/Users/solra/Downloads/Base de datos gpu/test_images"
    resultados_dir = "C:/Users/solra/Downloads/Base de datos gpu/resultados/test_output"
    os.makedirs(resultados_dir, exist_ok=True)

    for img_file in os.listdir(test_images_dir):
        if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(test_images_dir, img_file)
            
            # Predicción
            results = model.predict(img_path, device=0, imgsz=640)
            
            # Obtener la imagen con cajas y convertir BGR -> RGB
            img_with_boxes = results[0].plot()
            img_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)

            # Guardar con PIL
            save_path = os.path.join(resultados_dir, img_file)
            Image.fromarray(img_rgb).save(save_path)

            # Revisar detecciones
            detections = results[0].boxes.cls
            if len(detections) == 0:
                print(f"{img_file}: No hay fuego ❌")
            else:
                fuego_detectado = any(int(cls) == 0 for cls in detections)
                if fuego_detectado:
                    print(f"{img_file}: Fuego detectado 🔥")
                else:
                    print(f"{img_file}: No hay fuego ❌")
