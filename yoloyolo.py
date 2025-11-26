# yolo_forest_fire_ready.py
import os
from ultralytics import YOLO
import cv2

# ========================
# 1️⃣ Configuración de rutas
# ========================
dataset_folder = r"C:\Users\solra\Downloads\Base De Datos\forest_fire_dataset"
images_train = os.path.join(dataset_folder, "images", "train")
images_val   = os.path.join(dataset_folder, "images", "val")
labels_train = os.path.join(dataset_folder, "labels", "train")
labels_val   = os.path.join(dataset_folder, "labels", "val")
predictions_folder = os.path.join(dataset_folder, "predictions")
yaml_path = os.path.join(dataset_folder, "forest_fire.yaml")

# Crear carpetas automáticamente
for folder in [images_train, images_val, labels_train, labels_val, predictions_folder]:
    os.makedirs(folder, exist_ok=True)

print("✅ Carpetas creadas correctamente.")

# ========================
# 2️⃣ Crear archivos .txt vacíos para etiquetas
# ========================
def crear_labels(folder_images, folder_labels):
    for img_name in os.listdir(folder_images):
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(folder_labels, label_name)
            if not os.path.exists(label_path):
                with open(label_path, "w") as f:
                    f.write("")  # vacío al inicio

crear_labels(images_train, labels_train)
crear_labels(images_val, labels_val)
print("✅ Archivos de etiquetas vacíos creados.")

# ========================
# 3️⃣ Crear YAML automáticamente
# ========================
yaml_content = f"""
train: {images_train.replace(os.sep, '/')}
val:   {images_val.replace(os.sep, '/')}

nc: 1
names: ['forest_fire']
"""
with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())
print(f"✅ Archivo YAML creado: {yaml_path}")

# ========================
# 4️⃣ Entrenamiento YOLOv8
# ========================
model = YOLO("yolov8n.pt")  # modelo ligero preentrenado

print("🔥 Iniciando entrenamiento...")
model.train(
    data=yaml_path,
    epochs=50,   # puedes reducir a 10-20 para pruebas rápidas
    imgsz=640,
    batch=4,
    name="forest_fire_model"
)

# ========================
# 5️⃣ Predicciones con el modelo entrenado
# ========================
best_model_path = os.path.join("runs", "train", "forest_fire_model", "weights", "best.pt")
if os.path.exists(best_model_path):
    model = YOLO(best_model_path)
    print("✅ Modelo cargado correctamente.")
else:
    print("⚠️ best.pt no encontrado. Se usará el modelo preentrenado YOLOv8n.")
    model = YOLO("yolov8n.pt")

for img_name in os.listdir(images_val):
    if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(images_val, img_name)
        results = model.predict(img_path)
        img_pred = results[0].plot()
        save_path = os.path.join(predictions_folder, img_name)
        cv2.imwrite(save_path, img_pred)
        print(f"Predicción guardada: {save_path}")

print("✅ Entrenamiento y predicciones completadas.")