# full_dataset_and_train_fire.py
import os
import requests
from ultralytics import YOLO
import cv2
import shutil

# ========================
# 1️⃣ Configuración de rutas
# ========================
dataset_folder = r"C:\Users\solra\Downloads\Base De Datos\forest_fire_dataset_full"
images_train = os.path.join(dataset_folder, "images", "train")
images_val   = os.path.join(dataset_folder, "images", "val")
labels_train = os.path.join(dataset_folder, "labels", "train")
labels_val   = os.path.join(dataset_folder, "labels", "val")
predictions_folder = os.path.join(dataset_folder, "predictions")

for folder in [images_train, images_val, labels_train, labels_val, predictions_folder]:
    os.makedirs(folder, exist_ok=True)

# ========================
# 2️⃣ Descargar imágenes libres desde Pixabay
# ========================
# Algunas URLs de ejemplo de Pixabay (licencia libre) :contentReference[oaicite:0]{index=0}
urls = [
    "https://cdn.pixabay.com/photo/2021/10/31/01/21/forest-fire-6755319_1280.jpg",  # imagen de incendio forestal
    "https://cdn.pixabay.com/photo/2021/08/08/13/25/wildfire-6525008_1280.jpg"     # otra imagen de incendio
]

# Función para descargar imágenes
def download_image(url, save_path):
    resp = requests.get(url, stream=True)
    if resp.status_code == 200:
        with open(save_path, 'wb') as f:
            shutil.copyfileobj(resp.raw, f)
        print(f"Descargado: {save_path}")
    else:
        print(f"ERROR al descargar {url} → código {resp.status_code}")

# Descarga al conjunto de entrenamiento por ahora
for i, url in enumerate(urls):
    ext = os.path.splitext(url)[1]  # por ejemplo .jpg
    save_path = os.path.join(images_train, f"fire_{i}{ext}")
    if not os.path.exists(save_path):
        download_image(url, save_path)

# ========================
# 3️⃣ También puedes usar imágenes de Unsplash (ejemplo) :contentReference[oaicite:1]{index=1}
unsplash_example = "https://images.unsplash.com/photo-1610678186162-c78e6474f69c"  # cambia según la imagen que elijas
save_uns = os.path.join(images_train, "unsplash_fire.jpg")
if not os.path.exists(save_uns):
    download_image(unsplash_example, save_uns)

# ========================
# 4️⃣ Crear archivos .txt vacíos para etiquetas
# ========================
def crear_labels(folder_images, folder_labels):
    for img_name in os.listdir(folder_images):
        if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(folder_labels, label_name)
            if not os.path.exists(label_path):
                with open(label_path, "w") as f:
                    f.write("")
crear_labels(images_train, labels_train)
crear_labels(images_val, labels_val)

# ========================
# 5️⃣ Crear archivo YAML para YOLO
# ========================
yaml_path = os.path.join(dataset_folder, "forest_fire_full.yaml")
yaml_content = f"""
train: {images_train}
val: {images_val}

nc: 1
names: ['forest_fire']
"""
with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())

# ========================
# 6️⃣ Entrenamiento con YOLOv8
# ========================
model = YOLO("yolov8n.pt")
print("🔥 Iniciando entrenamiento...")
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=640,
    batch=4,
    name="forest_fire_full_dataset"
)

# ========================
# 7️⃣ Predicción con el mejor modelo
# ========================
best_model_path = os.path.join("runs", "train", "forest_fire_full_dataset", "weights", "best.pt")
model = YOLO(best_model_path)

for img_name in os.listdir(images_train):
    if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(images_train, img_name)
        results = model.predict(img_path)
        img_pred = results[0].plot()
        save_path = os.path.join(predictions_folder, img_name)
        cv2.imwrite(save_path, img_pred)
        print("Predicción guardada:", save_path)

print("✅ Proceso completo terminado.")