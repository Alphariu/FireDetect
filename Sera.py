import os
import shutil
import random

# ==============================
# RUTAS PERSONALIZADAS
# ==============================
BASE = r"C:\Users\solra\Downloads\Base De Datos\forest_fire_dataset"

tree_folder = os.path.join(BASE, "tree")
fire_folder = os.path.join(BASE, "fire")

train_images = os.path.join(BASE, "images", "train")
val_images   = os.path.join(BASE, "images", "val")

train_labels = os.path.join(BASE, "labels", "train")
val_labels   = os.path.join(BASE, "labels", "val")

# Crear todas las carpetas si no existen
for folder in [tree_folder, fire_folder, train_images, val_images, train_labels, val_labels]:
    os.makedirs(folder, exist_ok=True)

# ==============================
# Función para preparar datos
# ==============================
def preparar_clase(source_folder, clase_id):
    print(f"\nProcesando clase: {source_folder}")

    if not os.path.exists(source_folder):
        raise FileNotFoundError(f"❌ No existe la carpeta: {source_folder}")

    images = [f for f in os.listdir(source_folder) if f.lower().endswith((".jpg",".png",".jpeg"))]

    print(f"Encontradas {len(images)} imágenes en {source_folder}")

    random.shuffle(images)

    split = int(len(images) * 0.8)
    train_split = images[:split]
    val_split = images[split:]

    # Procesar entrenamiento
    for img in train_split:
        img_path = os.path.join(source_folder, img)
        shutil.copy(img_path, train_images)

        label_name = img.rsplit(".", 1)[0] + ".txt"
        with open(os.path.join(train_labels, label_name), "w") as f:
            f.write(f"{clase_id} 0.5 0.5 1 1\n")

    # Procesar validación
    for img in val_split:
        img_path = os.path.join(source_folder, img)
        shutil.copy(img_path, val_images)

        label_name = img.rsplit(".", 1)[0] + ".txt"
        with open(os.path.join(val_labels, label_name), "w") as f:
            f.write(f"{clase_id} 0.5 0.5 1 1\n")

    print(f"✔ Clase procesada: {clase_id}")

# ==============================
# Ejecutar preparación
# ==============================
preparar_clase(tree_folder, 0)  # Sin fuego
preparar_clase(fire_folder, 1)  # Con fuego

print("\n🎉 Dataset preparado correctamente en YOLO format.")
