import os
from ultralytics import YOLO

# Ruta del modelo entrenado
model_path = "C:/Users/solra/Downloads/Base De Datos/forest_fire_training2/weights/best.pt"
model = YOLO(model_path)

# Carpeta donde están las imágenes de test
test_folder = "C:/Users/solra/Downloads/Base De Datos/test"

# Carpeta donde se guardarán las predicciones
output_folder = "C:/Users/solra/Downloads/Base De Datos/predictions_all"
os.makedirs(output_folder, exist_ok=True)

# Extensiones permitidas
extensiones = (".jpg", ".jpeg", ".png")

print("Procesando imágenes...")

for file in os.listdir(test_folder):
    if file.lower().endswith(extensiones):
        img_path = os.path.join(test_folder, file)

        print(f" -> Analizando: {file}")

        # Procesar la imagen
        results = model(img_path)

        # Guardar
        save_path = os.path.join(output_folder, file)
        results[0].save(save_path)

print("✔ Listo microbio, todas las predicciones fueron generadas.")
print(f"Se guardaron en: {output_folder}")
