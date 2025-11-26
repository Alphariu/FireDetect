from ultralytics import YOLO

# -------------------------------------------------------------
# 1) CARGAR MODELO BASE (YOLOv8n es ligero y funciona perfecto)
# -------------------------------------------------------------
model = YOLO("yolov8n.pt")  # también puedes usar yolov8s.pt si tienes GPU buena

# -------------------------------------------------------------
# 2) ENTRENAR EL MODELO
# -------------------------------------------------------------
model.train(
    data="C:/Users/solra/Downloads/Base De Datos/forest_fire_dataset/dataset.yaml",  
    epochs=40,              # puedes aumentar hasta 100 si quieres mejor precisión
    imgsz=600,
    batch=8,                # si tienes poca RAM usa 4
    project="C:/Users/solra/Downloads/Base De Datos",  # carpeta donde guardar resultados
    name="forest_fire_training",                       # nombre de la carpeta
    pretrained=True,
)

# -------------------------------------------------------------
# 3) MOSTRAR RESULTADOS (solo imprime la ruta final)
# -------------------------------------------------------------
print("\n🔥 ENTRENAMIENTO COMPLETADO 🔥")
print("Modelo guardado en:")
print("C:/Users/solra/Downloads/Base De Datos/forest_fire_training/weights/best.pt")