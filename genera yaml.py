import os

# Ruta donde quieres crear el dataset.yaml
yaml_path = r"C:\Users\solra\Downloads\Base De Datos\forest_fire_dataset\dataset.yaml"

contenido = """
train: images/train
val: images/val

nc: 2
names: ["no_fire", "fire"]
"""

# Crear archivo
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(contenido)

print(f"Archivo dataset.yaml creado en:\n{yaml_path}")
