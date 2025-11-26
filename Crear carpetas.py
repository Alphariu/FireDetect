import os

def crear_carpetas():
    # Ruta exacta donde quieres tu dataset
    base = r"C:\Users\solra\Downloads\Base De Datos\forest_fire_dataset"
    
    rutas = [
        "images/train/fire",
        "images/train/no_fire",
        "images/val/fire",
        "images/val/no_fire",
        "labels/train",
        "labels/val"
    ]

    for r in rutas:
        path = os.path.join(base, r)
        os.makedirs(path, exist_ok=True)
        print("✔ Carpeta creada:", path)

    print("\n---------------------------------")
    print("Estructura completa creada en:", base)
    print("---------------------------------")
    print("Mete tus imágenes así:\n")
    print("  images/train/fire       -> imágenes CON incendio")
    print("  images/train/no_fire    -> imágenes SIN incendio")
    print("  images/val/fire         -> validación CON incendio")
    print("  images/val/no_fire      -> validación SIN incendio")
    print("---------------------------------")

if __name__ == "__main__":
    crear_carpetas()
