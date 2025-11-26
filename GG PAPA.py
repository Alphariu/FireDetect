import ee
import geemap
import os
from PIL import Image
import io
import requests
import webbrowser

# ======================================
# 1) INICIALIZACIÓN
# ======================================
ee.Initialize(project="forestprevention")

# ======================================
# 2) CARPETA DE SALIDA
# ======================================
output_folder = r"G:\Mi unidad\Imagenes"
os.makedirs(output_folder, exist_ok=True)

# ======================================
# 3) ÁREA DE ESTUDIO
# ======================================
ROI = ee.Geometry.Rectangle([-108.204675, 29.156477,
                             -108.104675, 29.256477])

# ======================================
# 4) OBTENER IMAGEN LANDSAT CORRECTAMENTE ESCALADA
# ======================================
raw = (
    ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    .filterBounds(ROI)
    .filterDate("2022-05-01", "2022-05-30")
    .first()
)

# Convertir bandas a reflectancia real
image = raw.select(["SR_B4", "SR_B3", "SR_B2"]).multiply(0.0000275).subtract(0.2)

# Escalar para JPG (0-255)
image_255 = image.multiply(255).clamp(0, 255).uint8()

# ======================================
# 5) MAPA INTERACTIVO EN NAVEGADOR
# ======================================
Map = geemap.Map()
Map.centerObject(ROI, 12)
Map.addLayer(image_255, {"bands": ["SR_B4", "SR_B3", "SR_B2"]}, "Landsat RGB")

# Guardar el mapa como HTML
html_path = os.path.join(output_folder, "mapa_incendios.html")
Map.to_html(html_path)

print("Mapa guardado en:", html_path)

# Abrir en navegador
webbrowser.open(html_path)

# ======================================
# 6) DESCARGA DE JPG
# ======================================
thumb_url = image_255.getThumbURL({
    "region": ROI,
    "scale": 30,
    "format": "jpg"
})

print("URL generada:", thumb_url)

response = requests.get(thumb_url)

if response.status_code == 200:
    img = Image.open(io.BytesIO(response.content))
    output_path = os.path.join(output_folder, "imagen_exportada.jpg")
    img.save(output_path, "JPEG")
    print("\nImagen guardada correctamente en:")
    print(output_path)
else:
    print("\nError al descargar la imagen:", response.status_code)
