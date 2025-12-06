import cv2
import matplotlib.pyplot as plt
from mtcnn.mtcnn import MTCNN
from time import time

# Función para medir el tiempo de inferencia y procesar la imagen
def medir_tiempos_inferencia(detector, img_rgb):
    tiempos = []
    for _ in range(5):
        t0 = time()
        res = detector.detect_faces(img_rgb)
        t1 = time()
        tiempos.append((t1 - t0) * 1000)
    tiempo_promedio = sum(tiempos) / 5
    return res, tiempo_promedio

# Función para aplicar la censura en los rostros detectados
def aplicar_censura(blur_img, rostros):
    for r in rostros:
        x, y, w, h = r['box']
        rostro = blur_img[y:y+h, x:x+w]
        if rostro.size > 0:
            blur_img[y:y+h, x:x+w] = cv2.GaussianBlur(rostro, (51, 51), 30)
    return blur_img

# Función para visualizar los resultados
def mostrar_resultados(img_rgb, res, blur_img):
    vis = img_rgb.copy()

    for r in res:
        x, y, w, h = r['box']
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0,255,0), 2)
        for (px, py) in r['keypoints'].values():
            cv2.circle(vis, (px, py), 3, (255,0,0), -1)

    plt.figure(figsize=(14,6))

    # Mostrar la imagen con las detecciones de puntos rojos
    plt.subplot(1,2,1)
    plt.title("Detección puntos rojos")
    plt.imshow(vis)
    plt.axis("off")

    # Mostrar la imagen con censura aplicada
    plt.subplot(1,2,2)
    plt.title("Rostros con censura")
    plt.imshow(blur_img)
    plt.axis("off")

    plt.show()

# Función principal para procesar la imagen
def procesar_imagen(ruta_img):
    img = cv2.imread(ruta_img)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    detector = MTCNN()

    # Medir el tiempo de inferencia
    rostros, tiempo_promedio = medir_tiempos_inferencia(detector, img_rgb)
    print(f"Tiempo promedio de inferencia: {tiempo_promedio:.2f} ms")

    # Mostrar cantidad de rostros detectados por umbral de confianza
    umbrales = [0.95]
    print("Rostros detectados por umbral:")
    for thr in umbrales:
        print(f" - {thr}: {sum(r['confidence'] >= thr for r in rostros)}")

    # Aplicar censura sobre los rostros detectados
    blur_img = img_rgb.copy()
    blur_img = aplicar_censura(blur_img, rostros)

    # Mostrar los resultados
    mostrar_resultados(img_rgb, rostros, blur_img)

# Procesar las imágenes de ejemplo
imagenes = ["Persona_sola.jpeg", "rostro_parcial.jpeg", "Varios_rostros.jpeg"]
for imagen in imagenes:
    procesar_imagen(imagen)
