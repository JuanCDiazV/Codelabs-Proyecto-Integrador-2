from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import cv2
import json
import torch
import matplotlib.pyplot as plt
import time


torch.serialization.add_safe_globals([DetectionModel])

modelo = YOLO("yolov8n.pt")

# -----------------------------------------------------
def grabar_video(nombre_salida="video_grabado.mp4", duracion=10):
    print("Iniciando grabación...")

    cam = cv2.VideoCapture(0)
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    grabador = cv2.VideoWriter(nombre_salida, codec, 20.0, (640, 480))

    inicio = time.time()

    while (time.time() - inicio) < duracion:
        ok, frame = cam.read()
        if not ok:
            break

        frame = cv2.resize(frame, (640, 480))
        grabador.write(frame)

        tiempo_restante = duracion - int(time.time() - inicio)
        cv2.putText(frame, f"Grabando: {tiempo_restante}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

        cv2.imshow("Grabando...", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    grabador.release()
    cv2.destroyAllWindows()
    print(f"✓ Video guardado: {nombre_salida}")


def procesar_video(ruta_video, modelo):
    print("\nProcesando video con YOLO...")

    cap = cv2.VideoCapture(ruta_video)
    lista_detecciones = []
    num_frame = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        resultados = modelo(frame, verbose=False)

        datos_frame = {
            "frame": num_frame,
            "detecciones": []
        }

        for res in resultados:
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                nombre_clase = res.names[cls]

                datos_frame["detecciones"].append({
                    "clase": nombre_clase,
                    "confianza": round(conf, 2),
                    "bbox": [round(x1), round(y1), round(x2), round(y2)]
                })

        lista_detecciones.append(datos_frame)
        num_frame += 1

    cap.release()
    print(f"✓ Frames procesados: {num_frame}")
    return lista_detecciones



def guardar_json(data, archivo="detecciones.json"):
    with open(archivo, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ JSON guardado como: {archivo}")



def generar_grafico(detecciones):
    frames = []
    personas = []

    for info in detecciones:
        total = sum(1 for d in info["detecciones"] if d["clase"] == "person")
        frames.append(info["frame"])
        personas.append(total)

    plt.figure(figsize=(12, 6))
    plt.plot(frames, personas, marker="o", linestyle="-", linewidth=2)
    plt.xlabel("Frame")
    plt.ylabel("Número de Personas")
    plt.title("Detección de Personas por Frame (YOLO)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafico_personas.png", dpi=300)
    plt.show()


    print("\n" + "=" * 50)
    print("RESUMEN DEL VIDEO")
    print(f"Frames procesados: {len(frames)}")
    print(f"Promedio de personas: {sum(personas)/len(personas):.2f}")
    print(f"Máximo detectado: {max(personas)}")
    print(f"Detecciones totales: {sum(len(f['detecciones']) for f in detecciones)}")
    print("=" * 50)



def procesar_imagen(ruta_img, modelo):
    print(f"\nProcesando imagen: {ruta_img} ...")

    resultado = modelo(ruta_img)

    # Guardar imagen con detecciones
    resultado[0].save(ruta_img.replace(".jpg", "_detectada.jpg"))

    print(f"✓ Imagen guardada como: {ruta_img.replace('.jpg', '_detectada.jpg')}")



if __name__ == "__main__":

    archivo_video = "video_grabado.mp4"

  
    grabar_video(archivo_video, duracion=10)

    
    detecciones = procesar_video(archivo_video, modelo)

   
    guardar_json(detecciones)

    
    generar_grafico(detecciones)

    
    procesar_imagen("mesa.jpg", modelo)
    procesar_imagen("perros.jpg", modelo)
