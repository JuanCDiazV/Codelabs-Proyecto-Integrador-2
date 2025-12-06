from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import time
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import numpy as np


torch.serialization.add_safe_globals([DetectionModel])


weights = SSD300_VGG16_Weights.DEFAULT
model_ssd = ssd300_vgg16(weights=weights).eval()
preprocess = weights.transforms()
model_yolo = YOLO("yolov8n.pt")

imagenes = ["mesa.jpeg", "nochero.jpeg", "tabla.jpg"]



def detectar_ssd(img):
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        t0 = time.time()
        out = model_ssd(x)[0]
        t1 = time.time()
    return out, t1 - t0


def detectar_yolo(path):
    t0 = time.time()
    results = model_yolo(path, verbose=False)
    t1 = time.time()
    return results[0], t1 - t0


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = boxA_area + boxB_area - interArea
    if union == 0:
        return 0.0

    return interArea / union


def calcular_iou_promedio(boxes_ssd, boxes_yolo):
    if len(boxes_ssd) == 0 or len(boxes_yolo) == 0:
        return 0.0

    ious = []
    for s_box in boxes_ssd:
        s_box = s_box.tolist()
        mejor_iou = 0
        for y_box in boxes_yolo:
            y_box = y_box.xyxy[0].tolist()
            mejor_iou = max(mejor_iou, iou(s_box, y_box))
        ious.append(mejor_iou)

    return sum(ious) / len(ious)


def mostrar_y_guardar(nombre, img, out_ssd, tiempo_ssd, result_yolo, tiempo_yolo):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

   
    boxes_ssd, labels_ssd, scores_ssd = (
        out_ssd["boxes"],
        out_ssd["labels"],
        out_ssd["scores"],
    )
    cats = weights.meta["categories"]

    ax1.imshow(img)
    ax1.set_title(f"SSD300\nTiempo: {tiempo_ssd:.4f}s")

    for box, lab, sc in zip(boxes_ssd, labels_ssd, scores_ssd):
        if sc > 0.5:
            x1, y1, x2, y2 = box.tolist()
            ax1.add_patch(
                patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="red", facecolor="none"
                )
            )
            ax1.text(
                x1,
                y1 - 5,
                f"{cats[int(lab)]}: {sc:.2f}",
                color="white",
                fontsize=10,
                bbox=dict(facecolor="red", alpha=0.7),
            )
    ax1.axis("off")

   
    img_yolo = result_yolo.plot()
    ax2.imshow(img_yolo[:, :, ::-1])
    ax2.set_title(f"YOLOv8n\nTiempo: {tiempo_yolo:.4f}s")
    ax2.axis("off")

    plt.tight_layout()
    plt.savefig(f"comparacion_{nombre}.png", dpi=300, bbox_inches="tight")
    plt.close()



for ruta in imagenes:
    print("\n===========================================")
    print(f"Procesando imagen: {ruta}")
    print("===========================================")

    img = Image.open(ruta).convert("RGB")

  
  
    out_ssd, t_ssd = detectar_ssd(img)
    boxes_ssd = [b for b, sc in zip(out_ssd["boxes"], out_ssd["scores"]) if sc > 0.5]
    num_ssd = len(boxes_ssd)

    
    out_yolo, t_yolo = detectar_yolo(ruta)
    boxes_yolo = out_yolo.boxes
    num_yolo = len(boxes_yolo)

    iou_avg = calcular_iou_promedio(boxes_ssd, boxes_yolo)

    nombre_salida = ruta.split(".")[0]
    mostrar_y_guardar(nombre_salida, img, out_ssd, t_ssd, out_yolo, t_yolo)

   
    print(f"Tiempo SSD300: {t_ssd:.4f} s")
    print(f"Tiempo YOLOv8n: {t_yolo:.4f} s")
    print(f"→ Más rápido: {'SSD300' if t_ssd < t_yolo else 'YOLO'}")

    print(f"\nObjetos detectados:")
    print(f"  SSD300: {num_ssd}")
    print(f"  YOLOv8n: {num_yolo}")
    print(f"→ Más detecciones: {'SSD300' if num_ssd > num_yolo else 'YOLO'}")

    print(f"\nIoU promedio entre SSD y YOLO: {iou_avg:.4f}")
    print("(0 = sin coincidencia, 1 = cajas idénticas)")

print("\n✨ Proceso completado con métricas en terminal y figuras guardadas.")
