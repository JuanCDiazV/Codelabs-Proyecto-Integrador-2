from ultralytics import YOLO


model = YOLO("yolov8n.pt")


imagenes = ["mesa.jpeg", "nochero.jpeg", "tabla.jpg"]


for img in imagenes:
    print(f"\nProcesando: {img}")
    results = model(img)
    results.show()   # Muestra la ventana con las detecciones
