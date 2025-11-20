import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
import torch
import cv2
import time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando dispositivo: {device}")

model = YOLO("yolov8n-pose.pt").to(device)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variables para calcular FPS
fps_counter = 0
start_time = time.time()
fps = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo capturar frame")
            break

        # Usar tracking en lugar de detección simple
        results = model.track(frame, persist=True, device=device, verbose=True)
        
        # Obtener frame anotado
        annotated_frame = results[0].plot()
        
        # Calcular FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:  # Actualizar cada segundo
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
        
        # Mostrar FPS en el frame
        cv2.putText(annotated_frame, f'FPS: {fps:.2f}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Pose Detection + Tracking', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Interrupción manual")
except Exception as e:
    print(f"Error: {e}")
finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"FPS promedio final: {fps:.2f}")
