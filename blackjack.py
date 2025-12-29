import cv2
import time
import numpy as np
from ultralytics import YOLO
from flask import Flask, Response
import os

MODEL_PATH = "best.pt"
RTSP_URL = "rtsp://mediamtx:8554/blackjack"

FRAME_W, FRAME_H = 1280, 720  
CONF_TH = 0.6

app = Flask(__name__)

print("Cargando modelo YOLO...")
model = YOLO(MODEL_PATH)
print("Modelo cargado")

conteo_acumulado = 0
cartas_vistas = set()  

#  Conteo Blackjack Hi - Lo
def contar_cartas(result):
    global conteo_acumulado, cartas_vistas
    conteo_frame = 0
    cartas = []
    cartas_actuales = set()

    for box in result.boxes:
        cls = model.names[int(box.cls)]
        conf = float(box.conf)

        if conf < CONF_TH:
            continue

        if cls == "cuttingcard":
            continue

        # Usar clase y posición aproximada para identificar la carta
        x, y, w, h = map(int, box.xywh[0])
        carta_id = (cls, x // 20, y // 20)  
        cartas.append((cls, conf))
        cartas_actuales.add(carta_id)

    # evitar doble conteo
    nuevas_cartas = cartas_actuales - cartas_vistas

    # reglas de conteo Hi-Lo
    for carta_id in nuevas_cartas:
        cls = carta_id[0]
        if cls in ["2", "3", "4", "5", "6"]:
            conteo_frame += 1
        elif cls in ["10", "J", "Q", "K", "A"]:
            conteo_frame -= 1

    cartas_vistas = cartas_actuales
    conteo_acumulado += conteo_frame
    return cartas, conteo_frame, conteo_acumulado

# ================= TRANSMISION =================
def generate_frames():
    cap = cv2.VideoCapture(RTSP_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    frame_skip = 2  
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(1)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        frame_idx += 1
        if frame_idx % (frame_skip + 1) != 0:
            continue

        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        results = model(frame, verbose=False)[0]

        cartas, frame_count, total = contar_cartas(results)

        annotated = results.plot()

        y = 25
        for c, conf in cartas:
            cv2.putText(
                annotated,
                f"{c} ({conf:.2f})",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            y += 22

        cv2.putText(
            annotated,
            f"Frame: {frame_count}",
            (10, FRAME_H - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Total: {total}",
            (10, FRAME_H - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        # recomendacion basada en conteo Hi-Lo
        if total >= 2:
            recomendacion = "APOSTAR"
            color = (0, 255, 0)
        elif total <= 0:
            recomendacion = "MANTENERSE"
            color = (0, 0, 255)
        else:
            recomendacion = "NEUTRAL"
            color = (255, 255, 0)
        rec_x, rec_y, rec_w, rec_h = FRAME_W - 370, 20, 340, 50
        overlay = annotated.copy()
        cv2.rectangle(overlay, (rec_x, rec_y), (rec_x + rec_w, rec_y + rec_h), color, -1)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)
        cv2.putText(
            annotated,
            f"{recomendacion}",
            (rec_x + 20, rec_y + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95] 
        _, buffer = cv2.imencode(".jpg", annotated, encode_param)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

@app.route("/")
def index():
    return """
    <h2 style='font-family:sans-serif;'>Blackjack YOLO Detector</h2>
    <img src='/video_feed' style='width:50vw; max-width:640px; height:auto; border:2px solid #333; box-shadow:0 0 10px #000;'>
    """

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
