# Blackjack YOLO Detector

Sistema de conteo de cartas en Blackjack usando detección por IA (YOLO) y transmisión en tiempo real.

## Arquitectura

- **OBS Studio** transmite video en vivo vía RTSP a **MediaMTX** (contenedor Docker).
- **MediaMTX** retransmite el stream RTSP.
- **blackjack-detector** (contenedor Docker) consume el stream, detecta cartas con YOLO, aplica el algoritmo Hi-Lo y genera recomendaciones.
- El resultado se muestra en una página web en tiempo real.

```
[OBS/Cámara] --(RTSP)--> [MediaMTX] --(RTSP)--> [blackjack-detector (YOLO+Flask)] --(HTTP/MJPEG)--> [Navegador]
```

## Requisitos

- Docker Desktop o Doker Engine en Linux
- OBS Studio (https://obsproject.com/) u otra fuente RTSP
- Archivo de modelo YOLO entrenado (`best.pt`) en la raiz

## Instalación y uso

1. **Clona el repositorio:**
   ```sh
   git clone https://github.com/Pipe7993/blackjack-ia.git
   cd blackjack-yolo-detector
   ```

2. **Coloca tu modelo YOLO (`best.pt`) en la raíz del proyecto.**

3. **Inicia los servicios:**
   ```sh
   docker compose up --build
   ```

4. **Configura OBS Studio:**
   - Fuente de salida: RTSP
   - URL: `rtsp://localhost:8554/blackjack`
   - Resolución recomendada: 1280x720
   - Codificador: NVENC H.264 (prioriza rendimiento)

5. **Accede a la interfaz web:**
   - Abre [http://http://127.0.0.1:5000/](http://http://127.0.0.1:5000/) en tu navegador.

## Archivos principales

- `blackjack.py`: Código principal (detección, conteo Hi-Lo, servidor Flask).
- `Dockerfile`: Imagen Docker para el detector.
- `docker-compose.yml`: Orquestación de servicios.
- `mediamtx.yml`: Configuración de MediaMTX.
- `requirements.txt`: Dependencias Python.
- `best.pt`: Modelo de IA entrenado.

## Algoritmo Hi-Lo

- Detecta cartas nuevas por frame usando clase y posición.
- Suma/resta al conteo según las reglas Hi-Lo.
- Muestra recomendación visual: **APOSTAR**, **MANTENERSE** o **NEUTRAL**.

