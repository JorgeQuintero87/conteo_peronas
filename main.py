"""
Conteo de personas por cruce de dos líneas virtuales.

Uso:
    python main.py                  # Cámara web (índice 0)
    python main.py --source 1       # Cámara web (índice 1)
    python main.py --source video.mp4

Controles:
    q / ESC  - Salir
    r        - Reiniciar conteo
    l        - Redibujar líneas
"""

import argparse
import sys
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO


# ──────────────────────────────────────────────
# Geometría
# ──────────────────────────────────────────────

def _side(line, point):
    """
    Devuelve el signo del producto vectorial (qué lado del segmento
    está el punto). Positivo o negativo según el lado.
    """
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def crossed(line, p_prev, p_curr):
    """True si el movimiento de p_prev → p_curr cruza la línea."""
    s_prev = _side(line, p_prev)
    s_curr = _side(line, p_curr)
    return s_prev * s_curr < 0  # signos opuestos → hubo cruce


# ──────────────────────────────────────────────
# Selector de líneas (mouse)
# ──────────────────────────────────────────────

class LineSelector:
    """
    Permite al usuario dibujar dos líneas en la imagen haciendo
    click en dos puntos por línea.
    """

    WIN = "Selecciona lineas  |  2 clicks por linea  |  ESC para cancelar"

    def __init__(self, frame):
        self.frame = frame.copy()
        self.lines = []          # lista de líneas completas [(p1,p2), ...]
        self._pts = []           # puntos del trazado actual
        self._done = False
        self._cancelled = False

    def _draw(self, tmp):
        colors = [(0, 0, 255), (255, 80, 0)]   # rojo, azul-naranja
        labels = ["L1", "L2"]
        for i, (p1, p2) in enumerate(self.lines):
            c = colors[i]
            cv2.line(tmp, p1, p2, c, 2)
            cv2.circle(tmp, p1, 5, c, -1)
            cv2.circle(tmp, p2, 5, c, -1)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(tmp, labels[i], (mid[0] + 6, mid[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        # punto suelto esperando segundo click
        if self._pts:
            cv2.circle(tmp, self._pts[0], 5, (0, 255, 0), -1)

    def _on_mouse(self, event, x, y, flags, param):
        if self._done or len(self.lines) == 2:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pts.append((x, y))
            if len(self._pts) == 2:
                self.lines.append((self._pts[0], self._pts[1]))
                self._pts = []
                if len(self.lines) == 2:
                    self._done = True

    def run(self):
        cv2.namedWindow(self.WIN)
        cv2.setMouseCallback(self.WIN, self._on_mouse)
        idx_names = ["LINEA 1 (roja)", "LINEA 2 (azul-naranja)"]
        while not self._done:
            tmp = self.frame.copy()
            self._draw(tmp)
            # Instrucciones dinámicas
            idx = len(self.lines)
            if idx < 2:
                n_pts = len(self._pts)
                msg = (f"Haz click en el punto {n_pts + 1}/2 de la {idx_names[idx]}"
                       if n_pts == 0
                       else f"Haz click en el punto 2/2 de la {idx_names[idx]}")
                cv2.putText(tmp, msg, (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(tmp, msg, (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
            cv2.imshow(self.WIN, tmp)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord('q')):
                self._cancelled = True
                break
        cv2.destroyWindow(self.WIN)
        return None if self._cancelled else self.lines


# ──────────────────────────────────────────────
# Contador principal
# ──────────────────────────────────────────────

class PeopleCrossingCounter:
    """
    Detecta personas con YOLOv8 + ByteTrack y cuenta solo
    las que cruzan ambas líneas virtuales (están en movimiento).
    """

    HISTORY_LEN = 40        # cuántos puntos guardar de la trayectoria
    MIN_DISPLACEMENT = 15   # píxeles mínimos de desplazamiento total para
                            # confirmar que la persona se mueve

    def __init__(self, source, model_path="yolov8n.pt"):
        self.source = source
        self.model = YOLO(model_path)

        # Estado de tracking
        self.history: dict[int, list] = defaultdict(list)
        self.crossed_l1: set[int] = set()
        self.crossed_l2: set[int] = set()
        self.counted: set[int] = set()
        self.count_l1_to_l2 = 0   # cruzaron L1 → L2
        self.count_l2_to_l1 = 0   # cruzaron L2 → L1

        self.line1 = None
        self.line2 = None

    # ── Helpers ──────────────────────────────

    def _reset_count(self):
        self.history.clear()
        self.crossed_l1.clear()
        self.crossed_l2.clear()
        self.counted.clear()
        self.count_l1_to_l2 = 0
        self.count_l2_to_l1 = 0

    def _is_moving(self, track_id):
        hist = self.history[track_id]
        if len(hist) < 4:
            return False
        dx = hist[-1][0] - hist[0][0]
        dy = hist[-1][1] - hist[0][1]
        return (dx ** 2 + dy ** 2) ** 0.5 >= self.MIN_DISPLACEMENT

    def _update_crossings(self, track_id):
        hist = self.history[track_id]
        if len(hist) < 2 or track_id in self.counted:
            return
        if not self._is_moving(track_id):
            return

        p_prev, p_curr = hist[-2], hist[-1]

        if crossed(self.line1, p_prev, p_curr):
            self.crossed_l1.add(track_id)

        if crossed(self.line2, p_prev, p_curr):
            self.crossed_l2.add(track_id)

        if track_id in self.crossed_l1 and track_id in self.crossed_l2:
            self.counted.add(track_id)
            # dirección: ¿venía de L1 o de L2?
            first_cross_l1 = track_id in self.crossed_l1
            first_cross_l2 = track_id in self.crossed_l2
            # Inferir dirección mirando qué línea cruzó "más atrás"
            # (buscamos el primer cruce en la historia)
            direction = self._infer_direction(track_id)
            if direction == "l1_to_l2":
                self.count_l1_to_l2 += 1
            else:
                self.count_l2_to_l1 += 1

    def _infer_direction(self, track_id):
        """Determina si la persona viajó L1→L2 o L2→L1."""
        hist = self.history[track_id]
        # Buscamos el primer cruce en la historia completa
        first_l1 = None
        first_l2 = None
        for i in range(1, len(hist)):
            if first_l1 is None and crossed(self.line1, hist[i - 1], hist[i]):
                first_l1 = i
            if first_l2 is None and crossed(self.line2, hist[i - 1], hist[i]):
                first_l2 = i
        if first_l1 is not None and first_l2 is not None:
            return "l1_to_l2" if first_l1 < first_l2 else "l2_to_l1"
        return "l1_to_l2"

    # ── Dibujo ───────────────────────────────

    def _draw_lines(self, frame):
        colors = [(0, 0, 255), (255, 80, 0)]
        labels = ["L1", "L2"]
        for line, c, lbl in zip([self.line1, self.line2], colors, labels):
            if line:
                p1, p2 = line
                cv2.line(frame, p1, p2, c, 2)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                cv2.putText(frame, lbl, (mid[0] + 6, mid[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)

    def _draw_hud(self, frame):
        total = self.count_l1_to_l2 + self.count_l2_to_l1
        lines_hud = [
            f"Total contados : {total}",
            f"L1 -> L2       : {self.count_l1_to_l2}",
            f"L2 -> L1       : {self.count_l2_to_l1}",
            "",
            "r = reiniciar  l = nueva lineas  q = salir",
        ]
        x0, y0, pad = 10, 10, 8
        line_h = 26
        box_h = len(lines_hud) * line_h + pad * 2
        box_w = 350
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, txt in enumerate(lines_hud):
            if not txt:
                continue
            color = (255, 255, 255) if i < 3 else (180, 180, 180)
            cv2.putText(frame, txt,
                        (x0 + pad, y0 + pad + (i + 1) * line_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    def _draw_tracks(self, frame, boxes, track_ids):
        for box, tid in zip(boxes, track_ids):
            x, y, w, h = box
            cx, cy = int(x), int(y + h / 2)

            # Color según estado
            if tid in self.counted:
                color = (0, 200, 100)   # verde: ya contado
            elif tid in self.crossed_l1 or tid in self.crossed_l2:
                color = (0, 200, 255)   # amarillo: cruzó una línea
            else:
                color = (200, 200, 200)  # gris: sin cruce aún

            # Caja
            cv2.rectangle(frame,
                          (int(x - w / 2), int(y - h / 2)),
                          (int(x + w / 2), int(y + h / 2)),
                          color, 2)
            cv2.putText(frame, f"#{tid}", (int(x - w / 2), int(y - h / 2) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # Trayectoria
            hist = self.history[tid]
            for i in range(1, len(hist)):
                alpha = i / len(hist)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(frame, hist[i - 1], hist[i], c, 2)

            # Punto actual
            cv2.circle(frame, (cx, cy), 4, color, -1)

    # ── Loop principal ────────────────────────

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[ERROR] No se pudo abrir la fuente: {self.source}")
            sys.exit(1)

        ret, first_frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el primer frame.")
            cap.release()
            sys.exit(1)

        # Selección inicial de líneas
        lines = LineSelector(first_frame).run()
        if lines is None:
            print("Cancelado por el usuario.")
            cap.release()
            return
        self.line1, self.line2 = lines

        WIN = "Conteo de Personas"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                # Fin del video → reiniciar
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # ── Detección + tracking ──────────
            results = self.model.track(
                frame,
                persist=True,
                classes=[0],       # solo "person"
                verbose=False,
                tracker="bytetrack.yaml",
            )

            boxes_data = results[0].boxes
            if boxes_data.id is not None:
                boxes = boxes_data.xywh.cpu().numpy()
                track_ids = boxes_data.id.int().cpu().numpy()

                for box, tid in zip(boxes, track_ids):
                    x, y, w, h = box
                    cx, cy = int(x), int(y + h / 2)

                    hist = self.history[tid]
                    hist.append((cx, cy))
                    if len(hist) > self.HISTORY_LEN:
                        hist.pop(0)

                    self._update_crossings(tid)

                self._draw_tracks(frame, boxes, track_ids)

            self._draw_lines(frame)
            self._draw_hud(frame)

            cv2.imshow(WIN, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord('r'):
                self._reset_count()
                print("[INFO] Conteo reiniciado.")
            elif key == ord('l'):
                # Redibujar líneas sobre el frame actual
                lines = LineSelector(frame).run()
                if lines:
                    self.line1, self.line2 = lines
                    self._reset_count()
                    print("[INFO] Líneas actualizadas y conteo reiniciado.")

        cap.release()
        cv2.destroyAllWindows()
        total = self.count_l1_to_l2 + self.count_l2_to_l1
        print(f"\n── Resumen final ──────────────────────────")
        print(f"  Total contadas  : {total}")
        print(f"  L1 → L2         : {self.count_l1_to_l2}")
        print(f"  L2 → L1         : {self.count_l2_to_l1}")
        print(f"───────────────────────────────────────────")


# ──────────────────────────────────────────────
# Punto de entrada
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Conteo de personas por cruce de dos líneas virtuales.")
    parser.add_argument(
        "--source", default="0",
        help="Índice de cámara (0,1,...) o ruta a un archivo de video. "
             "Por defecto: 0 (cámara web).")
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="Modelo YOLO a usar (yolov8n.pt, yolov8s.pt, ...). "
             "Por defecto: yolov8n.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Si --source es un número entero, convertirlo
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    counter = PeopleCrossingCounter(source=source, model_path=args.model)
    counter.run()
