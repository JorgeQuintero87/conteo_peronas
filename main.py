"""
Conteo de personas por cruce de dos líneas virtuales.
Versión robusta para escenas con muchas personas.

Mejoras sobre v1:
  - BoT-SORT con mayor buffer (recupera IDs tras oclusión)
  - Zona de exclusión (buffer) a ambos lados de cada línea
  - Confirmación multi-frame del cruce (evita falsos por intercambio de IDs)
  - Edad mínima de track antes de procesar
  - Compensación de movimiento global (GMC) para cámaras móviles

Uso:
    python main.py                        # cámara web
    python main.py --source video.mp4
    python main.py --source 0 --model yolov8s.pt

Controles en tiempo real:
    r       → reiniciar conteo
    l       → redibujar líneas sobre el frame actual
    q / ESC → salir
"""

import argparse
import sys
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
# Parámetros de robustez
# ─────────────────────────────────────────────────────────────────────────────

BUFFER_DISTANCE    = 25   # px  │ zona neutra a cada lado de la línea
CROSS_CONFIRM_FRAMES = 4  # frames│ frames consecutivos al nuevo lado para confirmar cruce
MIN_TRACK_AGE      = 8    # frames│ no procesar tracks muy nuevos (pueden ser falsos)
MIN_DISPLACEMENT   = 18   # px  │ desplazamiento mínimo acumulado → persona en movimiento
HISTORY_LEN        = 50   # pts │ longitud máxima de la trayectoria visual


# ─────────────────────────────────────────────────────────────────────────────
# Geometría
# ─────────────────────────────────────────────────────────────────────────────

def _signed_dist(line, point):
    """Distancia con signo del punto a la recta definida por los extremos de line."""
    (x1, y1), (x2, y2) = line
    px, py = point
    dx, dy = x2 - x1, y2 - y1
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-9:
        return 0.0
    return (dy * px - dx * py + x2 * y1 - y2 * x1) / length


def _definitive_side(line, point, buffer):
    """
    +1  → punto claramente al lado positivo (más allá del buffer)
    -1  → punto claramente al lado negativo
     0  → dentro de la zona de buffer (incertidumbre)
    """
    d = _signed_dist(line, point)
    if d > buffer:
        return 1
    if d < -buffer:
        return -1
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# Selector interactivo de líneas
# ─────────────────────────────────────────────────────────────────────────────

class LineSelector:
    WIN = "Selecciona lineas  |  2 clicks por linea  |  ESC para cancelar"
    COLORS = [(0, 0, 255), (255, 80, 0)]   # rojo, azul-naranja

    def __init__(self, frame):
        self.frame      = frame.copy()
        self.lines      = []
        self._pts       = []
        self._done      = False
        self._cancelled = False

    # ── dibujo ──────────────────────────────────────────────────────────────

    def _draw(self, canvas):
        for i, (p1, p2) in enumerate(self.lines):
            c = self.COLORS[i]
            # buffer zone semi-transparente
            overlay = canvas.copy()
            cv2.line(overlay, p1, p2, c, BUFFER_DISTANCE * 2)
            cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0, canvas)
            # línea principal
            cv2.line(canvas, p1, p2, c, 2)
            cv2.circle(canvas, p1, 5, c, -1)
            cv2.circle(canvas, p2, 5, c, -1)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(canvas, f"L{i+1}", (mid[0] + 6, mid[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        if self._pts:
            cv2.circle(canvas, self._pts[0], 6, (0, 255, 0), -1)

    # ── mouse ────────────────────────────────────────────────────────────────

    def _on_mouse(self, event, x, y, flags, _):
        if self._done or len(self.lines) == 2:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pts.append((x, y))
            if len(self._pts) == 2:
                self.lines.append((self._pts[0], self._pts[1]))
                self._pts = []
                if len(self.lines) == 2:
                    self._done = True

    # ── run ──────────────────────────────────────────────────────────────────

    def run(self):
        idx_names = ["LINEA 1 (roja)", "LINEA 2 (naranja)"]
        cv2.namedWindow(self.WIN)
        cv2.setMouseCallback(self.WIN, self._on_mouse)

        while not self._done:
            canvas = self.frame.copy()
            self._draw(canvas)

            idx = len(self.lines)
            if idx < 2:
                n   = len(self._pts)
                msg = (f"Click en punto {n+1}/2 de {idx_names[idx]}"
                       if n == 0
                       else f"Click en punto 2/2 de {idx_names[idx]}")
                cv2.putText(canvas, msg, (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(canvas, msg, (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)

            cv2.imshow(self.WIN, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord('q')):
                self._cancelled = True
                break

        cv2.destroyWindow(self.WIN)
        return None if self._cancelled else self.lines


# ─────────────────────────────────────────────────────────────────────────────
# Estado de cruce por línea  (máquina de estados simple)
# ─────────────────────────────────────────────────────────────────────────────

def _new_line_state():
    return {
        'confirmed_side' : 0,   # lado estable del track  (0 = no definido aún)
        'candidate_side' : 0,   # lado candidato al cruce
        'candidate_count': 0,   # frames consecutivos en el lado candidato
        'crossed'        : False,
    }


def _update_line_state(state, line, point):
    """
    Actualiza el estado y devuelve True justo cuando se confirma un cruce.

    Lógica:
      1. Si el punto está en la zona de buffer → no hacer nada.
      2. Si 'confirmed_side' aún no está definido → establecerlo.
      3. Si el punto sigue al mismo lado → resetear candidato.
      4. Si el punto está al lado opuesto → acumular frames candidatos.
      5. Si los frames candidatos alcanzan CROSS_CONFIRM_FRAMES → cruce confirmado.
    """
    if state['crossed']:
        return False

    side = _definitive_side(line, point, BUFFER_DISTANCE)
    if side == 0:
        return False   # zona de buffer: incertidumbre, ignorar

    if state['confirmed_side'] == 0:
        state['confirmed_side'] = side
        return False

    if side == state['confirmed_side']:
        # Mismo lado confirmado → resetear candidato
        state['candidate_side']  = 0
        state['candidate_count'] = 0
        return False

    # ── lado opuesto al confirmado ────────────────────────────────────────
    if side == state['candidate_side']:
        state['candidate_count'] += 1
    else:
        state['candidate_side']  = side
        state['candidate_count'] = 1

    if state['candidate_count'] >= CROSS_CONFIRM_FRAMES:
        state['crossed']         = True
        state['confirmed_side']  = side
        return True   # ← cruce definitivamente confirmado

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Contador principal
# ─────────────────────────────────────────────────────────────────────────────

class PeopleCrossingCounter:

    def __init__(self, source, model_path="yolov8n.pt", tracker_cfg="tracker.yaml"):
        self.source      = source
        self.model       = YOLO(model_path)
        self.tracker_cfg = tracker_cfg

        self.line1 = None
        self.line2 = None

        # Estado por track_id
        self.history     : dict[int, list] = defaultdict(list)
        self.track_age   : dict[int, int]  = defaultdict(int)
        self.line_states : dict[int, dict] = {}   # tid → {0: state_L1, 1: state_L2}
        self.first_cross : dict[int, int]  = {}   # tid → 0 (L1 primero) | 1 (L2 primero)
        self.counted     : set[int]        = set()

        self.count_l1_to_l2 = 0
        self.count_l2_to_l1 = 0

    # ── helpers ──────────────────────────────────────────────────────────────

    def _states(self, tid):
        if tid not in self.line_states:
            self.line_states[tid] = {0: _new_line_state(), 1: _new_line_state()}
        return self.line_states[tid]

    def _is_moving(self, tid):
        hist = self.history[tid]
        if len(hist) < 4:
            return False
        dx = hist[-1][0] - hist[0][0]
        dy = hist[-1][1] - hist[0][1]
        return (dx * dx + dy * dy) ** 0.5 >= MIN_DISPLACEMENT

    def _reset_count(self):
        self.history.clear()
        self.track_age.clear()
        self.line_states.clear()
        self.first_cross.clear()
        self.counted.clear()
        self.count_l1_to_l2 = 0
        self.count_l2_to_l1 = 0

    # ── lógica de cruce ──────────────────────────────────────────────────────

    def _process_track(self, tid, point):
        if self.track_age[tid] < MIN_TRACK_AGE:
            return
        if not self._is_moving(tid):
            return
        if tid in self.counted:
            return

        states = self._states(tid)
        c1 = _update_line_state(states[0], self.line1, point)
        c2 = _update_line_state(states[1], self.line2, point)

        # Registrar qué línea se cruzó primero
        if c1 and tid not in self.first_cross:
            self.first_cross[tid] = 0
        if c2 and tid not in self.first_cross:
            self.first_cross[tid] = 1

        # Contar si ambas líneas cruzadas
        if states[0]['crossed'] and states[1]['crossed']:
            self.counted.add(tid)
            if self.first_cross.get(tid) == 0:
                self.count_l1_to_l2 += 1
            else:
                self.count_l2_to_l1 += 1

    # ── dibujo ───────────────────────────────────────────────────────────────

    def _line_color(self, idx):
        return [(0, 0, 255), (255, 80, 0)][idx]

    def _draw_lines(self, frame):
        for i, line in enumerate([self.line1, self.line2]):
            if not line:
                continue
            c   = self._line_color(i)
            p1, p2 = line
            # buffer zone semi-transparente
            overlay = frame.copy()
            cv2.line(overlay, p1, p2, c, BUFFER_DISTANCE * 2)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
            # línea principal
            cv2.line(frame, p1, p2, c, 2)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.putText(frame, f"L{i+1}", (mid[0] + 6, mid[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)

    def _track_color(self, tid):
        if tid in self.counted:
            return (0, 220, 80)      # verde   → contado
        states = self.line_states.get(tid, {})
        if states.get(0, {}).get('crossed') or states.get(1, {}).get('crossed'):
            return (0, 200, 255)     # amarillo → cruzó una línea
        return (180, 180, 180)       # gris     → sin cruce aún

    def _draw_tracks(self, frame, boxes, track_ids):
        for box, tid in zip(boxes, track_ids):
            x, y, w, h = box
            cx, cy = int(x), int(y + h / 2)
            color  = self._track_color(tid)

            # caja
            cv2.rectangle(frame,
                          (int(x - w / 2), int(y - h / 2)),
                          (int(x + w / 2), int(y + h / 2)),
                          color, 2)
            lbl = f"#{tid}" + (" ✓" if tid in self.counted else "")
            cv2.putText(frame, lbl, (int(x - w / 2), int(y - h / 2) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # trayectoria con degradado de opacidad
            hist = self.history[tid]
            for i in range(1, len(hist)):
                alpha = i / len(hist)
                c = tuple(int(v * alpha) for v in color)
                cv2.line(frame, hist[i - 1], hist[i], c, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)

    def _draw_hud(self, frame):
        total = self.count_l1_to_l2 + self.count_l2_to_l1
        rows  = [
            f"Total contados : {total}",
            f"L1 -> L2       : {self.count_l1_to_l2}",
            f"L2 -> L1       : {self.count_l2_to_l1}",
            "",
            "r=reiniciar  l=nueva lineas  q=salir",
        ]
        x0, y0, pad, lh = 10, 10, 8, 26
        box_h = len(rows) * lh + pad * 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + 355, y0 + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, txt in enumerate(rows):
            if not txt:
                continue
            color = (255, 255, 255) if i < 3 else (160, 160, 160)
            cv2.putText(frame, txt,
                        (x0 + pad, y0 + pad + (i + 1) * lh - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    # ── loop principal ────────────────────────────────────────────────────────

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[ERROR] No se pudo abrir: {self.source}")
            sys.exit(1)

        ret, first_frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el primer frame.")
            cap.release()
            sys.exit(1)

        lines = LineSelector(first_frame).run()
        if lines is None:
            print("Cancelado.")
            cap.release()
            return
        self.line1, self.line2 = lines

        WIN = "Conteo de Personas"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            results = self.model.track(
                frame,
                persist=True,
                classes=[0],          # solo "person"
                verbose=False,
                tracker=self.tracker_cfg,
            )

            boxes_data = results[0].boxes
            if boxes_data is not None and boxes_data.id is not None:
                boxes     = boxes_data.xywh.cpu().numpy()
                track_ids = boxes_data.id.int().cpu().numpy()

                for box, tid in zip(boxes, track_ids):
                    x, y, w, h = box
                    cx, cy = int(x), int(y + h / 2)

                    self.track_age[tid] += 1

                    hist = self.history[tid]
                    hist.append((cx, cy))
                    if len(hist) > HISTORY_LEN:
                        hist.pop(0)

                    self._process_track(tid, (cx, cy))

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
                lines = LineSelector(frame).run()
                if lines:
                    self.line1, self.line2 = lines
                    self._reset_count()
                    print("[INFO] Líneas actualizadas y conteo reiniciado.")

        cap.release()
        cv2.destroyAllWindows()
        total = self.count_l1_to_l2 + self.count_l2_to_l1
        print(f"\n── Resumen ──────────────────────────────────")
        print(f"  Total        : {total}")
        print(f"  L1 → L2      : {self.count_l1_to_l2}")
        print(f"  L2 → L1      : {self.count_l2_to_l1}")
        print(f"─────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Conteo de personas por cruce de dos líneas (escenas con muchas personas).")
    p.add_argument("--source", default="0",
                   help="Índice de cámara o ruta de video. Default: 0")
    p.add_argument("--model", default="yolov8n.pt",
                   help="Modelo YOLO. Default: yolov8n.pt")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    counter = PeopleCrossingCounter(
        source=source,
        model_path=args.model,
        tracker_cfg="tracker.yaml",
    )
    counter.run()
