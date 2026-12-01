#!/usr/bin/env python3
"""Detecção e rastreamento anônimos em vídeo gravado de drone.

Detecta pessoas, carros, motos e bicicletas (também ônibus e caminhões)
com YOLO + ByteTrack. Não faz reconhecimento facial nem identifica ninguém:
apenas caixas no corpo e IDs numéricos anônimos.

Uso:
  .venv/bin/python scripts/detect_track.py --source videos/arquivo.mp4
  .venv/bin/python scripts/detect_track.py --source rtsp://192.168.1.10:8554/stream
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Classes COCO usadas neste protótipo.
CLASS_MAP = {
    0: ("Pessoa", "pessoas"),
    1: ("Bicicleta", "bicicletas"),
    2: ("Carro", "carros"),
    3: ("Moto", "motos"),
    5: ("Onibus", "onibus"),
    7: ("Caminhao", "caminhoes"),
}

# BGR
COLORS = {
    0: (46, 204, 113),
    1: (241, 196, 15),
    2: (52, 152, 219),
    3: (230, 126, 34),
    5: (155, 89, 182),
    7: (52, 73, 94),
}

HUD_KEYS = ("pessoas", "carros", "motos", "bicicletas", "onibus", "caminhoes")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detecção anônima em vídeo de drone")
    p.add_argument("--source", required=True, help="Arquivo de vídeo, índice de câmera ou URL RTSP")
    p.add_argument("--model", default="yolo11n.pt", help="Pesos YOLO (nano por padrão, CPU)")
    p.add_argument("--out-dir", default="/workspace/drone-ia/output")
    p.add_argument("--conf", type=float, default=0.30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-seconds", type=float, default=40.0, help="Processa no máximo este trecho")
    p.add_argument("--tracker", default="bytetrack.yaml")
    return p.parse_args()


def draw_label(img, text, x, y, color, font_scale=0.5, thickness=1):
    """Desenha o rótulo na base da caixa, não sobre o rosto."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thickness)
    y1 = min(img.shape[0] - 1, y + th + 6)
    x2 = min(img.shape[1] - 1, x + tw + 8)
    x1 = max(0, x)
    y0 = max(0, y1 - th - 6)
    cv2.rectangle(img, (x1, y0), (x2, y1), color, -1)
    cv2.putText(img, text, (x1 + 4, y1 - 4), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_hud(img, frame_counts, unique_counts, fps_proc, frame_i, total_frames, model_name):
    h, w = img.shape[:2]
    bar_h = 78
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)

    line1 = (
        f"Prototipo IA em drone  |  {model_name} + ByteTrack  |  "
        f"quadro {frame_i}/{total_frames}  |  proc {fps_proc:.1f} fps"
    )
    parts = []
    for key in HUD_KEYS:
        label = {
            "pessoas": "Pessoas",
            "carros": "Carros",
            "motos": "Motos",
            "bicicletas": "Bicicletas",
            "onibus": "Onibus",
            "caminhoes": "Caminhoes",
        }[key]
        parts.append(f"{label} {frame_counts[key]} (unicos {unique_counts[key]})")
    line2 = "  |  ".join(parts)
    line3 = "IDs anonimos  ·  sem reconhecimento facial  ·  caixas no corpo, nao no rosto"

    cv2.putText(img, line1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, line2, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(img, line3, (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


def open_writer(path: Path, width: int, height: int, fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Escreve H.264 direto via ffmpeg para compatibilidade ampla.
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.4f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "quadros"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    model_name = Path(args.model).name

    cap = cv2.VideoCapture(args.source if not str(args.source).isdigit() else int(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir a fonte: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.max_seconds * src_fps) if args.max_seconds > 0 else 10**9
    if total_frames_meta > 0:
        max_frames = min(max_frames, total_frames_meta)

    annotated_path = out_dir / "video_anotado.mp4"
    writer_proc = open_writer(annotated_path, width, height, src_fps)

    unique_ids: dict[str, set[int]] = defaultdict(set)
    peak_frame = {k: 0 for k in HUD_KEYS}
    peak_frame_index = {k: 0 for k in HUD_KEYS}
    sum_frame = {k: 0 for k in HUD_KEYS}
    per_frame_log = []
    box_heights = defaultdict(list)

    snapshot_indices = set()
    if max_frames > 0:
        for frac in (0.0, 0.25, 0.5, 0.75, 0.99):
            snapshot_indices.add(min(max_frames - 1, int(frac * max_frames)))

    frame_i = 0
    t0 = time.perf_counter()
    last_fps = 0.0
    max_people_idx = 0
    max_people = -1
    saved_snapshots = {}

    class_ids = list(CLASS_MAP.keys())

    while frame_i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        t_inf0 = time.perf_counter()
        results = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            classes=class_ids,
            verbose=False,
        )
        t_inf1 = time.perf_counter()
        inst_fps = 1.0 / max(t_inf1 - t_inf0, 1e-6)
        # média móvel curta para o HUD
        last_fps = inst_fps if frame_i == 0 else (0.85 * last_fps + 0.15 * inst_fps)

        annotated = frame.copy()
        frame_counts = {k: 0 for k in HUD_KEYS}

        res = results[0]
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id
            track_ids = (
                ids.cpu().numpy().astype(int) if ids is not None else np.array([-1] * len(cls))
            )
            for box, c, cf, tid in zip(xyxy, cls, confs, track_ids):
                if c not in CLASS_MAP:
                    continue
                label, key = CLASS_MAP[c]
                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width - 1, x2), min(height - 1, y2)
                color = COLORS[c]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                tid_txt = f"{tid}" if tid >= 0 else "?"
                draw_label(annotated, f"{label} {tid_txt} {cf:.2f}", x1, y2, color)
                frame_counts[key] += 1
                if tid >= 0:
                    unique_ids[key].add(int(tid))
                box_heights[key].append(int(y2 - y1))

        for key in HUD_KEYS:
            sum_frame[key] += frame_counts[key]
            if frame_counts[key] > peak_frame[key]:
                peak_frame[key] = frame_counts[key]
                peak_frame_index[key] = frame_i

        if frame_counts["pessoas"] > max_people:
            max_people = frame_counts["pessoas"]
            max_people_idx = frame_i

        unique_now = {k: len(unique_ids[k]) for k in HUD_KEYS}
        draw_hud(annotated, frame_counts, unique_now, last_fps, frame_i + 1, max_frames, model_name)

        writer_proc.stdin.write(annotated.tobytes())

        if frame_i in snapshot_indices:
            snap_path = frames_dir / f"quadro_{frame_i:05d}.jpg"
            cv2.imwrite(str(snap_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved_snapshots[frame_i] = str(snap_path)
        if frame_i == max_people_idx:
            peak_path = frames_dir / "quadro_pico_pessoas.jpg"
            cv2.imwrite(str(peak_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved_snapshots["pico_pessoas"] = str(peak_path)

        per_frame_log.append(
            {
                "frame": frame_i,
                "t_s": round(frame_i / src_fps, 3),
                "counts": frame_counts,
                "infer_fps": round(inst_fps, 2),
            }
        )
        frame_i += 1

    elapsed = time.perf_counter() - t0
    cap.release()
    writer_proc.stdin.close()
    writer_proc.wait(timeout=120)

    # Quadro extra do pico de pessoas, se ainda não foi salvo
    if max_people_idx not in saved_snapshots and max_people >= 0:
        # já passou; o pico estará no log. Recortar do vídeo anotado depois não é necessário
        pass

    processed = frame_i
    avg_fps = processed / elapsed if elapsed > 0 else 0.0
    unique_counts = {k: len(unique_ids[k]) for k in HUD_KEYS}
    avg_frame = {k: (sum_frame[k] / processed if processed else 0.0) for k in HUD_KEYS}
    height_stats = {}
    for k, vals in box_heights.items():
        if not vals:
            continue
        arr = np.array(vals)
        height_stats[k] = {
            "n": int(len(arr)),
            "min_px": int(arr.min()),
            "mediana_px": int(np.median(arr)),
            "max_px": int(arr.max()),
        }

    metrics = {
        "gerado_em": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "fonte": str(args.source),
        "modelo": model_name,
        "tracker": args.tracker,
        "device": args.device,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "video": {
            "largura": width,
            "altura": height,
            "fps_origem": src_fps,
            "frames_processados": processed,
            "duracao_s": round(processed / src_fps, 3) if src_fps else None,
        },
        "desempenho": {
            "tempo_total_s": round(elapsed, 2),
            "fps_medio_processamento": round(avg_fps, 2),
        },
        "ids_unicos_rastreador": unique_counts,
        "pico_por_quadro": peak_frame,
        "quadro_do_pico": peak_frame_index,
        "media_por_quadro": {k: round(v, 2) for k, v in avg_frame.items()},
        "altura_caixas_px": height_stats,
        "quadros_amostra": saved_snapshots,
        "video_anotado": str(annotated_path),
        "observacao_ids": (
            "IDs únicos são os identificadores anônimos atribuídos pelo ByteTrack. "
            "Oclusão, saída de cena ou pan da câmera podem quebrar uma trilha e "
            "gerar um ID novo, inflando a contagem única."
        ),
    }

    metrics_path = out_dir / "metricas.json"
    # log por quadro é grande; salva à parte
    log_path = out_dir / "log_quadros.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(per_frame_log, f, ensure_ascii=False)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nVídeo anotado: {annotated_path}")
    print(f"Métricas: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
