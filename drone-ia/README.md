# Protótipo de IA em vídeo de drone

Detecção e rastreamento anônimos de pessoas, carros, motos e bicicletas (também ônibus e caminhões) em vídeo gravado. Sem reconhecimento facial.

## Arquivos principais

- `output/video_anotado.mp4` — vídeo com caixas, IDs anônimos e contagem
- `output/Relatorio_Deteccao_Drone.md` — relatório com números medidos e limitações
- `output/relatorio.html` — página local de resumo (abrir no navegador, não publicado)
- `scripts/detect_track.py` — script de inferência
- `videos/pexels-5402007-london-street.mp4` — fonte (licença Pexels; ver `videos/FONTES_E_LICENCAS.txt`)

## Como rodar de novo (nesta pasta)

```bash
/workspace/drone-ia/.venv/bin/python scripts/detect_track.py \
  --source /workspace/drone-ia/videos/pexels-5402007-london-street.mp4 \
  --model /workspace/drone-ia/yolo11n.pt \
  --out-dir /workspace/drone-ia/output \
  --conf 0.30 --imgsz 640 --device cpu --max-seconds 40
```

Fluxo ao vivo (RTSP ou câmera):

```bash
/workspace/drone-ia/.venv/bin/python scripts/detect_track.py \
  --source rtsp://IP:porta/stream --model /workspace/drone-ia/yolo11n.pt --device cpu
```

Em um Jetson com GPU, trocar `--device cpu` por `--device 0`.
