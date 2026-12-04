# Tennis PoC (engine prototype)

Prova de conceito da engine de análise. Python aqui é só laboratório: os
algoritmos validados aqui serão portados para rodar no celular (iOS/Android).

## Rodar

    python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
    python tests/test_court_frames.py                 # quadra nos frames de exemplo
    python src/pipeline.py VIDEO.MOV --out out/run --debug-video [--max-seconds 120]

Saídas em `out/run/`: `report.json` (pontos, batidas, movimentação, tempos),
`points_only.mp4` (só os pontos), `court.jpg`, `debug.mp4`.

## Módulos (src/)

- `court.py` — detecção da quadra sem ML (linhas brancas + homografia + checagem de câmera real).
- `players.py` — pose (RTMDet/RTMPose via rtmlib, Apache-2.0) e atribuição perto/longe pela posição na quadra.
- `ball.py` — baseline clássico de bola (diferença de 3 frames + rastreador). Será trocado por detector treinado.
- `audio.py` — batidas pelo som (transientes 1,5–6 kHz).
- `rallies.py` — segmentação dos pontos fundindo áudio, bola e postura de saque.
- `pipeline.py` — orquestra tudo e mede tempo de cada etapa.
