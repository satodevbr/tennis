# Passagem de trabalho (para uma sessão do Claude Code rodando no PC)

Leia isto antes de começar. Resume o que a sessão na nuvem fez até agora.

## Onde estão as coisas no PC
- Vídeos: `D:\Projetos\Tennis\` → `IMG_6815.MOV`, `IMG_6848.MOV` (2816x1584 HEVC ~60 fps, câmera baixa)
  e um terceiro vídeo 4K noturno (22 min, mal enquadrado: falta a linha de fundo de perto),
  que na nuvem foi salvo como `V3.MOV`. Se ele tiver outro nome no D:, crie uma cópia/link `V3.MOV`
  ou ajuste o campo `video` nos manifests.
- Código: este repositório (github.com/satodevbr/tennis). Clone dentro de `D:\Projetos\Tennis\tennis`
  se a pasta não for um repositório Git.

## Setup no Windows
```
winget install Python.Python.3.12 Gyan.FFmpeg
cd lab
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124   # com GPU NVIDIA
```
Sem GPU, use `--index-url https://download.pytorch.org/whl/cpu`.
Os scripts esperam os vídeos em `lab/data/raw/`: aponte com um link
(`mklink /D data\raw D:\Projetos\Tennis`, num cmd como administrador) ou copie.

## Estado
- `src/court.py`: quadra por linhas brancas + homografia (funciona nos dois vídeos originais; falha no V3:
  linha de fundo de perto fora do quadro e faixa branca do muro confunde).
- `src/players.py`: pose (rtmlib) + atribuição perto/longe. Gesto de saque = punho acima da cabeça.
- `src/movement.py`: distância/velocidade/zonas com trajetória suavizada.
- `src/pipeline.py`: pipeline completo (quadra, jogadores, áudio, pontos, corte). Segmentação de pontos
  ainda ruim sem a bola.
- `ballnet/`: detector de bola estilo TrackNet (3 quadros + diferença, U-Net leve, 0,46M parâmetros,
  entrada 960x400 = 75% inferiores do quadro).
  - `models/ballnet_b1.pt`: treinado com o lote 1 (F1 0,69 em 38 frames de validação, tol 4 px).
  - Marcações: `data/labels_b1.json` + `data/labels_b2.json` (manifests correspondentes em `data/`).
    Lote 2 = 302 bola / 140 sem bola / 56 incerto.
  - Retreino com os dois lotes estava rodando na nuvem (`--init models/ballnet_b1.pt`, 50 épocas, lr 1e-3).
    O resultado irá para `models/ballnet_b2.pt` quando terminar.

## Comandos
```
# dataset (recorta 3 quadros por frame marcado)
python ballnet/dataset.py data/labels_b1.json data/manifest_b1.json data/raw out/ds_all
python ballnet/dataset.py data/labels_b2.json data/manifest_b2.json data/raw out/ds_all
# treino (rode de dentro de ballnet/)
python train.py ../out/ds_all --epochs 50 --bs 8 --lr 1e-3 --init ../models/ballnet_b1.pt --out ../out/ballnet_b2.pt
# vídeo de teste
python ballnet/infer.py models/ballnet_b2.pt data/raw/IMG_6815.MOV --start 200 --dur 60 --thr 0.3 --video-out
# novo lote de marcação, já pré-marcado pelo modelo
python tools/sample_inplay.py out/label_b3 400 data/manifest_b2.json data/raw/IMG_6815.MOV ...
python ballnet/prelabel.py models/ballnet_b2.pt out/label_b3/manifest.json data/raw
```
Página de marcação (artifact "Marcar a bola"): `tools/labeler/index.html`, que lê `manifest.json` + `frames/`,
salva na coleção `labels`. Limite de 512 arquivos por versão.

## Próximos passos
1. Lote 3 de marcação (meta: 1.000–1.500 frames), priorizando onde o modelo erra; retreinar.
2. Integrar a bola no pipeline: pontos, quique dentro/fora, velocidade de saque e golpes.
3. Placar/HUD, estatísticas, identidade dos jogadores, avaliação técnica.
4. Base de conhecimento de vídeos do YouTube (baixar no PC com yt-dlp; guardar só métricas extraídas).
5. App React Native/Expo com a engine no aparelho (ONNX → CoreML/NNAPI).
