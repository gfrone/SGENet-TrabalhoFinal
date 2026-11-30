> [!IMPORTANT]
> **Academic & Educational Use Only**
>
> This repository is adapted for a university academic project and is intended **strictly for educational, research, and learning purposes**. It is **not** intended for redistribution, commercial use, or production deployment. All original credits, code, and intellectual property belong to the original authors of SGENet and its upstream projects (LEMMA, TATT, TextZoom, and PaddleOCR2Pytorch).

# Efficient Scene Text Image Super-resolution with Semantic Guidance (ICASSP 2024)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2403.13330)

An official Pytorch implement of the paper "Efficient scene text image super-resolution with semantic guidance
" (ICASSP2024).

Authors: *LeoWu TomyEnrique, Xiangcheng Du, Kangliang Liu, Han Yuan, Zhao Zhou and Cheng Jin*

![SGENet-pipeline](https://arxiv.org/html/2403.13330v1/x1.png)

## Como Rodar?

Todo o código-fonte corrigido, configurações (`config/super_resolution.yaml`), scripts de leitura LMDB (`dataset/*.py`, `charset_36.txt`, `confuse.pkl`), o módulo `PaddleOCR2Pytorch` adaptado e os logs finais (`logs/logs_entrega/`) **já estão incluídos neste repositório**.

Para reproduzir os experimentos do zero, basta seguir estes 4 passos:

### 1. Clonar este repositório
```bash
git clone https://github.com/gfrone/SGENet-TrabalhoFinal.git
cd SGENet-TrabalhoFinal
```

### 2. Instalar as dependências Python
```bash
pip install torch torchvision easydict lmdb ptflops thop lpips pyyaml opencv-python pillow scipy scikit-image
```

### 3. Baixar os arquivos externos obrigatórios (Dataset e Pesos Pré-treinados)
Por limite de tamanho do GitHub, o dataset **TextZoom** e os 3 arquivos de pesos pré-treinados não ficam versionados no Git. Baixe-os pelos links da seção abaixo e coloque exatamente nestas pastas:

- **Dataset TextZoom** ([Google Drive](https://drive.google.com/drive/folders/1WRVy-fC_KrembPkaI68uqQ9wyaptibMh?usp=sharing)) → extrair em:
  - `./dataset/TextZoom/train1`
  - `./dataset/TextZoom/train2`
  - `./dataset/TextZoom/test/easy`
  - `./dataset/TextZoom/test/medium`
  - `./dataset/TextZoom/test/hard`
- **CRNN (avaliador OCR)** ([crnn.pytorch](https://github.com/meijieru/crnn.pytorch)) → salvar em:
  - `./checkpoints/crnn.pth`
- **Transformer da TextFocusLoss** ([Google Drive](https://drive.google.com/file/d/1HRpzveBbnJPQn3-k_y2Y1YY4PcraWOFP/view)) → salvar em:
  - `./checkpoints/pretrain_transformer.pth`
- **SVTR-Tiny (extrator de prior semântico)** ([Google Drive](https://drive.google.com/file/d/1LBa4RZWNJwyz9Ho2tuoIYzgXW6wvf_Ax/view?usp=drive_link)) → salvar em:
  - `./workdir/rec_svtr_tiny_none_ctc_en_infer.pth`

*(Obs.: `config/super_resolution.yaml` já está configurado para 1 GPU, `batch_size=32` e `epochs=10`. Caso tenha 2 GPUs ou queira alterar épocas, edite `ngpu` e `epochs` no YAML.)*

### 4. Executar o Baseline ou qualquer Variante (Treino + Teste automático)
```bash
# Baseline
python main.py --srb 2 --variant baseline && python main.py --test --srb 2 --variant baseline --test_model CRNN

# Trocar --variant por: conv_guidance | no_gru_mish | groupnorm | no_residual | conv_mod | bilstm
python main.py --srb 2 --variant no_residual && python main.py --test --srb 2 --variant no_residual --test_model CRNN
```

---

## Samples

![test-samples](https://arxiv.org/html/2403.13330v1/x2.png)

## Prepare Datasets

TextZoom dataset contains 17,367 LR-HR pairs for training and 4,373 pairs for testing.

Data (Lmdb): [Badiu NetDisk](https://pan.baidu.com/s/1PYdNqo0GIeamkYHXJmRlDw). password: **kybq**; 
[Google Drive](https://drive.google.com/drive/folders/1WRVy-fC_KrembPkaI68uqQ9wyaptibMh?usp=sharing)

## Text Recognizers

Download the pretrained recognizer from:
```
Aster: https://github.com/ayumiymk/aster.pytorch  
MORAN:  https://github.com/Canjie-Luo/MORAN_v2  
CRNN: https://github.com/meijieru/crnn.pytorch
```

We perform self-attention operation on the text distribution obtained from the pre-trained recognizer [SVTR](https://drive.google.com/file/d/1LBa4RZWNJwyz9Ho2tuoIYzgXW6wvf_Ax/view?usp=drive_link)

In training, the text focus loss uses a pre-trained transformer based text recognizer [here](https://drive.google.com/file/d/1HRpzveBbnJPQn3-k_y2Y1YY4PcraWOFP/view).

## Training

```bash
python main.py --srb 2 --variant baseline
```

## Testing

```bash
python main.py --test --srb 2 --variant baseline --test_model CRNN
```

## Project Adaptations & Module Replacement Experiments

### Key Code Fixes & Improvements
- **Dataset loading (`dataset/`)**: Added missing LMDB loader and auxiliary files (`dataset.py`, `__init__.py`, `charset_36.txt`, `confuse.pkl`) from the upstream LEMMA repository.
- **PaddleOCR2Pytorch integration**: Added `PaddleOCR2Pytorch`, fixed GPU buffer registration (`register_buffer` in `tps_spatial_transformer.py` and `rec_svtrnet.py`, `device=x.device` in `drop_path`), fixed `load_svtrnet.py` argument parsing, and exposed `attn_map` (`[N, 256, 1, 25]`) after `AdaptiveAvgPool2d` in `SVTRNet`.
- **Evaluation checkpoint fix**: Fixed `interfaces/base.py` so `--test` loads `TEST.checkpoint` from `config/super_resolution.yaml` (and `os.makedirs` for visualization directories).
- **Modular `--variant` flag**: Added `--variant` in `main.py`, automatically isolating checkpoints in `./ckpt/<variant>/` and visual outputs in `./demo/<variant>/`.

### Representative Code Changes

1. **Enabling `--test` checkpoint loading (`interfaces/base.py`)**:
```python
self.resume = config.TEST.checkpoint if (args.test and config.TEST.checkpoint) else config.TRAIN.resume
```

2. **Exposing `attn_map` (`[N, 256, 1, 25]`) from `SVTRNet` (`rec_svtrnet.py` / `base_model.py`)**:
```python
# rec_svtrnet.py (inside SVTRNet.forward)
x = self.avg_pool(x.permute(0, 2, 1).reshape([-1, self.embed_dim[2], h, self.HW[1]]))
self.last_attn_map = x

# base_model.py (inside BaseModel.forward)
attn_map = getattr(self.backbone, 'last_attn_map', None)
if attn_map is not None:
    return attn_map, x
```

3. **Modular architecture swaps via `--variant` (`model/sgenet.py` & `model/Position_aware_module.py`)**:
```python
# groupnorm: replace BatchNorm2d with GroupNorm(8, C) in SR branch & AffineModulate
def make_norm(channels, variant='baseline'):
    return nn.GroupNorm(8, channels) if variant == 'groupnorm' else nn.BatchNorm2d(channels)

# no_residual: bypass local (x + residual) and global (block1 + block4) skip connections
out = residual if self.variant == 'no_residual' else (x + residual)
```

### Main Experiments (4 Core Module Replacements)
All experiments use the same fixed protocol (`config/super_resolution.yaml`: 10 epochs, `--srb 2`, `batch_size=32`, `seed=1234`, CRNN evaluation):

1. **`conv_guidance`** *(MAM Attention → Convolution)*: Replaces the Transformer Encoder and Decoders in `Visual_Semantic_Alignment` with `Conv1d` over `text_logits`, bilinear interpolation to `(16, 64)`, and `3x3` convolutional fusion.
   ```bash
   python main.py --srb 2 --variant conv_guidance && python main.py --test --srb 2 --variant conv_guidance --test_model CRNN
   ```
2. **`no_gru_mish`** *(BiGRU → Conv 3×3 + BN + Mish)*: Replaces both `GruBlock` modules in each SRB with local `Conv2d(3x3) + BatchNorm2d + Mish`.
   ```bash
   python main.py --srb 2 --variant no_gru_mish && python main.py --test --srb 2 --variant no_gru_mish --test_model CRNN
   ```
3. **`groupnorm`** *(BatchNorm2d → GroupNorm)*: Replaces `BatchNorm2d` with `GroupNorm(8, C)` in the SR branch and `AffineModulate`, keeping the pretrained `SVTRNet` untouched.
   ```bash
   python main.py --srb 2 --variant groupnorm && python main.py --test --srb 2 --variant groupnorm --test_model CRNN
   ```
4. **`no_residual`** *(Residual → Plain Blocks)*: Removes local residual sums (`x + residual`) inside SRBs and the global skip connection before upsampling.
   ```bash
   python main.py --srb 2 --variant no_residual && python main.py --test --srb 2 --variant no_residual --test_model CRNN
   ```

### Complementary Experiments (2 Additional Analyses)
5. **`conv_mod`** *(AffineModulate → Simple Conv 1×1)*: Replaces the 3-branch `1x1` convs and global channel attention in `AffineModulate` with a single `Conv2d(128 -> 64, 1x1) + BatchNorm2d + PReLU` (`-31.6%` total parameters).
   ```bash
   python main.py --srb 2 --variant conv_mod && python main.py --test --srb 2 --variant conv_mod --test_model CRNN
   ```
6. **`bilstm`** *(Increased Complexity: BiGRU → BiLSTM)*: Replaces `GruBlock` with bidirectional `LstmBlock` (`nn.LSTM`) to evaluate whether higher recurrent capacity improves text legibility.
   ```bash
   python main.py --srb 2 --variant bilstm && python main.py --test --srb 2 --variant bilstm --test_model CRNN
   ```

> **Note:** Additional exploratory variants (`no_gru` using `Conv 3x3 + PReLU`, and `light_mam` reducing MAM to `1+1+1` Transformer layers) are also available via `--variant`, but were not included in the final comparative analysis.

## Citation

```
@INPROCEEDINGS{10446964,
  author={TomyEnrique, LeoWu and Du, Xiangcheng and Liu, Kangliang and Yuan, Han and Zhou, Zhao and Jin, Cheng},
  booktitle={ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={Efficient Scene Text Image Super-Resolution with Semantic Guidance}, 
  year={2024},
  volume={},
  number={},
  pages={3160-3164},
  keywords={Image recognition;Text recognition;Computational modeling;Semantics;Superresolution;Feature extraction;Computational efficiency;Scene text image super-resolution;efficient model;semantic guidance},
  doi={10.1109/ICASSP48485.2024.10446964}
}
```


## Acknowledgement

The code of this work is based on [LEMMA](https://github.com/csguoh/LEMMA), [TATT](https://github.com/mjq11302010044/TATT), and [TextZoom](https://github.com/WenjiaWang0312/TextZoom). Thanks for your contributions.
