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

### Opção 1 — Reprodução Direta no Google Colab (Sem baixar nada no seu PC)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gfrone/SGENet-TrabalhoFinal/blob/master/colab_reproducao.ipynb)

Basta abrir o notebook [`colab_reproducao.ipynb`](colab_reproducao.ipynb) no Google Colab (com GPU T4 selecionada) e executar as células: ele clona este repositório, instala as dependências e baixa automaticamente o pacote completo (TextZoom + pesos pré-treinados + checkpoints treinados) do Google Drive via `gdown` para rodar `--test` ou treinar qualquer variante.

---

### Opção 2 — Execução Local

#### 1. Clonar este repositório
```bash
git clone https://github.com/gfrone/SGENet-TrabalhoFinal.git
cd SGENet-TrabalhoFinal
```

### 2. Instalar as dependências Python
```bash
pip install torch torchvision easydict lmdb ptflops thop lpips pyyaml opencv-python pillow scipy scikit-image
```

### 3. Baixar os arquivos externos obrigatórios (Dataset e Pesos Pré-treinados)

> [!TIP]
> **Pacote Completo (Atalho Recomendado para Avaliação):**
> Para facilitar a reprodução sem precisar baixar cada arquivo separadamente, o dataset **TextZoom**, os pesos pré-treinados (`crnn.pth`, `pretrain_transformer.pth`, `rec_svtr_tiny_none_ctc_en_infer.pth`) e os **checkpoints já treinados** (`baseline` e todas as variantes) estão reunidos em um único pacote no Google Drive:
> 👉 **[Baixar Dataset + Pesos + Checkpoints (Google Drive)](https://drive.google.com/drive/folders/1B5olKD2LoFoHoU_KFNMAcPGIKz9lV00R?usp=drive_link)**
>
> Basta extrair o `.zip` na raiz do repositório (`SGENet-TrabalhoFinal/`) e pular direto para o **Passo 4** (inclusive rodando `--test` imediatamente).

Caso prefira baixar os arquivos individualmente pelas fontes originais, coloque-os exatamente nestas pastas:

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

## Adaptações do Projeto e Experimentos de Troca de Módulos

### Principais Correções e Melhorias no Código
- **Carregamento do dataset (`dataset/`)**: Adicionados os arquivos de leitura LMDB e auxiliares ausentes (`dataset.py`, `__init__.py`, `charset_36.txt`, `confuse.pkl`) a partir do repositório base LEMMA.
- **Integração e adaptação do `PaddleOCR2Pytorch` (retorno explícito de `attn_map`)**: Como o repositório oficial do SGENet não incluía os arquivos do `PaddleOCR2Pytorch` modificados pelos autores (e a versão pública original retorna apenas `text_logits`, causando erro no desempacotamento `attn_map, text_logits = self.position_prior(x_)` em `sgenet.py`), integramos o `PaddleOCR2Pytorch` e **modificamos explicitamente** `rec_svtrnet.py` e `base_model.py` para capturar e retornar a saída intermediária do `SVTRNet` após o `AdaptiveAvgPool2d([1, 25])` (`[N, 256, 1, 25]`) como `attn_map` — formato exato esperado por `Visual_Semantic_Alignment`. Também corrigimos o registro de buffers em GPU (`register_buffer` em `tps_spatial_transformer.py` e `rec_svtrnet.py`, e `device=x.device` em `drop_path`) e o parsing de argumentos em `load_svtrnet.py`.
- **Correção do checkpoint na avaliação (`--test`)**: Corrigido `interfaces/base.py` para carregar `TEST.checkpoint` do `config/super_resolution.yaml` no modo `--test` (e `os.makedirs` para os diretórios de visualização).
- **Flag modular `--variant`**: Adicionada a flag `--variant` em `main.py`, separando automaticamente os checkpoints em `./ckpt/<variant>/` e as imagens geradas em `./demo/<variant>/`.

### Alterações Representativas no Código

1. **Habilitação do carregamento de checkpoint no `--test` (`interfaces/base.py`)**:
```python
self.resume = config.TEST.checkpoint if (args.test and config.TEST.checkpoint) else config.TRAIN.resume
```

2. **Adaptação explícita para retornar `(attn_map, text_logits)` no `SVTRNet` (`rec_svtrnet.py` / `base_model.py`)** *(o `BaseModel` original retornava apenas `text_logits`; salvamos o mapa `[N, 256, 1, 25]` após o `AdaptiveAvgPool2d` e retornamos a tupla esperada por `SGENet.forward`)*:
```python
# rec_svtrnet.py (dentro de SVTRNet.forward)
x = self.avg_pool(x.permute(0, 2, 1).reshape([-1, self.embed_dim[2], h, self.HW[1]]))
self.last_attn_map = x

# base_model.py (dentro de BaseModel.forward)
attn_map = getattr(self.backbone, 'last_attn_map', None)
if attn_map is not None:
    return attn_map, x
```

3. **Trocas modulares da arquitetura via `--variant` (`model/sgenet.py` e `model/Position_aware_module.py`)**:
```python
# groupnorm: substitui BatchNorm2d por GroupNorm(8, C) no ramo SR e no AffineModulate
def make_norm(channels, variant='baseline'):
    return nn.GroupNorm(8, channels) if variant == 'groupnorm' else nn.BatchNorm2d(channels)

# no_residual: remove as conexões residuais locais (x + residual) e a skip global (block1 + block4)
out = residual if self.variant == 'no_residual' else (x + residual)
```

### Experimentos Principais (4 Trocas de Módulos)
Todos os experimentos seguem o mesmo protocolo fixo (`config/super_resolution.yaml`: 10 épocas, `--srb 2`, `batch_size=32`, `seed=1234`, avaliação com CRNN):

1. **`conv_guidance`** *(Atenção do MAM → Convolução)*: Substitui o `TransformerEncoder` e os `TransformerDecoder_QKV` em `Visual_Semantic_Alignment` por `Conv1d` sobre os `text_logits`, interpolação bilinear para `(16, 64)` e fusão convolucional `3x3`.
   ```bash
   python main.py --srb 2 --variant conv_guidance && python main.py --test --srb 2 --variant conv_guidance --test_model CRNN
   ```
2. **`no_gru_mish`** *(BiGRU → Conv 3×3 + BN + Mish)*: Substitui os dois módulos `GruBlock` de cada SRB por `Conv2d(3x3) + BatchNorm2d + Mish`.
   ```bash
   python main.py --srb 2 --variant no_gru_mish && python main.py --test --srb 2 --variant no_gru_mish --test_model CRNN
   ```
3. **`groupnorm`** *(BatchNorm2d → GroupNorm)*: Substitui `BatchNorm2d` por `GroupNorm(8, C)` no ramo SR e em `AffineModulate`, mantendo o `SVTRNet` pré-treinado intacto.
   ```bash
   python main.py --srb 2 --variant groupnorm && python main.py --test --srb 2 --variant groupnorm --test_model CRNN
   ```
4. **`no_residual`** *(Bloco Residual → Bloco Simples)*: Remove as somas residuais locais (`x + residual`) nos SRBs e a *skip connection* global antes do upsampling.
   ```bash
   python main.py --srb 2 --variant no_residual && python main.py --test --srb 2 --variant no_residual --test_model CRNN
   ```

### Experimentos Complementares (2 Análises Adicionais)
5. **`conv_mod`** *(AffineModulate → Conv 1×1 Simples)*: Substitui os 3 ramos `1x1` e a atenção de canal global de `AffineModulate` por uma única camada `Conv2d(128 -> 64, 1x1) + BatchNorm2d + PReLU` (`-31,6%` parâmetros totais).
   ```bash
   python main.py --srb 2 --variant conv_mod && python main.py --test --srb 2 --variant conv_mod --test_model CRNN
   ```
6. **`bilstm`** *(Aumento de Complexidade: BiGRU → BiLSTM)*: Substitui `GruBlock` por `LstmBlock` bidirecional (`nn.LSTM`) para avaliar se maior capacidade recorrente melhora a legibilidade do texto.
   ```bash
   python main.py --srb 2 --variant bilstm && python main.py --test --srb 2 --variant bilstm --test_model CRNN
   ```

> **Nota:** Variantes exploratórias adicionais (`no_gru` usando `Conv 3x3 + PReLU`, e `light_mam` reduzindo o MAM para `1+1+1` camadas Transformer) também estão disponíveis via `--variant`, mas não foram incluídas na análise comparativa final.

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
