# Pipeline Vivo — Detecção de Bacterial Spot

Aplicação Streamlit que executa um pipeline de visão computacional clássica estágio por estágio sobre imagens de folhas de pimentão (*Capsicum annuum*) potencialmente afetadas por *Xanthomonas campestris*. Apresentação destinada a banca acadêmica de Visão Computacional.

## Arquivos

- `app.py` — interface Streamlit, animação dos 9 estágios
- `pipeline.py` — `FeatureExtractor`, `PatchOracleMLP`, `add_spatial_context`, `is_leaf_patch`, `segment_image`, `quantify_infection` (extraídos de `Modelo.ipynb`)
- `oracle_mlp_model.pth` — pesos treinados do MLP (deve estar na raiz)
- `feature_extractor_config.pkl` — config do `FeatureExtractor` (`patch_size`, `feature_dim`)
- `.streamlit/config.toml` — tema escuro
- `requirements.txt` — dependências fixadas

## Como rodar

### Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`.

### Streamlit Community Cloud

1. Faça push deste repositório para o GitHub (incluindo `oracle_mlp_model.pth` e `feature_extractor_config.pkl` — somam menos de 100 KB).
2. Em [share.streamlit.io](https://share.streamlit.io), conecte sua conta GitHub e selecione o repositório.
3. Defina o arquivo principal como `app.py`. O Cloud lê `requirements.txt` automaticamente.
4. O `requirements.txt` já está configurado para wheel CPU-only do PyTorch (`torch==2.7.1+cpu`), evitando o limite de 2 GB da imagem.

## Onde colocar `oracle_mlp_model.pth`

`oracle_mlp_model.pth` e `feature_extractor_config.pkl` devem estar **no mesmo diretório de `app.py`** (raiz do projeto). O `load_pipeline()` em `pipeline.py` os procura por caminho relativo.

Caso queira apontar para outro local, edite a chamada em `app.py`:

```python
@st.cache_resource
def load_model():
    return load_pipeline(
        model_path="caminho/para/oracle_mlp_model.pth",
        config_path="caminho/para/feature_extractor_config.pkl",
    )
```

## Galeria de amostras

A sidebar exibe automaticamente até 4 imagens cujo nome corresponde ao padrão `*___JR_B.Spot*.JPG` na raiz do projeto.

## Os 9 estágios

1. **Imagem original** — entrada 256×256 RGB
2. **Decomposição em patches** — grade 16×16 animada
3. **Mosaico de features** — 5 mini-heatmaps (H, S, GLCM contrast, Laplacian var, Canny density)
4. **Contexto espacial 3×3** — convolução box, 15→30 features
5. **Máscara de background** — filtro HSV determinístico
6. **Inferência do MLP** — heatmap revelado em ordem decrescente de probabilidade
7. **Pós-processamento morfológico** — binarização → opening → closing
8. **Detecção de lesões** — connected components com paleta categórica
9. **Diagnóstico final** — 3 painéis + métricas + veredito textual
