"""
Pipeline Vivo — Streamlit app que executa o pipeline de visao computacional
estagio por estagio com pausas controladas para apresentacao em banca academica.
"""
import glob
import hashlib
import io
import os
import time

import cv2
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from pipeline import (
    add_spatial_context,
    compute_full_pipeline,
    is_leaf_patch,
    load_pipeline,
    quantify_infection,
)


# =============================================================================
# Configuracao da pagina
# =============================================================================
st.set_page_config(
    page_title="Pipeline Vivo — Detecao de Bacterial Spot",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4 {
    font-family: 'Inter', sans-serif;
    letter-spacing: -0.02em;
}

.main .block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

.viz-card {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.35);
}

.narration {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-left: 4px solid #7FE787;
    border-radius: 12px;
    padding: 24px 22px;
    min-height: 480px;
    transition: all 0.4s ease;
}

.narration .stage-num {
    color: #7FE787;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.narration .stage-title {
    color: #fafafa;
    font-size: 22px;
    font-weight: 600;
    margin-bottom: 14px;
    line-height: 1.25;
}

.narration .stage-body {
    color: #cccccc;
    font-size: 15px;
    line-height: 1.65;
}

.narration .stage-body code {
    background: #2a2a2a;
    padding: 2px 6px;
    border-radius: 4px;
    color: #7FE787;
    font-size: 13px;
}

.metric-big {
    background: #1a1a1a;
    border: 1px solid #2a2a2a;
    border-radius: 12px;
    padding: 22px 18px;
    text-align: center;
}
.metric-big .label {
    color: #888;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-bottom: 8px;
}
.metric-big .value {
    font-size: 42px;
    font-weight: 700;
    line-height: 1;
}
.metric-big .sub {
    color: #888;
    font-size: 12px;
    margin-top: 6px;
}

.diag-card {
    background: #1a1a1a;
    border-radius: 12px;
    padding: 22px;
    border: 1px solid #2a2a2a;
}
.diag-card .verdict {
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 12px;
}
.diag-card .lesion-list {
    color: #aaa;
    font-size: 13px;
    line-height: 1.7;
    max-height: 180px;
    overflow-y: auto;
}

.gallery-thumb {
    border: 2px solid transparent;
    border-radius: 8px;
    transition: border 0.2s;
}
.gallery-thumb.selected {
    border-color: #7FE787;
}

div[data-testid="stImage"] img {
    border-radius: 8px;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# Recursos cacheados
# =============================================================================
@st.cache_resource
def load_model():
    return load_pipeline(
        model_path="oracle_mlp_model.pth",
        config_path="feature_extractor_config.pkl",
    )


def _hash_bytes(b):
    return hashlib.md5(b).hexdigest()


@st.cache_data(hash_funcs={bytes: _hash_bytes}, show_spinner=False)
def run_pipeline_cached(image_bytes):
    extractor, model, device = load_model()
    pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_rgb = np.array(pil)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return compute_full_pipeline(img_bgr, extractor, model, device)


# =============================================================================
# Helpers de visualizacao
# =============================================================================
PATCH = 16
CANVAS = 256


def bgr_to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def upscale_grid(grid_2d, factor=PATCH, interp=cv2.INTER_NEAREST):
    """Upscale array (16,16) -> (256,256)."""
    return cv2.resize(grid_2d.astype(np.float32),
                      (grid_2d.shape[1] * factor, grid_2d.shape[0] * factor),
                      interpolation=interp)


def colorize(grid_2d, cmap_name="RdYlGn_r", vmin=0.0, vmax=1.0):
    g = np.clip((grid_2d - vmin) / (vmax - vmin + 1e-9), 0, 1)
    return (plt.get_cmap(cmap_name)(g)[:, :, :3] * 255).astype(np.uint8)


def blend(a, b, alpha):
    return (a.astype(np.float32) * (1 - alpha) + b.astype(np.float32) * alpha).astype(np.uint8)


def narration_html(stage_num, total, title, body):
    return f"""
    <div class="narration">
        <div class="stage-num">Estagio {stage_num} / {total}</div>
        <div class="stage-title">{title}</div>
        <div class="stage-body">{body}</div>
    </div>
    """


# =============================================================================
# Renderizacao dos estagios
# =============================================================================
def render_stage_1(slot_viz, slot_text, ctx, speed):
    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    slot_viz.image(img_rgb, caption="Entrada — 256×256 RGB", use_container_width=True)
    slot_text.markdown(narration_html(
        1, 9, "Imagem de entrada",
        "256×256 RGB. Folha de <i>Capsicum annuum</i> potencialmente afetada por "
        "<i>Xanthomonas campestris</i> pv. <i>vesicatoria</i> (Bacterial Spot). "
        "Toda a analise opera sobre esta resolucao fixa para garantir invariancia de escala."
    ), unsafe_allow_html=True)
    time.sleep(speed)


def render_stage_2(slot_viz, slot_text, ctx, speed):
    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    slot_text.markdown(narration_html(
        2, 9, "Decomposicao em patches 16×16",
        "Sliding window classico (Viola-Jones, HOG+SVM): o classificador e' a unidade local. "
        "Imagem 256×256 -> grade <code>16×16</code> de 256 patches. "
        "Cada patch sera tratado independentemente nas etapas seguintes."
    ), unsafe_allow_html=True)
    time.sleep(speed * 0.4)

    overlay = img_rgb.copy()
    sub_delay = max(0.015, speed * 0.04)

    for k in range(1, 17):
        frame = img_rgb.copy()
        for i in range(1, k + 1):
            y = i * PATCH - 1
            cv2.line(frame, (0, y), (CANVAS - 1, y), (255, 255, 255), 1, cv2.LINE_AA)
        blended = blend(img_rgb, frame, 0.85)
        slot_viz.image(blended, use_container_width=True)
        time.sleep(sub_delay)

    full_h = img_rgb.copy()
    for i in range(1, 17):
        y = i * PATCH - 1
        cv2.line(full_h, (0, y), (CANVAS - 1, y), (255, 255, 255), 1, cv2.LINE_AA)

    for k in range(1, 17):
        frame = full_h.copy()
        for j in range(1, k + 1):
            x = j * PATCH - 1
            cv2.line(frame, (x, 0), (x, CANVAS - 1), (255, 255, 255), 1, cv2.LINE_AA)
        blended = blend(img_rgb, frame, 0.85)
        slot_viz.image(blended, use_container_width=True)
        time.sleep(sub_delay)

    time.sleep(speed * 0.6)


def render_stage_3(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        3, 9, "Mosaico de features por patch",
        "15 features por patch em tres familias: "
        "<b>cor</b> (HSV: media e desvio), "
        "<b>textura</b> (GLCM Haralick: contrast, correlation, energy, homogeneity), "
        "<b>gradiente</b> (variancia do Laplaciano + densidade de Canny). "
        "Cada feature reduz um patch de 768 valores (16×16×3) a um escalar interpretavel."
    ), unsafe_allow_html=True)

    features = ctx['features']
    grid_y, grid_x = ctx['grid_y'], ctx['grid_x']

    feature_panels = [
        (0,  'H mean',        'viridis'),
        (1,  'S mean',        'viridis'),
        (10, 'GLCM Contrast', 'magma'),
        (7,  'Laplacian var', 'inferno'),
        (14, 'Canny density', 'gray'),
    ]

    sub_delay = max(0.05, speed * 0.45)

    for n_visible in range(1, len(feature_panels) + 1):
        fig, axes = plt.subplots(1, 5, figsize=(18, 4), facecolor='#1a1a1a')
        for k, (idx, name, cmap_name) in enumerate(feature_panels):
            ax = axes[k]
            ax.set_facecolor('#1a1a1a')
            if k < n_visible:
                fmap = features[:, idx].reshape(grid_y, grid_x)
                fmap_n = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-9)
                ax.imshow(fmap_n, cmap=cmap_name, interpolation='nearest', vmin=0, vmax=1)
                ax.set_title(name, color='white', fontsize=14, pad=10)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        plt.tight_layout()
        slot_viz.pyplot(fig, use_container_width=True)
        plt.close(fig)
        time.sleep(sub_delay)

    time.sleep(speed * 0.8)


def render_stage_4(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        4, 9, "Contexto espacial 3×3",
        "Convolucao box (1/9) sobre o feature map. Suplementa o vies de localidade "
        "que CNNs trariam por arquitetura. <code>15 -> 30</code> features por patch: "
        "as 15 originais concatenadas com a media das 15 features dos 8 vizinhos. "
        "Uma nervura isolada tem vizinhos uniformes; uma lesao real tende a ter vizinhos tambem alterados."
    ), unsafe_allow_html=True)

    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    grid_y, grid_x = ctx['grid_y'], ctx['grid_x']

    probs = ctx['probs_raw'] * ctx['is_leaf']
    if probs.max() > 0.1:
        flat_idx = int(np.argmax(probs))
    else:
        leaf_idxs = np.argwhere(ctx['is_leaf'])
        if len(leaf_idxs):
            i, j = leaf_idxs[len(leaf_idxs) // 2]
            flat_idx = i * grid_x + j
        else:
            flat_idx = (grid_y // 2) * grid_x + (grid_x // 2)

    ci, cj = flat_idx // grid_x, flat_idx % grid_x
    ci = max(1, min(grid_y - 2, ci))
    cj = max(1, min(grid_x - 2, cj))

    canvas = img_rgb.copy()
    cyan = (0, 255, 255)

    y0 = (ci - 1) * PATCH
    x0 = (cj - 1) * PATCH
    y1 = (ci + 2) * PATCH
    x1 = (cj + 2) * PATCH
    cv2.rectangle(canvas, (x0, y0), (x1, y1), cyan, 2)

    yc_center = ci * PATCH + PATCH // 2
    xc_center = cj * PATCH + PATCH // 2
    cv2.rectangle(canvas, (cj * PATCH, ci * PATCH),
                  ((cj + 1) * PATCH, (ci + 1) * PATCH),
                  (255, 255, 255), 2)

    n_arrows = 8
    sub_delay = max(0.04, speed * 0.18)
    neighbors = [(-1, -1), (-1, 0), (-1, 1),
                 (0, -1),           (0, 1),
                 (1, -1),  (1, 0),  (1, 1)]

    for step in range(n_arrows + 1):
        frame = canvas.copy()
        for k in range(min(step, n_arrows)):
            di, dj = neighbors[k]
            ny = (ci + di) * PATCH + PATCH // 2
            nx = (cj + dj) * PATCH + PATCH // 2
            cv2.arrowedLine(frame, (nx, ny), (xc_center, yc_center),
                            cyan, 2, tipLength=0.3, line_type=cv2.LINE_AA)
        cv2.putText(frame, "3x3 -> media -> +15 feats",
                    (8, CANVAS - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cyan, 1, cv2.LINE_AA)
        slot_viz.image(frame, use_container_width=True)
        time.sleep(sub_delay)

    time.sleep(speed * 0.6)


def render_stage_5(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        5, 9, "Mascara de background (filtro HSV)",
        "Filtro HSV deterministico: <code>0.08 &lt; H &lt; 0.52</code>, "
        "<code>S &gt; 0.12</code>, <code>V &gt; 0.10</code>. Aplicado <b>APOS</b> o contexto "
        "(preserva integridade na borda da folha) e <b>ANTES</b> do MLP. "
        "Prior bayesiano duro: <code>P(doenca | background) = 0</code>. "
        "O classificador nao desperdica capacidade aprendendo a rejeitar fundo."
    ), unsafe_allow_html=True)

    img_rgb  = bgr_to_rgb(ctx['img_bgr'])
    bg_full  = upscale_grid(ctx['bg_mask'].astype(np.float32)).astype(bool)
    red      = np.zeros_like(img_rgb)
    red[..., 0] = 220
    red[..., 1] = 30
    red[..., 2] = 30

    n_steps = 12
    for k in range(n_steps + 1):
        a = (k / n_steps) * 0.55
        frame = img_rgb.copy()
        if a > 0:
            frame[bg_full] = blend(img_rgb[bg_full], red[bg_full], a)
        slot_viz.image(frame, use_container_width=True)
        time.sleep(max(0.025, speed * 0.07))

    time.sleep(speed * 0.6)


def render_stage_6(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        6, 9, "Inferencia do MLP — P(doenca | features)",
        "MLP <code>30 -> 128 -> 64 -> 32 -> 1</code> com BatchNorm + Dropout + ReLU. "
        "Treinado com <b>Focal Loss</b> (α=0.25, γ=2) que mitiga rotulos ruidosos "
        "no regime <i>Multiple Instance Learning</i>: a label da imagem (sadia/doente) "
        "e' propagada a todos os patches, mas focal loss prioriza patches dificeis "
        "e ignora os faceis. Heatmap revelado em ordem decrescente de probabilidade."
    ), unsafe_allow_html=True)

    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    heatmap = ctx['heatmap']
    grid_y, grid_x = ctx['grid_y'], ctx['grid_x']

    flat_probs = heatmap.flatten()
    order = np.argsort(flat_probs)[::-1]
    valid_order = [idx for idx in order if flat_probs[idx] > 0.001]

    revealed = np.zeros_like(heatmap)
    batch = 6
    sub_delay = max(0.03, speed * 0.08)

    for k in range(0, len(valid_order), batch):
        for idx in valid_order[k:k+batch]:
            i, j = idx // grid_x, idx % grid_x
            revealed[i, j] = heatmap[i, j]

        hmap_full = upscale_grid(revealed)
        colored   = colorize(hmap_full, cmap_name="RdYlGn_r")
        mask      = (hmap_full > 0).astype(np.float32)[..., None]
        frame     = (img_rgb.astype(np.float32) * (1 - mask * 0.65)
                     + colored.astype(np.float32) * mask * 0.65).astype(np.uint8)
        slot_viz.image(frame, use_container_width=True)
        time.sleep(sub_delay)

    if not valid_order:
        slot_viz.image(img_rgb, use_container_width=True)

    time.sleep(speed * 0.8)


def render_stage_7(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        7, 9, "Pos-processamento morfologico",
        "Morfologia binaria com kernel eliptico <code>3×3</code>. "
        "<b>Opening</b> (erosao -> dilatacao) remove ruido pontual. "
        "<b>Closing</b> (dilatacao -> erosao) preenche gaps internos das lesoes. "
        "Kernel circular evita vies direcional que kernels retangulares introduzem."
    ), unsafe_allow_html=True)

    metrics = ctx['metrics']
    binary  = metrics['binary_mask']
    opened  = metrics['opened_mask']
    closed  = metrics['clean_mask']

    titles = ["Binarizacao\n(threshold 0.5)", "Opening\n(remove ruido)", "Closing\n(preenche gaps)"]
    masks  = [binary, opened, closed]

    sub_delay = max(0.4, speed * 1.0)

    for n_visible in range(1, 4):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor='#1a1a1a')
        for k in range(3):
            ax = axes[k]
            ax.set_facecolor('#1a1a1a')
            if k < n_visible:
                m_full = upscale_grid(masks[k])
                ax.imshow(m_full, cmap='Greens', vmin=0, vmax=1, interpolation='nearest')
                ax.set_title(titles[k], color='white', fontsize=12, pad=10)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        plt.tight_layout()
        slot_viz.pyplot(fig, use_container_width=True)
        plt.close(fig)
        time.sleep(sub_delay)

    time.sleep(speed * 0.5)


def render_stage_8(slot_viz, slot_text, ctx, speed):
    slot_text.markdown(narration_html(
        8, 9, "Deteccao de lesoes — connected components",
        "<i>Two-pass connected components labeling</i> sobre a mascara limpa. "
        "Filtro <code>area &gt;= 4 patches</code> (1024 px²) descarta deteccoes "
        "nao-confiaveis. Cada lesao recebe um id unico e e' colorida individualmente."
    ), unsafe_allow_html=True)

    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    metrics = ctx['metrics']
    labels  = metrics['labels_map']
    clean   = metrics['clean_mask']

    if labels.max() == 0:
        slot_viz.image(img_rgb, use_container_width=True)
        time.sleep(speed)
        return

    _, _, stats, _ = cv2.connectedComponentsWithStats(clean)
    valid_labels = [lbl for lbl in range(1, labels.max() + 1)
                    if stats[lbl, cv2.CC_STAT_AREA] >= 4]

    palette = (plt.get_cmap('tab20')(np.linspace(0, 1, max(20, len(valid_labels))))[:, :3] * 255).astype(np.uint8)

    labels_full = upscale_grid(labels.astype(np.float32)).astype(np.int32)

    accumulated = img_rgb.copy()
    fade_steps = 4
    sub_delay  = max(0.04, speed * 0.12)

    for k, lbl in enumerate(valid_labels):
        color = palette[k % len(palette)]
        mask = (labels_full == lbl)
        if not mask.any():
            continue
        target = accumulated.copy()
        target[mask] = blend(img_rgb[mask], np.broadcast_to(color, img_rgb[mask].shape).copy(), 0.6)

        for s in range(1, fade_steps + 1):
            a = s / fade_steps
            frame = blend(accumulated, target, a)
            slot_viz.image(frame, use_container_width=True)
            time.sleep(sub_delay)
        accumulated = target

    time.sleep(speed * 0.8)


def render_stage_9(slot_viz, slot_text, ctx, speed):
    img_rgb = bgr_to_rgb(ctx['img_bgr'])
    heatmap = ctx['heatmap']
    metrics = ctx['metrics']

    hmap_full = upscale_grid(heatmap)
    mask_full = upscale_grid(metrics['clean_mask']).astype(bool)

    overlay = img_rgb.copy()
    red = np.array([220, 30, 30], dtype=np.uint8)
    overlay[mask_full] = (img_rgb[mask_full] * 0.45 + red * 0.55).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#1a1a1a')
    for ax in axes:
        ax.set_facecolor('#1a1a1a')
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original", color='white', fontsize=14, pad=10)
    axes[1].imshow(hmap_full, cmap='RdYlGn_r', vmin=0, vmax=1)
    axes[1].set_title("Heatmap P(doenca)", color='white', fontsize=14, pad=10)
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay diagnostico", color='white', fontsize=14, pad=10)
    plt.tight_layout()
    slot_viz.pyplot(fig, use_container_width=True)
    plt.close(fig)

    ratio = metrics['infection_ratio']
    if ratio < 0.05:
        verdict = "✓ Folha sadia ou infeccao subclinica"
        color   = "#7FE787"
    elif ratio < 0.25:
        verdict = "⚠ Infeccao moderada — monitoramento recomendado"
        color   = "#F4D35E"
    else:
        verdict = "✗ Infeccao avancada — intervencao fitossanitaria urgente"
        color   = "#E94F4F"

    areas_html = ""
    if metrics['lesion_areas_px2']:
        sorted_areas = sorted(metrics['lesion_areas_px2'], reverse=True)
        areas_html = "<div class='lesion-list'>" + "<br>".join(
            f"&bull; Lesao #{i+1}: <b>{int(a):,} px²</b>".replace(",", ".")
            for i, a in enumerate(sorted_areas)
        ) + "</div>"
    else:
        areas_html = "<div class='lesion-list'>Nenhuma lesao detectada acima do limiar.</div>"

    slot_text.markdown(f"""
    <div class="diag-card">
        <div class="stage-num" style="color:#7FE787; font-size:13px; letter-spacing:0.18em; text-transform:uppercase; margin-bottom:6px;">
            Estagio 9 / 9 — Diagnostico
        </div>
        <div class="verdict" style="color:{color};">{verdict}</div>
        <div style="color:#aaa; font-size:14px; margin-bottom:10px;">
            Area infectada total: <b style="color:#fafafa;">{ratio:.1%}</b> da imagem<br>
            Lesoes acima do limiar: <b style="color:#fafafa;">{metrics['n_lesions']}</b><br>
            Area media por lesao: <b style="color:#fafafa;">{metrics['mean_lesion_px2']:,.0f} px²</b>
        </div>
        <div style="color:#888; font-size:12px; margin-top:14px; margin-bottom:6px; letter-spacing:0.1em; text-transform:uppercase;">
            Detalhamento
        </div>
        {areas_html}
    </div>
    """.replace(",", "."), unsafe_allow_html=True)


# =============================================================================
# Sidebar
# =============================================================================
def render_sidebar():
    st.sidebar.markdown("## Pipeline Vivo")
    st.sidebar.markdown(
        "<div style='color:#888; font-size:13px; margin-bottom:18px;'>"
        "Pipeline classico de visao computacional para deteccao de "
        "<i>Bacterial Spot</i> em <i>Capsicum annuum</i>."
        "</div>", unsafe_allow_html=True
    )

    uploaded = st.sidebar.file_uploader(
        "Carregar imagem (JPG/PNG)", type=["jpg", "jpeg", "png"]
    )

    st.sidebar.markdown("##### Galeria de exemplos")
    sample_paths = sorted(glob.glob("*___JR_B.Spot*.JPG"))
    cols = st.sidebar.columns(2)
    selected_sample = st.session_state.get("selected_sample")

    for idx, path in enumerate(sample_paths[:4]):
        with cols[idx % 2]:
            try:
                thumb = Image.open(path)
                st.image(thumb, use_container_width=True)
                if st.button(f"Amostra {idx+1}", key=f"sample_{idx}", use_container_width=True):
                    st.session_state["selected_sample"] = path
                    st.session_state["uploaded_bytes"] = open(path, "rb").read()
                    st.session_state["pipeline_ready"] = True
                    st.session_state["current_stage"] = 0
                    st.session_state["playing"] = False
                    st.rerun()
            except Exception:
                pass

    st.sidebar.markdown("---")
    speed = st.sidebar.slider(
        "Velocidade da animacao (s)",
        min_value=0.1, max_value=1.5, value=0.5, step=0.05,
        help="Pausa entre estagios principais. Sub-passos sao proporcionais."
    )

    if uploaded is not None:
        bytes_data = uploaded.getvalue()
        if st.session_state.get("uploaded_bytes") != bytes_data:
            st.session_state["uploaded_bytes"] = bytes_data
            st.session_state["selected_sample"] = None
            st.session_state["pipeline_ready"] = True
            st.session_state["current_stage"] = 0
            st.session_state["playing"] = False

    has_image = "uploaded_bytes" in st.session_state and st.session_state["uploaded_bytes"]

    btn_col1, btn_col2 = st.sidebar.columns(2)
    with btn_col1:
        play = st.button("▶ Executar", use_container_width=True, type="primary",
                         disabled=not has_image)
    with btn_col2:
        reset = st.button("⟲ Reiniciar", use_container_width=True)

    if reset:
        for k in ["uploaded_bytes", "selected_sample", "pipeline_ready",
                  "current_stage", "playing"]:
            st.session_state.pop(k, None)
        st.rerun()

    return play, speed, has_image


# =============================================================================
# Main
# =============================================================================
def main():
    st.markdown(
        "<h1 style='margin-bottom:0;'>🌿 Pipeline Vivo</h1>"
        "<p style='color:#888; margin-top:4px; margin-bottom:24px;'>"
        "Visao computacional classica, estagio por estagio: veja o algoritmo pensar."
        "</p>", unsafe_allow_html=True
    )

    play, speed, has_image = render_sidebar()

    col_viz, col_text = st.columns([7, 3], gap="large")
    with col_viz:
        st.markdown("<div class='viz-card'>", unsafe_allow_html=True)
        slot_viz = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)
    with col_text:
        slot_text = st.empty()

    try:
        load_model()
    except FileNotFoundError as e:
        st.error(f"Erro ao carregar modelo: {e}")
        st.info("Verifique que `oracle_mlp_model.pth` e `feature_extractor_config.pkl` "
                "estao no mesmo diretorio de `app.py`.")
        return

    if not has_image:
        slot_viz.markdown(
            "<div style='height:480px; display:flex; align-items:center; justify-content:center; "
            "color:#666; font-size:15px; border:2px dashed #2a2a2a; border-radius:12px;'>"
            "Carregue uma imagem na barra lateral ou selecione uma amostra para comecar"
            "</div>", unsafe_allow_html=True
        )
        slot_text.markdown(narration_html(
            0, 9, "Aguardando imagem",
            "Carregue uma folha de pimentao na barra lateral ou escolha uma das amostras. "
            "O pipeline executara em 9 estagios anotados, da imagem de entrada ate o diagnostico final."
        ), unsafe_allow_html=True)
        return

    image_bytes = st.session_state["uploaded_bytes"]

    with st.spinner("Computando pipeline..."):
        try:
            ctx = run_pipeline_cached(image_bytes)
        except Exception as e:
            st.error(f"Falha na execucao do pipeline: {e}")
            return

    if ctx is None or ctx['leaf_count'] < 4:
        slot_viz.image(
            cv2.cvtColor(ctx['img_bgr'], cv2.COLOR_BGR2RGB) if ctx else np.zeros((256,256,3), dtype=np.uint8),
            use_container_width=True
        )
        slot_text.markdown(narration_html(
            0, 9, "Nenhuma folha detectada",
            "A mascara HSV nao identificou patches suficientes com tons de folha "
            "(<code>0.08 &lt; H &lt; 0.52</code>, <code>S &gt; 0.12</code>). "
            "Carregue uma imagem com folha em primeiro plano e iluminacao adequada."
        ), unsafe_allow_html=True)
        st.warning("Nenhuma folha detectada — pipeline abortado.")
        return

    if play:
        stages = [
            render_stage_1,
            render_stage_2,
            render_stage_3,
            render_stage_4,
            render_stage_5,
            render_stage_6,
            render_stage_7,
            render_stage_8,
            render_stage_9,
        ]
        for fn in stages:
            fn(slot_viz, slot_text, ctx, speed)
    else:
        slot_viz.image(bgr_to_rgb(ctx['img_bgr']),
                       caption="Pronto. Clique em ▶ Executar Pipeline.",
                       use_container_width=True)
        slot_text.markdown(narration_html(
            0, 9, "Pronto para executar",
            f"Imagem carregada: <code>{CANVAS}×{CANVAS}</code> RGB. "
            f"<br>Patches de folha detectados: <b>{ctx['leaf_count']}</b> / 256. "
            "<br><br>Clique em <b>▶ Executar Pipeline</b> na barra lateral."
        ), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
