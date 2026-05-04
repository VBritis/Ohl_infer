"""
Pipeline de visão computacional clássica para detecção de Bacterial Spot
em folhas de Capsicum annuum. Extraído de Modelo.ipynb.

Fluxo: Imagem 256x256 -> patches 16x16 -> 15 features (HSV+GLCM+Lap+Canny+flags)
       -> contexto espacial 3x3 (30 features) -> mascara HSV de background
       -> MLP (30->128->64->32->1) -> heatmap -> morfologia -> componentes conectados.
"""
import os
import pickle

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import graycomatrix, graycoprops


class FeatureExtractor:
    def __init__(self, patch_size=16):
        self.patch_size = patch_size
        self.feature_names = [
            'H_mean', 'S_mean', 'V_mean',
            'H_std',  'S_std',  'V_std',
            'HS_ratio', 'laplacian_var',
            'is_green', 'is_background',
            'GLCM_Contrast', 'GLCM_Correlation', 'GLCM_Energy', 'GLCM_Homogeneity',
            'Edge_Density'
        ]
        self.feature_dim = len(self.feature_names)

    def extract_patch_features(self, patch):
        """Recebe patch BGR (uint8) e devolve vetor de 15 features."""
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] /= 180.0
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0

        mean_hsv = np.mean(hsv, axis=(0, 1))
        std_hsv  = np.std(hsv,  axis=(0, 1))
        hs_ratio = mean_hsv[0] / (mean_hsv[1] + 1e-6)

        gray    = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var() / 1e4

        is_background = float(mean_hsv[1] < 0.15 and mean_hsv[2] < 0.25)
        is_green      = float(0.18 < mean_hsv[0] < 0.47 and mean_hsv[1] > 0.25)

        gray_q      = (gray // 8).astype(np.uint8)
        glcm        = graycomatrix(gray_q, distances=[1], angles=[0], levels=32, symmetric=True, normed=True)
        contrast    = graycoprops(glcm, 'contrast')[0, 0]    / 100.0
        correlation = (graycoprops(glcm, 'correlation')[0, 0] + 1.0) / 2.0
        energy      = graycoprops(glcm, 'energy')[0, 0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

        edges        = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / (self.patch_size ** 2)

        return np.nan_to_num(
            np.concatenate([mean_hsv, std_hsv,
                            [hs_ratio, lap_var, is_green, is_background,
                             contrast, correlation, energy, homogeneity, edge_density]]),
            nan=0.0, posinf=1.0, neginf=0.0
        )

    def image_to_patches_array(self, img_bgr, img_size=(256, 256)):
        """Versao in-memory de image_to_patches: aceita ndarray BGR direto."""
        if img_bgr is None:
            return None, None
        img = cv2.resize(img_bgr, img_size)
        h, w = img.shape[:2]
        grid_y, grid_x = h // self.patch_size, w // self.patch_size
        features_list = [
            self.extract_patch_features(
                img[i*self.patch_size:(i+1)*self.patch_size,
                    j*self.patch_size:(j+1)*self.patch_size]
            )
            for i in range(grid_y) for j in range(grid_x)
        ]
        return img, np.array(features_list)

    def image_to_patches(self, image_path, img_size=(256, 256)):
        img = cv2.imread(image_path)
        return self.image_to_patches_array(img, img_size)


def is_leaf_patch(features):
    """Mascara HSV deterministica: aceita patches com tom de verde/amarelo-verde."""
    H, S, V = features[:, 0], features[:, 1], features[:, 2]
    return (H > 0.08) & (H < 0.52) & (S > 0.12) & (V > 0.10)


def add_spatial_context(features, grid_y, grid_x):
    """Concatena media dos 8 vizinhos (janela 3x3) a cada patch. 15 -> 30 features."""
    F       = features.reshape(grid_y, grid_x, -1)
    context = np.zeros_like(F)
    for i in range(grid_y):
        for j in range(grid_x):
            i0, i1 = max(0, i-1), min(grid_y, i+2)
            j0, j1 = max(0, j-1), min(grid_x, j+2)
            vizinhos      = F[i0:i1, j0:j1].reshape(-1, F.shape[-1])
            context[i, j] = vizinhos.mean(axis=0)
    return np.concatenate([F, context], axis=-1).reshape(-1, features.shape[-1] * 2)


class PatchOracleMLP(nn.Module):
    def __init__(self, input_dim, dropout=0.3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64,  32),        nn.BatchNorm1d(32),  nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(32,  1)
        )

    def forward(self, x):
        return self.model(x)

    def predict_proba(self, x):
        return torch.sigmoid(self.model(x))


def segment_image_array(img_bgr, extractor, oracle_model, device):
    """Variante in-memory de segment_image. Devolve (img, heatmap, features_ctx)."""
    img, features = extractor.image_to_patches_array(img_bgr)
    if features is None:
        return None, None, None

    grid_y = img.shape[0] // extractor.patch_size
    grid_x = img.shape[1] // extractor.patch_size

    features_ctx = add_spatial_context(features, grid_y, grid_x)
    bg_mask      = ~is_leaf_patch(features_ctx[:, :extractor.feature_dim])

    oracle_model.eval()
    with torch.no_grad():
        probs = oracle_model.predict_proba(
            torch.tensor(features_ctx, dtype=torch.float32, device=device)
        ).cpu().numpy().flatten()

    probs[bg_mask] = 0.0
    return img, probs.reshape(grid_y, grid_x), features_ctx


def segment_image(image_path, extractor, oracle_model, device):
    img = cv2.imread(image_path)
    return segment_image_array(img, extractor, oracle_model, device)


def quantify_infection(heatmap, patch_size=16, threshold=0.5, min_lesion_patches=4):
    binary = (heatmap > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
    clean  = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    if len(stats) > 1:
        valid        = stats[1:, cv2.CC_STAT_AREA] >= min_lesion_patches
        lesion_areas = (stats[1:][valid][:, cv2.CC_STAT_AREA] * patch_size**2).tolist() if valid.any() else []
    else:
        valid        = np.array([], dtype=bool)
        lesion_areas = []

    return {
        "infection_ratio":  int(clean.sum()) / heatmap.size,
        "n_lesions":        int(valid.sum()) if len(valid) else 0,
        "lesion_areas_px2": lesion_areas,
        "mean_lesion_px2":  float(np.mean(lesion_areas)) if lesion_areas else 0.0,
        "labels_map":       labels,
        "clean_mask":       clean,
        "binary_mask":      binary,
        "opened_mask":      opened,
    }


def load_pipeline(model_path='oracle_mlp_model.pth', config_path='feature_extractor_config.pkl'):
    """Carrega extrator + modelo treinado + escolhe device. Levanta FileNotFoundError claro."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config do extrator nao encontrada: {config_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Pesos do modelo nao encontrados: {model_path}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(config_path, 'rb') as f:
        config = pickle.load(f)
    extractor = FeatureExtractor(patch_size=config['patch_size'])

    input_dim = config['feature_dim'] * 2  # *2 por causa do contexto espacial
    model     = PatchOracleMLP(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    return extractor, model, device


def compute_full_pipeline(img_bgr, extractor, model, device):
    """Roda o pipeline completo de uma vez e devolve todos os resultados intermediarios.
    Usado pelo app.py: a animacao depois e' puramente visual sobre estes resultados."""
    img, features = extractor.image_to_patches_array(img_bgr)
    if features is None:
        return None

    grid_y = img.shape[0] // extractor.patch_size
    grid_x = img.shape[1] // extractor.patch_size

    features_ctx  = add_spatial_context(features, grid_y, grid_x)
    is_leaf       = is_leaf_patch(features_ctx[:, :extractor.feature_dim])
    bg_mask       = ~is_leaf

    model.eval()
    with torch.no_grad():
        probs_raw = model.predict_proba(
            torch.tensor(features_ctx, dtype=torch.float32, device=device)
        ).cpu().numpy().flatten()

    probs_filtered = probs_raw.copy()
    probs_filtered[bg_mask] = 0.0
    heatmap = probs_filtered.reshape(grid_y, grid_x)

    metrics = quantify_infection(heatmap, extractor.patch_size)

    return {
        'img_bgr':       img,
        'features':      features,
        'features_ctx':  features_ctx,
        'bg_mask':       bg_mask.reshape(grid_y, grid_x),
        'is_leaf':       is_leaf.reshape(grid_y, grid_x),
        'probs_raw':     probs_raw.reshape(grid_y, grid_x),
        'heatmap':       heatmap,
        'metrics':       metrics,
        'grid_y':        grid_y,
        'grid_x':        grid_x,
        'leaf_count':    int(is_leaf.sum()),
    }
