import matplotlib.pyplot as plt
import numpy as np

def save_pred_vs_real(y_true, y_pred, path):
    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    mn, mx = float(np.min(y_true)), float(np.max(y_true))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("Réel (MPa)")
    plt.ylabel("Prédit (MPa)")
    plt.title("Prédit vs Réel")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def save_residuals(y_pred, residuals, path):
    plt.figure(figsize=(7,4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Prédit (MPa)")
    plt.ylabel("Résidu (Réel - Prédit)")
    plt.title("Résidus vs Prédiction")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def save_residuals_hist(residuals, path):
    plt.figure(figsize=(7,4))
    plt.hist(residuals, bins=30)
    plt.xlabel("Résidu (MPa)")
    plt.ylabel("Fréquence")
    plt.title("Histogramme des résidus")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
