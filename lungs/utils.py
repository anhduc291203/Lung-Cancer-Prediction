# pylint: disable=missing-docstring
import os
import numpy as np
import gdown
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")


# =========================
# Checkpoints
# =========================
REMOTE_CKPTS = {
    'cancer_fine_tuned': {
        'url': '1Zc8KdEz9JUfkT1ZsG9ELYReUPbVapbQC',
        'md5': 'cd5271617e090859f73a727da81cc2e3'
    },
    'i3d_imagenet': {
        'url': '1FMWHGFYPjuvpgzkGm-_gYKdXpmv5fOq2',
        'md5': 'f1408b50e5871153516fe87932121745'
    }
}


def load_pretrained_ckpt(ckpt, data_dir):
    if ckpt in REMOTE_CKPTS:
        download_ckpt(data_dir, ckpt, REMOTE_CKPTS[ckpt])

    predefined = Path(data_dir) / 'checkpoints' / ckpt
    ckpt_dir = predefined if predefined.exists() else Path(ckpt)

    pre_trained_ckpt = ckpt_dir / 'model.ckpt'
    print('\nINFO: Loading pre-trained model:', pre_trained_ckpt)
    return str(pre_trained_ckpt)


def download_ckpt(data_dir, name, info):
    ckpt_dir = Path(data_dir) / 'checkpoints' / name

    if ckpt_dir.exists():
        print(f'\nINFO: {name} already downloaded.')
        return

    print(f'\nINFO: Downloading {name}...')

    url = f'https://drive.google.com/uc?id={info["url"]}'
    zip_path = ckpt_dir.with_suffix('.zip')

    gdown.cached_download(
        url,
        str(zip_path),
        md5=info['md5'],
        postprocess=gdown.extractall,
        quiet=False
    )

    os.remove(zip_path)


# =========================
# Metrics
# =========================
def compute_auc(y_true, y_pred):
    return roc_auc_score(y_true, y_pred)


def compute_accuracy(y_true, y_pred, threshold=0.5):
    y_pred_bin = (y_pred > threshold).astype(int)
    return (y_pred_bin == y_true).mean()


# =========================
# Plotting
# =========================
def plot_loss(val_loss, tr_loss, plots_dir):
    plt.figure(figsize=(10, 5))
    plt.plot(val_loss, label='Val Loss')
    plt.plot(tr_loss, label='Train Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(Path(plots_dir) / 'loss.png')
    plt.close()


def plot_acc_auc(val_acc, tr_acc, val_auc, tr_auc, plots_dir):
    plt.figure(figsize=(10, 5))
    plt.plot(val_acc, label='Val Acc')
    plt.plot(tr_acc, label='Train Acc')
    plt.plot(val_auc, label='Val AUC')
    plt.plot(tr_auc, label='Train AUC')
    plt.legend()
    plt.savefig(Path(plots_dir) / 'metrics.png')
    plt.close()


def plot_roc(y_true, y_pred, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)

    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC={auc:.3f}')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.savefig(save_path)
    plt.close()


# =========================
# IO helpers
# =========================
def write_number_list(lst, f_name):
    np.savez(str(f_name) + '.npz', np.array(lst))


def load_npz_as_list(path):
    return np.load(path)['arr_0'].tolist()


# =========================
# Data helpers
# =========================
def batcher(iterable, batch_size=1):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]


def load_data_list(path):
    data = []
    with open(path) as f:
        for line in f:
            volume_path, label = line.strip().split()
            data.append((volume_path, int(label)))
    return data


def get_list_labels(coupled_data):
    return np.array([l for _, l in coupled_data], dtype=np.int64)


# =========================
# Windowing
# =========================
def apply_window(volume):
    min_bound = -1000.0
    max_bound = 400.0

    volume = (volume - min_bound) / (max_bound - min_bound)
    volume = np.clip(volume, 0, 1)

    volume = (volume * 2) - 1  # normalize [-1, 1]

    # add RGB channel
    volume = np.stack([volume]*3, axis=-1)

    return volume.astype(np.float32)