import numpy as np
import os
import cv2
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score

BASE_DIR = 'data/chest_xray'

def load_data(split: str='train') -> dict:
    normal = 'NORMAL'
    pneu = 'PNEUMONIA'
    split = split.lower()

    DATA_DIR = Path(os.path.join(BASE_DIR, split))
    if not DATA_DIR.exists():
        raise FileNotFoundError(f'Path: "{DATA_DIR}" does not exist.')

    images = []
    labels = []

    for img_file in os.listdir(os.path.join(DATA_DIR, normal)):
        image = cv2.imread(os.path.join(DATA_DIR, normal, img_file))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_NEAREST).reshape(-1)
        images.append(image)
        labels.append(1)

    for img_file in os.listdir(os.path.join(DATA_DIR, pneu)):
        image = cv2.imread(os.path.join(DATA_DIR, pneu, img_file))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_NEAREST).reshape(-1)
        images.append(image)
        labels.append(-1)

    images = np.stack(images, axis=0)
    labels = np.array(labels)
    indices = np.random.permutation(images.shape[0])
    images = images[indices]
    labels = labels[indices]
    
    return dict({
        'images': images,
        'labels': labels
    })

def evaluate(y: np.ndarray, y_hat: np.ndarray) -> dict:
    P = precision_score(y, y_hat)
    R = recall_score(y, y_hat)
    f1 = f1_score(y, y_hat)

    return dict({
        'Precision': P,
        'Recall': R,
        'F1 Score': f1
    })