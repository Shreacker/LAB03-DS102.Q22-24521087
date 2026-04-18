import numpy as np

from model.svm import SVM
from utils.utilities import *

train_data = load_data(split='train')
test_data = load_data(split='test')

'''
NORMALIZATION
'''
train_mean = train_data['images'].reshape(-1).mean()
train_std = train_data['images'].reshape(-1).std()
train_data['images'] = (train_data['images'] - train_mean) / train_std
test_data['images'] = (test_data['images'] - train_mean) / train_std
# breakpoint()

model = SVM(
    epochs=1000,
    lr=0.001,
    C=2.0
)

'''
TRAINING
'''
model.fit(train_data['images'], train_data['labels'])
y_hat = model.decision_fn(test_data['images'])
y_hat = np.where(y_hat < 0, -1, 1)
y = test_data['labels']

eval = evaluate(y, y_hat)
for key, value in eval.items():
    print(f'{key}: {value:.2f}')