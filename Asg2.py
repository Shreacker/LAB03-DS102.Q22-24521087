import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


model = SVC(
    max_iter=100,
    C=2.0,
    random_state=21
)
# model = make_pipeline(StandardScaler(), SVC(max_iter=100, C=2.0, gamma='auto', random_state=21))

'''
TRAINING
'''
model.fit(train_data['images'], train_data['labels'])
y_hat = model.predict(test_data['images'])
y = test_data['labels']

eval = evaluate(y, y_hat)
for key, value in eval.items():
    print(f'{key}: {value:.2f}')