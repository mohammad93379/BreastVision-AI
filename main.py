import os
import numpy as np
from dataset import load_and_preprocess_data
from model import build_model
from sklearn.model_selection import train_test_split

# paths
CSV_PATH = 'mini_cbis_ddsm_300/csv/manifest_300.csv'
IMAGE_BASE_DIR = 'mini_cbis_ddsm_300'
OUTPUT_DIR = 'output'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# loading and pre-processing data
X, y = load_and_preprocess_data(CSV_PATH, IMAGE_BASE_DIR)

if len(X) == 0:
    print("error: no data so check the path.")
else:
    # train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # build model
    model = build_model()
    model.summary()

    # learn
    print("start lerning...")
    model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=8,
        validation_data=(X_test, y_test)
    )

    # save result
    model.save(os.path.join(OUTPUT_DIR, 'breast_cancer_model.h5'))
    print("model saved in output")