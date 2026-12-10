import os
import glob
import json
import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def train_and_save_stage_cnn():
    tf.keras.utils.set_random_seed(42)
    classes = ["Masa_Pertumbuhan", "Mendekati_Panen", "Siap_Panen"]
    imgs, labels = [], []
    for idx, c in enumerate(classes):
        for p in sorted(glob.glob(os.path.join(IMAGES_DIR, c, "*"))):
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                arr = np.array(Image.open(p).convert("RGB").resize((224, 224)), dtype=np.float32)
                imgs.append(arr)
                labels.append(idx)

    X = np.array(imgs, dtype=np.float32)
    y = np.array(labels, dtype=int)
    print(f"Loaded {len(X)} images across {len(classes)} stages for CNN training.")

    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    conv_maps = backbone(x, training=False)
    gap = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(conv_maps)
    drop1 = tf.keras.layers.Dropout(0.3, name="dropout_1")(gap)
    dense1 = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(drop1)
    drop2 = tf.keras.layers.Dropout(0.2, name="dropout_2")(dense1)
    outputs = tf.keras.layers.Dense(len(classes), activation="softmax", name="stage_softmax")(drop2)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Pakcoy_Stage_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X, y, epochs=40, batch_size=16, shuffle=True, verbose=0)
    loss, acc = model.evaluate(X, y, verbose=0)
    print(f"Full-Dataset Fit Accuracy: {acc*100:.2f}% (Loss: {loss:.4f})")

    out_path = os.path.join(MODELS_DIR, "cnn_pakcoy_stage.h5")
    model.save(out_path)
    print(f"Saved MobileNetV2 3-Stage CNN model to: {out_path}")


if __name__ == "__main__":
    train_and_save_stage_cnn()
