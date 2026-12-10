import os
import json
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

CATEGORIES = [
    "1_persemaian",
    "2_vegetatif",
    "3_baby_pakcoy",
    "4_siap_panen",
    "5_bukan_pakcoy"
]

MODEL_H5_ROOT = os.path.join(BASE_DIR, "model_pakcoy_v2.h5")
MODEL_H5_MODELS = os.path.join(MODELS_DIR, "model_pakcoy_v2.h5")
MODEL_TFLITE = os.path.join(MODELS_DIR, "model_pakcoy_v2.tflite")
METRICS_JSON = os.path.join(MODELS_DIR, "model_pakcoy_v2_metrics.json")

def train_cnn():
    print("\n" + "="*70)
    print("TAHAP 3: RE-TRAINING CNN DENGAN TRANSFER LEARNING MOBILENETV2")
    print("="*70)
    
    img_size = (224, 224)
    batch_size = 32
    seed = 42
    
    print(f"\n[1/6] Memuat dataset dari '{DATASET_DIR}'...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels='inferred',
        label_mode='categorical',
        class_names=CATEGORIES,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels='inferred',
        label_mode='categorical',
        class_names=CATEGORIES,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size
    )
    
    train_file_paths = train_ds.file_paths
    train_classes_int = [CATEGORIES.index(os.path.basename(os.path.dirname(p))) for p in train_file_paths]
    
    classes_unique = np.arange(len(CATEGORIES))
    computed_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes_unique,
        y=train_classes_int
    )
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_unique, computed_weights)}
    
    print("\n[2/6] Penyeimbangan Kelas Otomatis (Class Weight):")
    for idx, cat in enumerate(CATEGORIES):
        count_in_train = train_classes_int.count(idx)
        print(f"  - {cat:<18}: {count_in_train:>3} train samples | Weight: {class_weight_dict[idx]:.4f}")
        
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    
    print("\n[3/6] Membangun Arsitektur Transfer Learning MobileNetV2...")
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomBrightness(0.15)
    ], name="data_augmentation")
    
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Tahap Awal: Freeze seluruh base model untuk adaptasi dense head
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CATEGORIES), activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_Pakcoy_v2")
    
    # 1. Warm-up Head
    print("\n--- Fase 1: Pemanasan Dense Head (4 Epochs) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=4,
        class_weight=class_weight_dict
    )
    
    # 2. Fine-Tuning 30 Layer Terakhir
    print("\n--- Fase 2: Fine-Tuning 30 Layer Terakhir MobileNetV2 (10 Epochs) ---")
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
        
    print(f"  - Total layers MobileNetV2   : {len(base_model.layers)}")
    print(f"  - Layer dibekukan (freeze)   : {fine_tune_at}")
    print(f"  - Layer dilatih (fine-tune)  : 30 layer terakhir")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_H5_ROOT,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weight_dict,
        callbacks=callbacks
    )
    
    model.save(MODEL_H5_ROOT)
    model.save(MODEL_H5_MODELS)
    print(f"\n[5/6] Model terbaik tersimpan di:")
    print(f"  - {MODEL_H5_ROOT}")
    print(f"  - {MODEL_H5_MODELS}")
    
    # Konversi ke TFLite
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_bytes = converter.convert()
        with open(MODEL_TFLITE, "wb") as f:
            f.write(tflite_bytes)
        print(f"  - {MODEL_TFLITE} (TFLite siap pakai)")
    except Exception as e:
        print(f"  [Info] Konversi TFLite: {e}")
        
    print("\n[6/6] Mengevaluasi Performa pada 20% Dataset Validasi...")
    y_true = []
    y_pred = []
    
    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    labels_idx = list(range(len(CATEGORIES)))
    
    report = classification_report(y_true, y_pred, labels=labels_idx, target_names=CATEGORIES, digits=4, output_dict=True)
    report_text = classification_report(y_true, y_pred, labels=labels_idx, target_names=CATEGORIES, digits=4)
    conf_mat = confusion_matrix(y_true, y_pred, labels=labels_idx)
    
    print("\n" + "="*70)
    print("LAPORAN AKURASI VALIDASI (CLASSIFICATION REPORT)")
    print("="*70)
    print(report_text)
    
    print("="*70)
    print("CONFUSION MATRIX (MATRIKS KEKELIRUAN)")
    print("="*70)
    print(conf_mat)
    print("="*70)
    
    metrics = {
        "accuracy": float(report.get("accuracy", 0.0)),
        "macro_avg": report.get("macro avg", {}),
        "weighted_avg": report.get("weighted avg", {}),
        "per_class": {cat: report.get(cat, {}) for cat in CATEGORIES},
        "confusion_matrix": conf_mat.tolist(),
        "categories": CATEGORIES,
        "input_shape": [224, 224, 3],
        "model_architecture": "MobileNetV2 (Fine-Tuned 30 Layers) + Class Balancing"
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrik evaluasi tersimpan di: {METRICS_JSON}\n")

if __name__ == "__main__":
    train_cnn()
