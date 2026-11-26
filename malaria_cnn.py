
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay

IMG = 64
SEED = 42
SIMULATE_IMBALANCE = True
EPOCHS = 15
keras.utils.set_random_seed(SEED)

ds = tfds.load("malaria", split="train", as_supervised=True)
X, y = [], []
for img, label in tfds.as_numpy(ds):
    X.append(tf.image.resize(img, (IMG, IMG)).numpy().astype("uint8"))
    y.append(1 - int(label))
X, y = np.array(X), np.array(y)
print("Images:", X.shape, "| Healthy:", (y == 0).sum(), "| Infected:", (y == 1).sum())

if SIMULATE_IMBALANCE:
    rng = np.random.default_rng(SEED)
    healthy_idx = np.where(y == 0)[0]
    infected_idx = rng.choice(np.where(y == 1)[0], size=int(0.25 * (y == 1).sum()), replace=False)
    keep = np.concatenate([healthy_idx, infected_idx])
    X, y = X[keep], y[keep]
print("After imbalance -> Healthy:", (y == 0).sum(), "| Infected:", (y == 1).sum())

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print("Train / Val / Test:", len(X_tr), len(X_val), len(X_te))

w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
class_weight = {0: w[0], 1: w[1]}
print("Class weights:", class_weight)

augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
])

def make_ds(X, y, train):
    d = tf.data.Dataset.from_tensor_slices((X, y.astype("float32")))
    if train:
        d = d.shuffle(5000, seed=SEED)
    d = d.batch(64).map(lambda a, b: (tf.cast(a, tf.float32), b))
    if train:
        d = d.map(lambda a, b: (augment(a, training=True), b))
        d = d.map(lambda a, b: (a + tf.random.normal(tf.shape(a), stddev=10.0), b))
    return d.prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(X_tr, y_tr, True), make_ds(X_val, y_val, False), make_ds(X_te, y_te, False)

inputs = keras.Input((IMG, IMG, 3))
x = layers.Rescaling(1 / 255)(inputs)
for f in (32, 64):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
x = layers.Conv2D(128, 3, padding="same", activation="relu", name="last_conv")(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inputs, outputs)
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Recall(name="recall"),
        keras.metrics.Precision(name="precision")
    ]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=[
        keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    ]
)

plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="validation loss")
plt.xlabel("epoch")
plt.legend()
plt.title("Training curve")
plt.savefig("training_curve.png", dpi=120)
plt.show()

probs = model.predict(test_ds).ravel()
preds = (probs > 0.5).astype(int)

print(classification_report(y_te, preds, target_names=["Healthy", "Infected"]))
print("ROC-AUC:", round(roc_auc_score(y_te, probs), 4))

ConfusionMatrixDisplay.from_predictions(
    y_te,
    preds,
    display_labels=["Healthy", "Infected"],
    cmap="Blues"
)
plt.title("Confusion matrix (test set)")
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()

grad_model = keras.Model(
    model.inputs,
    [model.get_layer("last_conv").output, model.output]
)

def grad_cam(img):
    x = tf.cast(img[None], tf.float32)

    with tf.GradientTape() as tape:
        conv_maps, pred = grad_model(x)
        score = pred[:, 0]

    grads = tape.gradient(score, conv_maps)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv_maps, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG, IMG))[..., 0].numpy()

    return cam, float(pred[0, 0])

picks = list(np.where(y_te == 1)[0][:3]) + list(np.where(y_te == 0)[0][:3])

fig, axes = plt.subplots(2, 6, figsize=(16, 6))

for col, i in enumerate(picks):
    cam, p = grad_cam(X_te[i])

    axes[0, col].imshow(X_te[i])
    axes[0, col].set_title("True: " + ("Infected" if y_te[i] else "Healthy"))

    axes[1, col].imshow(X_te[i])
    axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
    axes[1, col].set_title(f"P(infected) = {p:.2f}")

    axes[0, col].axis("off")
    axes[1, col].axis("off")

plt.tight_layout()
plt.savefig("gradcam.png", dpi=120)
plt.show()

model.save("malaria_cnn.keras")
