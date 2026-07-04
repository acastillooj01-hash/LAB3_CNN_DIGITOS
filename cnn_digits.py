import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.utils import to_categorical

tf.random.set_seed(42)
np.random.seed(42)

print("TensorFlow:", tf.__version__)

# ==================================
# Cargar Dataset
# ==================================

digits = fetch_ucirepo(id=80)

X = digits.data.features
y = digits.data.targets.squeeze()

print(X.shape)
print(y.shape)

# ==================================
# Convertir imágenes
# ==================================

X_images = X.to_numpy().reshape(-1,8,8,1)
y_values = y.to_numpy().astype(int)

# Mostrar ejemplos

plt.figure(figsize=(10,4))

for i in range(10):

    plt.subplot(2,5,i+1)
    plt.imshow(X_images[i].reshape(8,8), cmap="gray")
    plt.title(str(y_values[i]))
    plt.axis("off")

plt.show()

# ==================================
# Normalización
# ==================================

X_images = X_images / 16.0

# ==================================
# One Hot
# ==================================

y_categorical = to_categorical(y_values)

# ==================================
# División
# ==================================

X_train,X_test,y_train,y_test,y_train_labels,y_test_labels=train_test_split(

    X_images,
    y_categorical,
    y_values,

    test_size=0.30,
    random_state=42,
    stratify=y_values

)

# ==================================
# CNN
# ==================================

model = Sequential([

    Conv2D(16,(3,3),activation="relu",input_shape=(8,8,1)),
    MaxPooling2D((2,2)),

    Conv2D(32,(2,2),activation="relu"),

    Flatten(),

    Dense(64,activation="relu"),

    Dropout(0.2),

    Dense(10,activation="softmax")

])

model.compile(

    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]

)

model.summary()

# ==================================
# Entrenamiento
# ==================================

history = model.fit(

    X_train,
    y_train,

    epochs=30,

    batch_size=32,

    validation_split=0.2

)

# ==================================
# Curvas
# ==================================

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"],label="Train")
plt.plot(history.history["val_loss"],label="Validation")
plt.legend()
plt.title("Loss")
plt.show()

plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"],label="Train")
plt.plot(history.history["val_accuracy"],label="Validation")
plt.legend()
plt.title("Accuracy")
plt.show()

# ==================================
# Evaluación
# ==================================

loss,acc=model.evaluate(X_test,y_test)

print("Accuracy:",acc)

# ==================================
# Predicciones
# ==================================

pred=model.predict(X_test)

pred_labels=np.argmax(pred,axis=1)

print(classification_report(y_test_labels,pred_labels))

plt.figure(figsize=(12,6))

for i in range(15):

    plt.subplot(3,5,i+1)
    plt.imshow(X_test[i].reshape(8,8), cmap="gray")
    plt.title(f"Real:{y_test_labels[i]}\nPred:{pred_labels[i]}")
    plt.axis("off")

plt.suptitle("Predicciones Correctas")
plt.show()

wrong = np.where(y_test_labels != pred_labels)[0]

plt.figure(figsize=(12,6))

for i,index in enumerate(wrong[:15]):

    plt.subplot(3,5,i+1)
    plt.imshow(X_test[index].reshape(8,8), cmap="gray")
    plt.title(f"R:{y_test_labels[index]} P:{pred_labels[index]}")
    plt.axis("off")

plt.suptitle("Predicciones Incorrectas")
plt.show()

print("Errores:", len(wrong))

# ==================================
# Matriz Confusión
# ==================================

ConfusionMatrixDisplay.from_predictions(

    y_test_labels,
    pred_labels

)

plt.show()

# ==================================
# Guardar modelo
# ==================================

model.save("cnn_digits_uci.keras")

print("Modelo guardado")

dense_model = Sequential([

    Flatten(input_shape=(8,8,1)),
    Dense(64,activation="relu"),
    Dense(10,activation="softmax")

])

dense_model.compile(

    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]

)

dense_model.fit(

    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=0

)

dense_loss,dense_acc = dense_model.evaluate(X_test,y_test,verbose=0)

print("\n========== COMPARACIÓN ==========")
print(f"Accuracy CNN        : {acc:.4f}")
print(f"Accuracy Red Densa  : {dense_acc:.4f}")