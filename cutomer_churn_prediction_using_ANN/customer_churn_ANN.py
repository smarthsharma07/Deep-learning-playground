
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix



df = pd.read_csv('C:\\Users\\Smarth Sharma\\Desktop\\deep learning\\cutomer_churn_prediction_using_ANN\\Churn_Modelling.csv')
df.drop(columns=['RowNumber', 'CustomerId', 'Surname'], inplace=True)

print(df['Geography'].value_counts())
print(df['Gender'].value_counts())

df = pd.get_dummies(
    df,
    columns=['Geography', 'Gender'],
    drop_first=True,
    dtype=int
)

print("\nProcessed dataset:")
print(df.head())

X = df.drop(columns=['Exited'])
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=0,
    stratify=y
)

scaler = StandardScaler()

X_train_trf = scaler.fit_transform(X_train).astype(np.float32)
X_test_trf = scaler.transform(X_test).astype(np.float32)

y_train_nn = y_train.to_numpy(dtype=np.float32).reshape(-1, 1)
y_test_nn = y_test.to_numpy(dtype=np.float32).reshape(-1, 1)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_trf.shape[1],)),

    tf.keras.layers.Dense(11, activation='relu'),
    tf.keras.layers.Dense(11, activation='relu'),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train_trf,
    y_train_nn,
    batch_size=50,
    epochs=100,
    verbose=1,
    validation_split=0.2
)

y_pred_prob = model.predict(X_test_trf)
y_pred = (y_pred_prob >= 0.5).astype(int).ravel()

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()
