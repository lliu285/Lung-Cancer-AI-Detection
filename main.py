import os
import pickle
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import cv2
from keras.src.saving import load_model
from keras.src.callbacks import EarlyStopping
from keras.src.layers import Conv2D, Activation, MaxPooling2D, Dropout, Flatten, Dense
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import accuracy_score, confusion_matrix

class CNNClassifier:
    def __init__(self, num_epochs, dropout):
        self.num_epochs = num_epochs
        self.dropout = dropout
        self.model = self.build_model()

    def build_model(self):
        model = models.Sequential()

        model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2, 2)))

        model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2, 2)))

        model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
        model.add(MaxPooling2D((2, 2)))
        model.add(Dropout(self.dropout))

        # Convert to dense fully-connected layer
        model.add(Flatten())
        model.add(Dense(256))
        model.add(Activation('relu'))
        model.add(Dropout(self.dropout))

        # Output layer
        model.add(Dense(3)) # 3 possible outputs
        model.add(Activation('softmax'))

        #opt = keras.optimizers.RMSprop(learning_rate = 0.0001) # slow but stable learning rate
        model.compile(optimizer='adam',
                      loss='categorical_crossentropy', # uses one-hot encoding
                      metrics=['accuracy'])
        return model

    def save(self, path="cnn_model.keras"):
        self.model.save(path)
        print(f"Model saved to {path}")

    def load(self, path="cnn_model.keras"):
        if os.path.exists(path):
            self.model = load_model(path)
            print(f"Model loaded from {path}")
        else:
            raise FileNotFoundError(f"No model found at {path}")

    '''
    *args - gets positional arguments (matched by order) like X_train or y_train
    **kwargs - gets named inputs (matched by name) like validation_data=(X_test, y_test) or shuffle=true
    '''
    def fit(self, *args, **kwargs):
        early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
        # if val accuracy doesn't improve by 5 epochs, the model stops training
        return self.model.fit(*args, epochs = self.num_epochs, verbose=2, callbacks=[early_stop], **kwargs)
        # verbose=2 --> prints output per epoch

    def predict(self, *args, **kwargs):
        return self.model.predict(*args, **kwargs)

    def evaluate(self, X_test, y_test):
        return self.model.evaluate(X_test, y_test, verbose=2)

def get_metadata():
    folders = {
        "benign": '/Users/lucialiu/PycharmProjects/LungCancerAIDetection/lung_cancer_images/benign',
        "adenocarcinoma": '/Users/lucialiu/PycharmProjects/LungCancerAIDetection/lung_cancer_images/adenocarcinoma',
        "squamous": '/Users/lucialiu/PycharmProjects/LungCancerAIDetection/lung_cancer_images/squamous_cell_carcinoma'
    }
    data = []
    for label, folder in folders.items():
        if label == 'benign':
            num_label = 0
        elif label == 'adenocarcinoma':
            num_label = 1
        elif label == 'squamous':
            num_label = 2
        valid_extensions = ('.jpg', '.jpeg', '.png')
        for image in os.listdir(folder):
            if image.endswith(valid_extensions):
                path_name = os.path.join(folder, image)
                data.append({'path_name': path_name, 'label': num_label})
    metadata = pd.DataFrame(data)
    metadata.to_csv("lungcancer.csv")
    return metadata

def split_data(metadata):
    X = metadata['path_name']
    y = metadata['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    '''
    resize image to 224x224
    normalization - scale pixel values to [0, 1] or [-1, 1]
    eg. [128, 64, 32] --> [0.501, 0.251, 0.125]
    '''
    X_train_resized = []
    X_test_resized = []

    valid_extensions = ('.jpg', '.jpeg', '.png')
    for image_path in X_train:
        if image_path.endswith(valid_extensions):
            img = cv2.resize(cv2.imread(image_path), (224, 224))
            X_train_resized.append(img)
    for image_path in X_test:
        if image_path.endswith(valid_extensions):
            img = cv2.resize(cv2.imread(image_path), (224, 224))
            X_test_resized.append(img)

    X_train_resized = np.array(X_train_resized) / 255.0
    X_test_resized = np.array(X_test_resized) / 255.0
    y_train_categorical = to_categorical(y_train, num_classes=3)
    y_test_categorical = to_categorical(y_test, num_classes=3)
    return X_train_resized, X_test_resized, y_train_categorical, y_test_categorical

def plot_history(hist):
  history = hist.history if hasattr(hist, 'history') else hist
  plt.plot(history['accuracy'], label='Training Accuracy')
  plt.plot(history['val_accuracy'], label='Validation Accuracy')
  plt.xlabel('Epoch')
  plt.ylabel('Accuracy')
  plt.title('Training vs Validation Accuracy')
  plt.legend()
  plt.show()

def main():
    metadata = get_metadata()
    #print(metadata)
    X_train, X_test, y_train, y_test = split_data(metadata)
    cnn = CNNClassifier(num_epochs=30, dropout=0.5)

    if os.path.exists("cnn_model.keras"):
        cnn.load("cnn_model.keras")
        with open("history.pkl", "rb") as f:
            history = pickle.load(f)
    else:
        history = cnn.fit(X_train, y_train, validation_data=(X_test, y_test), batch_size=10)
        cnn.save("cnn_model.keras")
        with open("history.pkl", "wb") as f:
            pickle.dump(history.history, f)

    plot_history(history)
    # best epoch: 1200/1200 - 321s - 267ms/step - accuracy: 0.9715 - loss: 0.0789 - val_accuracy: 0.9660 - val_loss: 0.1269
    # 1200 = 120000 training images / 10 batch size

    y_pred_prob = cnn.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    accuracy = accuracy_score(y_true, y_pred)
    print(f'Validation Accuracy: {accuracy}')

    confusion = confusion_matrix(y_true, y_pred)
    sns.heatmap(confusion, annot=True, cbar_kws={'label': 'count'})
    # annot = add numbers in boxes, not just color
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

main()
