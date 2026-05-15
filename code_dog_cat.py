import cv2
import os
import numpy as np

from skimage.feature import hog
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

dog_path = "dataset/dogs"
cat_path = "dataset/cats"

X = []
y = []

def extract_hog(image):

    image = cv2.resize(image, (64, 64))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    return features

# lire images dogs
for file in os.listdir(dog_path):

    img_path = os.path.join(dog_path, file)

    image = cv2.imread(img_path)

    if image is not None:

        features = extract_hog(image)

        X.append(features)
        y.append(1)   # dog

# lire images cats
for file in os.listdir(cat_path):

    img_path = os.path.join(cat_path, file)

    image = cv2.imread(img_path)

    if image is not None:

        features = extract_hog(image)

        X.append(features)
        y.append(0)   # cat

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=500
)

# entraînement
model.fit(X_train, y_train)

# prédiction
y_pred = model.predict(X_test)

# accuracy
acc = accuracy_score(y_test, y_pred)

print("Accuracy :", acc)

# test image
test_image = cv2.imread("test.jpg")

features = extract_hog(test_image)

features = features.reshape(1, -1)

result = model.predict(features)

if result[0] == 1:
    print("Dog")
else:
    print("Cat")