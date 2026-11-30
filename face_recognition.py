import os
import numpy
from PIL import Image
import identification

TRAINING_SUBJECTS = 35
TRAINING_IMAGES_PER_SUBJECT = 8
FACE = 1
NOT_FACE = 2


def split_train_test(X, labels):
    train_columns = []
    test_known_columns = []
    test_unknown_columns = []
    for column in range(X.shape[1]):
        image_number = column % 10 + 1
        if labels[column] <= TRAINING_SUBJECTS and image_number <= TRAINING_IMAGES_PER_SUBJECT:
            train_columns.append(column)
        elif labels[column] <= TRAINING_SUBJECTS:
            test_known_columns.append(column)
        else:
            test_unknown_columns.append(column)
    return train_columns, test_known_columns, test_unknown_columns


def load_non_face(path, height, width):
    image = Image.open(path).convert("L").resize((width, height))
    return numpy.array(image).astype(float).reshape(-1)


def load_non_face_folder(folder, height, width):
    names = sorted(os.listdir(folder))
    images = numpy.zeros((height * width, len(names)))
    for i in range(len(names)):
        images[:, i] = load_non_face(folder + "/" + names[i], height, width)
    return images, names


def train(X_faces, X_non_faces, mean_face, U, number_of_pcs):
    X_all = numpy.hstack((X_faces, X_non_faces))
    labels = []
    for i in range(X_faces.shape[1]):
        labels.append(FACE)
    for i in range(X_non_faces.shape[1]):
        labels.append(NOT_FACE)
    Z = identification.features(X_all, mean_face, U, number_of_pcs)
    Y = identification.indicator_matrix(labels, 2)
    return identification.train(Z, Y)


def classify(W, images, mean_face, U, number_of_pcs):
    Z = identification.features(images, mean_face, U, number_of_pcs)
    return identification.predict(W, Z)


def count_faces(predicted):
    count = 0
    for i in range(len(predicted)):
        if predicted[i] == FACE:
            count = count + 1
    return count
