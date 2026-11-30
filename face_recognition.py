import numpy
from PIL import Image
import pca
import reconstruction

TRAINING_SUBJECTS = 35
TRAINING_IMAGES_PER_SUBJECT = 8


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


def error_of(image, mean_face, U, number_of_pcs):
    reconstructed = reconstruction.reconstruct(image, mean_face, U, number_of_pcs)
    return reconstruction.relative_error(image, reconstructed)


def train(X_train):
    mean_face, U, variance_percent = pca.compute_pca(X_train)
    number_of_pcs = pca.number_of_pcs_for(variance_percent, 90)
    threshold = 0
    for column in range(X_train.shape[1]):
        error = error_of(X_train[:, column], mean_face, U, number_of_pcs)
        if error > threshold:
            threshold = error
    return mean_face, U, number_of_pcs, threshold


def count_faces(X_test, mean_face, U, number_of_pcs, threshold):
    count = 0
    for column in range(X_test.shape[1]):
        if error_of(X_test[:, column], mean_face, U, number_of_pcs) <= threshold:
            count = count + 1
    return count
