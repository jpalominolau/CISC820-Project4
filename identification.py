import numpy


def features(images, mean_face, U, number_of_pcs):
    U_k = U[:, 0:number_of_pcs]
    coefficients = U_k.T @ (images - mean_face.reshape(-1, 1))
    ones = numpy.ones((1, images.shape[1]))
    return numpy.vstack((ones, coefficients))


def indicator_matrix(labels, number_of_classes):
    Y = numpy.zeros((number_of_classes, len(labels)))
    for i in range(len(labels)):
        Y[labels[i] - 1, i] = 1
    return Y


def train(Z, Y):
    return Y @ Z.T @ numpy.linalg.inv(Z @ Z.T)


def predict(W, Z):
    outputs = W @ Z
    return numpy.argmax(outputs, axis=0) + 1


def accuracy(predicted, labels):
    correct = 0
    for i in range(len(labels)):
        if predicted[i] == labels[i]:
            correct = correct + 1
    return correct, len(labels)
