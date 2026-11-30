import numpy

IMAGE_HEIGHT = 112
IMAGE_WIDTH = 92
IMAGE_SIZE = IMAGE_HEIGHT * IMAGE_WIDTH
NUMBER_OF_SUBJECTS = 40
IMAGES_PER_SUBJECT = 10


def load_image(path):
    file = open(path, "rb")
    data = file.read()
    file.close()
    pixels = data[len(data) - IMAGE_SIZE:]
    return numpy.frombuffer(pixels, dtype=numpy.uint8).astype(float)


def load_all_faces(folder):
    number_of_images = NUMBER_OF_SUBJECTS * IMAGES_PER_SUBJECT
    X = numpy.zeros((IMAGE_SIZE, number_of_images))
    labels = numpy.zeros(number_of_images, dtype=int)
    column = 0
    for subject in range(1, NUMBER_OF_SUBJECTS + 1):
        for image in range(1, IMAGES_PER_SUBJECT + 1):
            path = folder + "/s" + str(subject) + "/" + str(image) + ".pgm"
            X[:, column] = load_image(path)
            labels[column] = subject
            column = column + 1
    return X, labels
