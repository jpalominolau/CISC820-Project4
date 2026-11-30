import numpy
import matplotlib.pyplot


def compute_pca(X):
    mean_face = X.mean(axis=1)
    X_centered = X - mean_face.reshape(-1, 1)
    U, singular_values, Vt = numpy.linalg.svd(X_centered, full_matrices=False)
    variances = singular_values * singular_values
    variance_percent = 100 * variances / variances.sum()
    return mean_face, U, variance_percent


def number_of_pcs_for(variance_percent, target_percent):
    total = 0
    count = 0
    while total < target_percent:
        total = total + variance_percent[count]
        count = count + 1
    return count


def save_eigenfaces(mean_face, U, how_many, height, width, file_name):
    figure = matplotlib.pyplot.figure(figsize=(12, 5))
    plot = figure.add_subplot(2, 6, 1)
    plot.imshow(mean_face.reshape(height, width), cmap="gray")
    plot.set_title("Mean face")
    plot.axis("off")
    for i in range(how_many):
        plot = figure.add_subplot(2, 6, i + 2)
        plot.imshow(U[:, i].reshape(height, width), cmap="gray")
        plot.set_title("PC " + str(i + 1))
        plot.axis("off")
    figure.savefig(file_name)


def save_variance_plot(variance_percent, file_name):
    cumulative = numpy.cumsum(variance_percent)
    figure = matplotlib.pyplot.figure(figsize=(12, 4))
    plot = figure.add_subplot(1, 2, 1)
    plot.plot(range(1, len(variance_percent) + 1), variance_percent)
    plot.set_xlabel("Principal component")
    plot.set_ylabel("Variance explained (%)")
    plot = figure.add_subplot(1, 2, 2)
    plot.plot(range(1, len(cumulative) + 1), cumulative)
    plot.axhline(90, color="red")
    plot.set_xlabel("Number of principal components")
    plot.set_ylabel("Total variance explained (%)")
    figure.savefig(file_name)
