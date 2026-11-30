import numpy
import matplotlib.pyplot


def reconstruct(face, mean_face, U, number_of_pcs):
    U_k = U[:, 0:number_of_pcs]
    coefficients = U_k.T @ (face - mean_face)
    return mean_face + U_k @ coefficients


def relative_error(face, reconstructed):
    return 100 * numpy.linalg.norm(face - reconstructed) / numpy.linalg.norm(face)


def save_reconstructions(X, columns, mean_face, U, pc_counts, height, width, file_name):
    rows = len(columns)
    figure = matplotlib.pyplot.figure(figsize=(14, 2.2 * rows))
    for row in range(rows):
        face = X[:, columns[row]]
        plot = figure.add_subplot(rows, len(pc_counts) + 1, row * (len(pc_counts) + 1) + 1)
        plot.imshow(face.reshape(height, width), cmap="gray")
        plot.set_title("Original")
        plot.axis("off")
        for i in range(len(pc_counts)):
            reconstructed = reconstruct(face, mean_face, U, pc_counts[i])
            plot = figure.add_subplot(rows, len(pc_counts) + 1, row * (len(pc_counts) + 1) + i + 2)
            plot.imshow(reconstructed.reshape(height, width), cmap="gray")
            plot.set_title(str(pc_counts[i]) + " PCs")
            plot.axis("off")
    figure.savefig(file_name)


def save_error_plot(X, columns, mean_face, U, file_name):
    figure = matplotlib.pyplot.figure(figsize=(7, 4))
    plot = figure.add_subplot(1, 1, 1)
    pc_counts = range(1, U.shape[1] + 1)
    for column in columns:
        face = X[:, column]
        errors = []
        for number_of_pcs in pc_counts:
            errors.append(relative_error(face, reconstruct(face, mean_face, U, number_of_pcs)))
        plot.plot(pc_counts, errors, label="subject " + str(column // 10 + 1))
    plot.set_xlabel("Number of eigenfaces used")
    plot.set_ylabel("Reconstruction error (%)")
    plot.legend()
    figure.savefig(file_name)


def print_errors(X, columns, mean_face, U, pc_counts):
    for number_of_pcs in pc_counts:
        total = 0
        for column in columns:
            face = X[:, column]
            total = total + relative_error(face, reconstruct(face, mean_face, U, number_of_pcs))
        print(number_of_pcs, "PCs: average error", round(total / len(columns), 1), "%")
