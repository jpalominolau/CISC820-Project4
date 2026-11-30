import load_faces
import pca
import reconstruction
import face_recognition
import identification
import matplotlib.pyplot


def main():
    X, labels = load_faces.load_all_faces("att_faces")
    print("X shape:", X.shape)

    mean_face, U, variance_percent = pca.compute_pca(X)
    for i in range(10):
        print("PC", i + 1, "explains", round(variance_percent[i], 1), "% of the variance")
    print("First 10 PCs explain", round(variance_percent[0:10].sum(), 1), "% of the variance")
    print("PCs needed for 90% of the variance:", pca.number_of_pcs_for(variance_percent, 90))
    pca.save_eigenfaces(mean_face, U, 11, load_faces.IMAGE_HEIGHT, load_faces.IMAGE_WIDTH, "eigenfaces.png")
    pca.save_variance_plot(variance_percent, "variance.png")

    columns = [0, 90, 190, 290, 390]
    pc_counts = [1, 5, 10, 25, 50, 111, 200, 399]
    reconstruction.save_reconstructions(X, columns, mean_face, U, pc_counts, load_faces.IMAGE_HEIGHT, load_faces.IMAGE_WIDTH, "reconstruction.png")
    reconstruction.save_error_plot(X, columns, mean_face, U, "reconstruction_error.png")
    reconstruction.print_errors(X, columns, mean_face, U, pc_counts)

    train_columns, test_known_columns, test_unknown_columns = face_recognition.split_train_test(X, labels)
    X_train = X[:, train_columns]
    mean_train, U_train, variance_train = pca.compute_pca(X_train)
    number_of_pcs = pca.number_of_pcs_for(variance_train, 90)
    print("Training images:", len(train_columns), "- PCs used:", number_of_pcs)

    X_non_faces_train, names_train = face_recognition.load_non_face_folder("non_faces_train", load_faces.IMAGE_HEIGHT, load_faces.IMAGE_WIDTH)
    W_face = face_recognition.train(X_train, X_non_faces_train, mean_train, U_train, number_of_pcs)
    predicted = face_recognition.classify(W_face, X[:, test_known_columns], mean_train, U_train, number_of_pcs)
    print("Left-out 2 x 35 images recognized as face:", face_recognition.count_faces(predicted), "of", len(test_known_columns))
    predicted = face_recognition.classify(W_face, X[:, test_unknown_columns], mean_train, U_train, number_of_pcs)
    print("Left-out 10 x 5 images recognized as face:", face_recognition.count_faces(predicted), "of", len(test_unknown_columns))
    X_non_faces_test, names_test = face_recognition.load_non_face_folder("non_faces", load_faces.IMAGE_HEIGHT, load_faces.IMAGE_WIDTH)
    predicted = face_recognition.classify(W_face, X_non_faces_test, mean_train, U_train, number_of_pcs)
    for i in range(len(names_test)):
        if predicted[i] == face_recognition.FACE:
            print(names_test[i], "- face")
        else:
            print(names_test[i], "- not a face")

    Z_train = identification.features(X_train, mean_train, U_train, number_of_pcs)
    Y_train = identification.indicator_matrix(labels[train_columns], face_recognition.TRAINING_SUBJECTS)
    W = identification.train(Z_train, Y_train)
    Z_test = identification.features(X[:, test_known_columns], mean_train, U_train, number_of_pcs)
    predicted = identification.predict(W, Z_test)
    correct, total = identification.accuracy(predicted, labels[test_known_columns])
    print("Identification of left-out 2 x 35 images:", correct, "of", total, "correct")

    matplotlib.pyplot.show()


main()
