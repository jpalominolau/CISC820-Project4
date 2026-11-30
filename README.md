# CISC820 Project 4: Eigenfaces

This project uses PCA on the AT&T face dataset (40 people, 10 photos each, 400 photos in total).
It has the 4 parts asked in the project description.

## What you need

* Python 3
* numpy, matplotlib and Pillow

Install them with:

```
pip install numpy matplotlib pillow
```

## How to run

Open a terminal in this folder and run:

```
python main.py
```

It prints the results in the terminal, saves the figures as PNG files in this folder, and opens them in windows.
The program ends when you close the windows.

## Files

* `att_faces/` the face dataset (folders s1 to s40, photos 1.pgm to 10.pgm)
* `non_faces/` two photos that are not faces, used in part 3
* `load_faces.py` loads the 400 photos into a matrix X (one photo per column)
* `pca.py` part 1
* `reconstruction.py` part 2
* `face_recognition.py` part 3
* `identification.py` part 4
* `main.py` runs all the parts in order

## Part 1: Eigenfaces (`pca.py`)

**Task:** use PCA on all 400 photos. Show how the leading eigenfaces look and how their importance goes down.

**How:** we follow the 3 steps of PCA from the class notes (C2, section 1.4.5). Put the photos in a matrix, subtract the mean face, and compute the SVD. The columns of U are the eigenfaces.

**Output:**
* `eigenfaces.png` shows the mean face and the first 11 eigenfaces
* `variance.png` shows the variance of each eigenface and the total variance
* The first 10 eigenfaces explain 60% of the variance. We need 111 eigenfaces for 90%.

## Part 2: Face reconstruction (`reconstruction.py`)

**Task:** rebuild some faces with a growing number of eigenfaces. See how the result changes and how many eigenfaces give a small error.

**How:** we take photo 1 of people s1, s10, s20, s30 and s40. Each face is the mean face plus the eigenfaces times their weights (change of basis, C2 section 1.4.2). The error is the distance between the original and the rebuilt face, as a percent of the original.

**Output:**
* `reconstruction.png` shows each face with 1, 5, 10, 25, 50, 111, 200 and 399 eigenfaces
* `reconstruction_error.png` shows the error for each number of eigenfaces
* With 50 eigenfaces the person can be recognized (error about 14%). With about 111 eigenfaces the face looks good (error about 10%).
* With 399 eigenfaces the error is 0% because these photos were part of the 400 photos used for PCA.

## Training and test sets (parts 3 and 4)

As the project description asks:
* Training set: people s1 to s35, photos 1 to 8 (280 photos)
* Test set: photos 9 and 10 of people s1 to s35 (70 photos), all photos of people s36 to s40 (50 photos), and the 2 photos in `non_faces/`

PCA is computed again using only the training set. We keep the eigenfaces that explain 90% of the variance (88 eigenfaces).

## Part 3: Face recognition (`face_recognition.py`)

**Task:** given a new image, say if it is a face or not.

**How:** we rebuild the image with the eigenfaces and measure the error. A face is rebuilt well, so its error is small. An image that is not a face is rebuilt badly. The limit is the largest error found in the training photos (16.8%). If the error is below the limit, the image is a face.

**Output:**
* 52 of 70 left out photos of s1 to s35 are found as faces
* 24 of 50 photos of s36 to s40 are found as faces
* Both non face photos are found as not faces (errors 35.5% and 24.9%)

Some test faces are missed because the training photos were used to compute PCA, so they are rebuilt better than new photos. This makes the limit low.

## Part 4: Face identification (`identification.py`)

**Task:** given a new face image, say which person in the training set it is.

**How:** we use linear regression of an indicator matrix (class notes C3, section 2.1.1). Each photo is described by its 88 eigenface weights plus a 1. Y has one column per training photo, with a 1 in the row of its person. We compute W = Y Z^T (Z Z^T)^-1. For a new photo, the person is the largest value of W times its features.

**Output:**
* 68 of 70 left out photos of s1 to s35 are identified correctly (97%)

We only test with the 70 photos of s1 to s35. People s36 to s40 are not in the training set, so there is no correct answer for them.
