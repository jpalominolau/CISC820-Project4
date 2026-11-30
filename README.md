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

On Mac or Linux you may need `python3 main.py`.

It prints the results in the terminal, saves the figures as PNG files in this folder, and opens them in windows.
The program ends when you close the windows.

## Files

* `att_faces/` the face dataset (folders s1 to s40, photos 1.pgm to 10.pgm)
* `non_faces_train/` 32 photos that are not faces, used to train part 3
* `non_faces/` 12 photos that are not faces, used to test part 3
* `load_faces.py` loads the 400 photos into a matrix (one photo per column)
* `main.py` runs all the parts in order

## Parts

* **Part 1: Eigenfaces** (`pca.py`). Uses PCA on all 400 photos to get the eigenfaces. Shows the leading eigenfaces and how their importance goes down. Saves `eigenfaces.png` and `variance.png`.
* **Part 2: Face reconstruction** (`reconstruction.py`). Rebuilds some faces with a growing number of eigenfaces and shows the error. Saves `reconstruction.png` and `reconstruction_error.png`.
* **Part 3: Face recognition** (`face_recognition.py`). Says if a new image is a face or not. Trains with 8 photos of people s1 to s35 and the photos in `non_faces_train/`. Tests with the other photos and the photos in `non_faces/`. Uses linear regression of an indicator matrix (class notes C3).
* **Part 4: Face identification** (`identification.py`). Says which person in the training set a new face belongs to. Uses linear regression of an indicator matrix (class notes C3).
