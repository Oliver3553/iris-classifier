# Iris Classifier (Decision Tree)

## Overview

This project is an end-to-end machine learning example that builds a Decision Tree classifier using the Iris dataset from scikit-learn.

The model is trained to classify iris flowers into three species based on four features:

* Sepal length
* Sepal width
* Petal length
* Petal width

The script trains the model, evaluates its accuracy, and saves a confusion matrix image.

---

## Quick Start

Clone the repository:

```bash
git clone https://github.com/your-username/iris-classifier.git
cd iris-classifier
```

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python src/train.py
```

Or with custom parameters:

```bash
python src/train.py --test-size 0.2 --random-state 42
```

---

## Output

* Model accuracy is printed in the terminal
* Confusion matrix is saved to:

```bash
outputs/confusion_matrix.png
```

---

## Project Structure

```
iris-classifier/
│
├── src/
│   └── train.py
│
├── outputs/
│   └── confusion_matrix.png
│
├── notebooks/
│   └── iris_model.ipynb
│
├── requirements.txt
└── README.md
```
