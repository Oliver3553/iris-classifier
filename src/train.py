import argparse
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Model itself
def train(test_size=0.2, random_state=42):

    # Values
    iris = load_iris()
    X = iris.data
    Y = iris.target

    # Model  
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
        )

    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, Y_train)

    # Save model to output
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/model.joblib")

    # Predict
    Y_pred = model.predict(X_test)

    # Confusion matrix
    cm = confusion_matrix(Y_test, Y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()

    # Import os and save it
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # Calculate accuracy
    accuracy = accuracy_score(Y_test, Y_pred)
    return accuracy

# Get the 
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()

    accuracy = train(args.test_size, args.random_state)
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion matrix saved to outputs/confusion_matrix.png")
    print("Model saved to outputs/model.joblib (as binary file)")


if __name__ == "__main__":
    main()