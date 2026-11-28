from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import argparse


def main():
    parser = argparse.ArgumentParser(description='Predict an iris species from four measurements (cm).')
    parser.add_argument('measurements', type=float, nargs=4, help='Sepal length, sepal width, petal length, petal width')
    args = parser.parse_args()
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print(f'Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.1%}')
    print('Prediction:', data.target_names[model.predict([args.measurements])[0]])


if __name__ == '__main__':
    main()
