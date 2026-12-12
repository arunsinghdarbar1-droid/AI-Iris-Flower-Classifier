# AI Iris Flower Classifier

A small supervised machine learning demo using scikit-learn's built-in Iris dataset and a Random Forest classifier. The model trains on 80% of the dataset and reports accuracy on a stratified 20% holdout.

## Run
```bash
pip install -r requirements.txt
python app.py 5.1 3.5 1.4 0.2
```
Inputs are sepal length, sepal width, petal length and petal width in centimeters. This is an educational demo, not a production classifier.

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
Measurements must be above 0 and at most 30 cm. The 20% holdout is only 30 flowers, so the accuracy figure is a rough indication.
