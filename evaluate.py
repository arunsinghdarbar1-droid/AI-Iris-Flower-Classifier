"""Reproducible cross-validation report for the Iris classifier."""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def evaluate():
    data = load_iris()
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(model, data.data, data.target, cv=cv, scoring="accuracy")


def main():
    scores = evaluate()
    print("Fold accuracies:", ", ".join(f"{score:.1%}" for score in scores))
    print(f"Mean accuracy: {scores.mean():.1%}")
    print(f"Standard deviation: {scores.std():.1%}")


if __name__ == "__main__":
    main()
