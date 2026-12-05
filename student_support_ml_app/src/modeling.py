"""Model definitions and preprocessing pipeline."""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

def make_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])

def get_base_models(seed=42):
    return {
        "Logistic Regression": make_pipeline(LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=seed)),
        "K-Nearest Neighbours": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(
            max_depth=4, min_samples_split=4, min_samples_leaf=2,
            class_weight="balanced", random_state=seed)),
        "Gaussian Naive Bayes": make_pipeline(GaussianNB()),
    }
