from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

SEEDS = (0, 1, 2)


def _lda_knn(scale, shrinkage, weights):
    return make_pipeline(scale, LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage),
                         KNeighborsClassifier(n_neighbors=5, weights=weights))


def _mlps(hidden, alpha):
    return [make_pipeline(StandardScaler(),
                          MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=2000,
                                        random_state=seed))
            for seed in SEEDS]


def build_models():
    """every approach with the settings picked on validation in baseline.py and the notebooks"""
    def hand(*runs):
        return {"input": "handcrafted", "runs": list(runs)}

    def ast(*runs):
        return {"input": "ast", "runs": list(runs)}

    return {
        "Dummy (most frequent)": hand(DummyClassifier(strategy="most_frequent")),
        "SVM": hand(make_pipeline(StandardScaler(), SVC(C=10, gamma=0.001))),
        "Logistic regression": hand(make_pipeline(StandardScaler(),
                                                  LogisticRegression(max_iter=5000))),
        "kNN": hand(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        "LDA + kNN": hand(_lda_knn(StandardScaler(), 0.7, "distance")),
        "MLP": hand(*_mlps((128,), 1.0)),
        "AST + kNN": ast(make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=5))),
        "AST + LDA + kNN": ast(_lda_knn(Normalizer(), 0.3, "uniform")),
        "AST + MLP": ast(*_mlps((128, 64), 0.1)),
    }
