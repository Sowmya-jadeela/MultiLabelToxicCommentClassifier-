import shap
import numpy as np


class ShapExplainer:
    def __init__(self, model, vectorizer, labels):
        self.model = model
        self.vectorizer = vectorizer
        self.labels = labels
        self.explainer = None
        self.feature_names = vectorizer.get_feature_names_out()
        self._build_explainer()

    def _build_explainer(self):
        try:
            self.explainer = shap.LinearExplainer(
                self.model,
                self.vectorizer.transform(["sample text"]),
                feature_perturbation="interventional"
            )
        except Exception:
            self.explainer = None

    def explain(self, text, top_k=5):
        if self.explainer is None:
            return None

        X = self.vectorizer.transform([text])
        shap_values = self.explainer.shap_values(X)

        explanations = {}

        if isinstance(shap_values, list):
            for i, label in enumerate(self.labels):
                values = shap_values[i][0]
                explanations[label] = self._top_features(values, top_k)
        else:
            explanations[self.labels[0]] = self._top_features(shap_values[0], top_k)

        return explanations

    def _top_features(self, shap_vals, top_k):
        idx = np.argsort(np.abs(shap_vals))[-top_k:]

        features = []
        for i in idx[::-1]:
            features.append({
                "feature": self.feature_names[i],
                "impact": float(shap_vals[i])
            })

        return features