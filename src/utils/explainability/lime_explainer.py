import numpy as np
from lime.lime_text import LimeTextExplainer


class LimeExplainerWrapper:
    def __init__(self, model, vectorizer, labels):
        self.model = model
        self.vectorizer = vectorizer
        self.labels = labels
        self.explainer = LimeTextExplainer(class_names=["not toxic", "toxic"])

    def _predict_proba_single(self, texts, label_index):
        X = self.vectorizer.transform(texts)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)

            if isinstance(probs, list):
                probs = [p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in probs]
                probs = np.array(probs).T

            label_probs = probs[:, label_index]

        else:
            preds = self.model.predict(X)
            label_probs = preds[:, label_index]

        return np.column_stack([1 - label_probs, label_probs])

    def explain(self, text, label_index=0, num_features=5):
        explanation = self.explainer.explain_instance(
            text_instance=text,
            classifier_fn=lambda x: self._predict_proba_single(x, label_index),
            num_features=num_features
        )

        features = explanation.as_list(label=1)

        results = []
        for word, weight in features:
            results.append({
                "feature": word,
                "impact": float(weight)
            })

        return {
            "label": self.labels[label_index],
            "explanation": results
        }