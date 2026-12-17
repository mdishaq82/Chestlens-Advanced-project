"""Grid-level brightness, contrast and gradients + one logistic regression per label."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def descriptors(images):
    features = []
    for batch in np.array_split(images, max(1, (len(images) + 63) // 64)):
        x = batch.astype("float32") / 255.0

        def grid(a):
            return a.reshape(len(x), 8, x.shape[1] // 8, 8, x.shape[2] // 8)

        gx = np.abs(np.diff(x, axis=2, prepend=x[:, :, :1]))
        gy = np.abs(np.diff(x, axis=1, prepend=x[:, :1, :]))
        stats = [
            grid(x).mean((2, 4)),
            grid(x).std((2, 4)),
            grid(gx).mean((2, 4)),
            grid(gy).mean((2, 4)),
        ]
        features.append(np.concatenate([s.reshape(len(x), -1) for s in stats], axis=1))
    return np.concatenate(features)


def fit_baseline(train, y, validation, test):
    scaler = StandardScaler().fit(train)
    models = [
        LogisticRegression(
            C=0.05, max_iter=600, solver="liblinear", random_state=42
        ).fit(scaler.transform(train), target)
        for target in y.T
    ]

    def score(x):
        scaled = scaler.transform(x)
        return np.column_stack([m.predict_proba(scaled)[:, 1] for m in models])

    params = dict(
        mean=scaler.mean_,
        scale=scaler.scale_,
        weights=np.vstack([m.coef_ for m in models]),
        bias=np.array([m.intercept_[0] for m in models]),
    )
    return params, score(validation), score(test)
