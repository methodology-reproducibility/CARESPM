"""Variable attribution after fitting CARESPM (manuscript Section 2.5)."""
import numpy as np


def _channels(x, reconstruction, mu, std):
    scale = np.maximum(std, 1e-8)
    departure = np.abs(x.mean(axis=1) - mu) / scale
    discrepancy = np.mean(((x - reconstruction) / scale) ** 2, axis=1)
    return np.log1p(np.stack([departure, discrepancy], axis=1))


def attribute(model, calibration, selected):
    """Return normalized weights, one row per selected window, without refitting.

    Pass the held-out reference windows from model.fit as calibration.
    Both arrays have shape (windows, past_len, n_features).
    """
    if getattr(model, "_baseline_mu", None) is None:
        raise ValueError("Fit CARESPM before computing attributions.")

    def transform(windows):
        x = np.asarray(windows, dtype=np.float32)
        if x.ndim != 3 or not len(x) or x.shape[1:] != (model.past_len, model.n_features):
            raise ValueError("Expected nonempty (windows, past_len, n_features) input.")
        if not np.isfinite(x).all():
            raise ValueError("Inputs must be finite.")
        _, reconstructed, _ = model.network(x, training=False)
        return _channels(x, np.asarray(reconstructed), model._baseline_mu, model._baseline_std)

    q25, median, q75 = np.quantile(transform(calibration), [.25, .5, .75], axis=0)
    excess = np.maximum((transform(selected) - median) / np.maximum(q75 - q25, 1e-6), 0)
    combined = excess.mean(axis=1)
    return combined / (combined.sum(axis=1, keepdims=True) + 1e-8)
