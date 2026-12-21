"""Small CPU example with synthetic observations and no external services."""
import numpy as np
from CARESPM import CARESPM
from two_channel import attribute


def main():
    rng = np.random.default_rng(42)
    reference = rng.normal(size=(160, 4))
    monitoring = rng.normal(size=(80, 4))
    monitoring[40:50, 0] += 4
    model = CARESPM(past_len=12, horizon=2, n_features=4,
                    decision_rule="rank", random_state=42, llm_enabled=False)
    X_ref, Y_ref = model.make_windows(reference)
    X_test, Y_test = model.make_windows(monitoring)
    model.fit(X_ref, Y_ref, epochs=1, purify_epochs=1, batch_size=32)
    flags, scores, parts = model.predict(X_test, Y_test, return_scores=True,
                                         return_parts=True)
    assert len(scores) == len(X_test) == len(flags)
    assert np.isfinite(scores).all() and len(parts) == 6
    assert flags.sum() == int(np.ceil(0.052 * len(scores)))
    print(f"{len(scores)} windows, {int(flags.sum())} flagged for review")
    print("Zero-based window indices:", np.flatnonzero(flags))
    print("Largest score:", float(scores.max()))
    calibration = X_ref[int(0.8 * len(X_ref)):]
    weights = attribute(model, calibration, X_test[flags == 1])
    assert weights.shape == (int(flags.sum()), 4) and np.isfinite(weights).all()
    print("Variable weights for the first flagged window:", weights[0])


if __name__ == "__main__":
    main()
