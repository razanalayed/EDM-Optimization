import json
import math
from pathlib import Path

folder = Path(__file__).resolve().parent

with open(folder / "final_model_params.json", "r") as f:
    params = json.load(f)


def predict_edm(current, ton, toff):

    current, ton, toff = map(float, (current, ton, toff))

    if not all(math.isfinite(v) for v in (current, ton, toff)):
        raise ValueError("Inputs must be finite numbers.")

    if not (
        3 <= current <= 14
        and 13 <= ton <= 400
        and 10 <= toff <= 150
    ):
        raise ValueError("Inputs outside experimental range.")

    I = (current - 8.5) / 5.5
    T = (ton - 206.5) / 193.5
    O = (toff - 80) / 70

    features = {
        "I": I,
        "T": T,
        "O": O,
        "I2": I**2,
        "T2": T**2,
        "O2": O**2,
        "IT": I*T,
        "IO": I*O,
        "TO": T*O
    }

    results = {}

    for response, model in params.items():

        log_prediction = model["intercept"]

        for term, coefficient in model["coefficients"].items():
            log_prediction += coefficient * features[term]

        results[response] = (
            math.exp(log_prediction) * model["smearing"]
        )

    return {
        "MRR": results["MRR_mm3_min"],
        "Sa": results["Sa_um"],
        "WL": results["WL_um"]
    }


if __name__ == "__main__":

    results = predict_edm(8.5, 206, 80)

    print("EDM Prediction Results")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")