from pathlib import Path
from typing import Any

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib
import numpy as np

from config import IRIS_MODEL_PATH


async def get_iris_dataset() -> tuple:
    iris = load_iris()
    X = iris.data # type: ignore
    y = iris.target # type: ignore
    target = iris.target_names # type: ignore
    return X, y, target


async def load_and_train_iris_model() -> tuple[LogisticRegression, list[str]]:
    X, y, names = await get_iris_dataset()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    await save_iris_model(model, names)

    return model, names


async def save_iris_model(model: LogisticRegression, names: list[str]) -> None:
    joblib.dump(
        {
            "model": model,
            "names": names
        },
        IRIS_MODEL_PATH
    )


async def load_iris_model() -> tuple[LogisticRegression, list[str]]:
    if not Path(IRIS_MODEL_PATH).exists():
        return await load_and_train_iris_model()
    data = joblib.load(IRIS_MODEL_PATH)
    return data["model"], data["names"]


async def predict_iris(feature: list[float]) -> dict[str, Any]:
    model, names = await load_iris_model()
    X = np.array([feature])
    prediction = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = float(np.max(proba))
    predicted_name = names [prediction] # type: ignore
    return {
        "prediction": predicted_name,
        "confidence": round(confidence, 2)
    }