# src/evaluate.py

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_regression_model(y_true, y_pred, model_name="Modelo"):
    """
    Calcula e imprime métricas de evaluación para modelos de regresión.

    Parámetros
    ----------
    y_true : array-like
        Valores reales.
    y_pred : array-like
        Valores predichos.
    model_name : str, opcional
        Nombre del modelo evaluado.

    Retorna
    -------
    dict
        Diccionario con métricas: MSE, RMSE, MAE y R2.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"--- Resultados para {model_name} ---")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")
    print(f"R²:   {r2:.6f}\n")

    return {
        "Model": model_name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }