# src/train_ml_models.py

import os
import joblib
from sklearn.model_selection import GridSearchCV

def tune_and_train(model, param_grid, X_train, y_train, cv=3, n_jobs=-1, scoring='neg_mean_squared_error'):
    """
    Realiza la búsqueda exhaustiva de hiperparámetros usando GridSearchCV.
    Devuelve el estimador ajustado con los mejores parámetros encontrados.
    """
    print(f"Iniciando GridSearch para {model.__class__.__name__}...")
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,           # Número de pliegues (Folds) de validación cruzada
        n_jobs=n_jobs,   # Usa todos los núcleos disponibles del procesador (-1)
        scoring=scoring,
        verbose=1        # Muestra el progreso en la consola
    )
    
    # Entrenar iterando sobre todas las combinaciones
    grid_search.fit(X_train, y_train)
    
    print(f"Mejores parámetros encontrados: {grid_search.best_params_}")
    
    # Retornar el mejor modelo ya entrenado con toda la data de X_train
    return grid_search.best_estimator_

def save_model(model, filename, output_dir='../models/trained/'):
    """
    Guarda el modelo entrenado en disco.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    joblib.dump(model, filepath)
    print(f"Modelo guardado exitosamente en: {filepath}")