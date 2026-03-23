# src/train_ann.py

import os
import itertools
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam, RMSprop, SGD
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------------------------------------------------
# 1. FUNCIÓN DE CONSTRUCCIÓN DE MODELO
# ------------------------------------------------------------------------------
def build_model(input_dim, optimizer='adam', lr=0.001, activation='relu', neurons=32):
    """Construye y compila un modelo con los hiperparámetros especificados."""
    if optimizer.lower() == 'adam':
        opt = Adam(learning_rate=lr)
    elif optimizer.lower() == 'rmsprop':
        opt = RMSprop(learning_rate=lr)
    elif optimizer.lower() == 'sgd':
        opt = SGD(learning_rate=lr)
    else:  
        opt = Adam(learning_rate=lr)

    model = Sequential()
    # Se añade input_dim dinámicamente según la base de datos
    model.add(Dense(neurons, activation=activation, input_dim=input_dim))
    model.add(Dense(neurons, activation=activation))
    model.add(Dense(neurons, activation=activation))
    model.add(Dense(1, activation='linear'))

    model.compile(loss='mean_squared_error', optimizer=opt)
    return model

# ------------------------------------------------------------------------------
# 2. MOTOR DE OPTIMIZACIÓN Y VALIDACIÓN CRUZADA
# ------------------------------------------------------------------------------
def tune_ann_cv(X_train_scaled, y_train, param_grid, cv_splits=3):
    """Ejecuta Grid Search con K-Fold CV para la red neuronal."""
    
    # KFold configurado
    kfold = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
    
    # Preparar combinaciones de hiperparámetros
    keys = param_grid.keys()
    values = param_grid.values()
    combinaciones = list(itertools.product(*values))
    
    print(f"Iniciando optimización con {len(combinaciones)} combinaciones de hiperparámetros...")
    
    results = []
    best_score = float('inf')
    best_params = None
    
    # Extraer valores como arrays de numpy para el indexado de KFold
    X_arr = X_train_scaled.values if isinstance(X_train_scaled, pd.DataFrame) else X_train_scaled
    y_arr = y_train.values if isinstance(y_train, pd.Series) else y_train

    for iteracion, valores in enumerate(combinaciones):
        # Mapear los valores actuales a sus nombres
        params = dict(zip(keys, valores))
        
        fold_train_mses, fold_val_mses = [], []
        fold_train_r2s, fold_val_r2s = [], []
        
        for train_idx, val_idx in kfold.split(X_arr):
            X_cv_train, X_cv_val = X_arr[train_idx], X_arr[val_idx]
            y_cv_train, y_cv_val = y_arr[train_idx], y_arr[val_idx]

            # Construir y entrenar
            model = build_model(
                input_dim=X_arr.shape[1],
                optimizer=params['optimizer'],
                lr=params['lr'],
                activation=params['activation'],
                neurons=params['neurons']
            )
            
            model.fit(
                X_cv_train, y_cv_train,
                epochs=params['epochs'],
                batch_size=params['batch_size'],
                verbose=0
            )

            # Predecir y calcular métricas
            pred_train = model.predict(X_cv_train, verbose=0)
            pred_val = model.predict(X_cv_val, verbose=0)
            
            fold_train_mses.append(mean_squared_error(y_cv_train, pred_train))
            fold_val_mses.append(mean_squared_error(y_cv_val, pred_val))
            fold_train_r2s.append(r2_score(y_cv_train, pred_train))
            fold_val_r2s.append(r2_score(y_cv_val, pred_val))

        # Promedios
        avg_val_mse = np.mean(fold_val_mses)
        
        # Registrar
        res_dict = params.copy()
        res_dict.update({
            'avg_train_mse': np.mean(fold_train_mses),
            'avg_train_r2': np.mean(fold_train_r2s),
            'avg_val_mse': avg_val_mse,
            'avg_val_r2': np.mean(fold_val_r2s)
        })
        results.append(res_dict)

        # Actualizar mejor modelo
        if avg_val_mse < best_score:
            best_score = avg_val_mse
            best_params = params.copy()
            print(f"[{iteracion+1}/{len(combinaciones)}] ¡Nuevo mejor modelo! Val_MSE: {best_score:.4f} -> {best_params}")

    results_df = pd.DataFrame(results)
    return best_params, results_df

# ------------------------------------------------------------------------------
# 3. ENTRENAMIENTO FINAL Y GUARDADO
# ------------------------------------------------------------------------------
def train_final_model(X_train, y_train, X_val, y_val, best_params):
    """Entrena el modelo final con los mejores parámetros encontrados."""
    print("\nEntrenando modelo final con la totalidad de los datos de Train...")
    
    # Extraer arrays si son dataframes
    X_tr = X_train.values if hasattr(X_train, 'values') else X_train
    y_tr = y_train.values if hasattr(y_train, 'values') else y_train
    X_v = X_val.values if hasattr(X_val, 'values') else X_val
    y_v = y_val.values if hasattr(y_val, 'values') else y_val

    final_model = build_model(
        input_dim=X_tr.shape[1],
        optimizer=best_params['optimizer'],
        lr=best_params['lr'],
        activation=best_params['activation'],
        neurons=best_params['neurons']
    )

    # Se incluye validation_data para que genere el history de ambas curvas
    history = final_model.fit(
        X_tr, y_tr,
        validation_data=(X_v, y_v),
        epochs=best_params['epochs'],
        batch_size=best_params['batch_size'],
        verbose=0
    )
    
    return final_model, history

def save_ann_model(model, filename, output_dir='../models/trained/'):
    os.makedirs(output_dir, exist_ok=True)
    if not filename.endswith('.keras'):
        filename = filename.replace('.h5', '.keras')
    filepath = os.path.join(output_dir, filename)
    model.save(filepath)
    print(f"\nModelo ANN guardado en: {filepath}")