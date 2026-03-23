# src/feature_engineering.py

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler

def remove_high_vif_features(X, threshold=10.0, protected_cols=None):
    """
    Calcula el VIF iterativamente y elimina variables redundantes.
    Protege columnas clave (ej. Standpipe Pressure, Progress) para que 
    nunca sean eliminadas, independientemente de su correlación matemática.
    """
    if protected_cols is None:
        protected_cols = []
        
    variables = list(X.columns)
    dropped = True
    
    while dropped:
        dropped = False
        
        # Calcular VIF para las variables actuales
        vif_data = pd.DataFrame()
        vif_data["feature"] = variables
        
        # Asegurar que todo sea float para evitar errores internos de statsmodels
        X_numeric = X[variables].astype(float) 
        
        # statsmodels requiere que no haya nulos ni infinitos
        vif_data["VIF"] = [variance_inflation_factor(X_numeric.values, i) for i in range(len(variables))]
        
        # Filtrar solo las variables que SE PUEDEN eliminar (las que NO están protegidas)
        vif_droppable = vif_data[~vif_data['feature'].isin(protected_cols)]
        
        if not vif_droppable.empty:
            max_vif = vif_droppable['VIF'].max()
            if max_vif > threshold:
                # Obtener el nombre de la variable droppable con el VIF más alto
                feature_to_drop = vif_droppable.sort_values('VIF', ascending=False).iloc[0]['feature']
                print(f"Eliminando '{feature_to_drop}' por multicolinealidad (VIF={max_vif:.2f})")
                variables.remove(feature_to_drop)
                dropped = True
                
    print(f"\nVariables finales seleccionadas tras análisis VIF: {variables}")
    return X[variables]

def scale_features(df_train, df_test, target_col, id_cols=None):
    """
    Escala las características numéricas usando StandardScaler.
    Aplica el fit() solo al Train para evitar Data Leakage hacia el Test.
    """
    if id_cols is None:
        id_cols = ['Well_ID']
        
    scaler = StandardScaler()
    cols_to_exclude = [target_col] + id_cols
    
    # Separar X y Y asegurando que no entren variables no numéricas o el target al scaler
    X_train = df_train.drop(columns=cols_to_exclude, errors='ignore')
    y_train = df_train[target_col]
    
    X_test = df_test.drop(columns=cols_to_exclude, errors='ignore')
    y_test = df_test[target_col]
    
    # Escalar manteniendo el formato DataFrame
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    return X_train_scaled, y_train, X_test_scaled, y_test, scaler