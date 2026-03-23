import pandas as pd
import numpy as np
import os
import glob

def load_and_clean_well_data(raw_data_path):
    """
    Lee todos los archivos .txt de la carpeta raw, omite la fila de unidades,
    elimina columnas duplicadas (como 'Hole Depth') y elimina únicamente
    las filas donde 'ECD Dir' tenga el valor nulo -999.25 / -999.2500.
    """
    all_files = glob.glob(os.path.join(raw_data_path, "*.txt"))
    df_list = []
    
    for file in all_files:
        well_name = os.path.basename(file).split('.')[0]  # Extrae Well1, Well2, etc.
        
        # Leer el archivo. skiprows=[1] salta la fila de unidades (ft, ppg, etc.)
        df = pd.read_csv(file, sep=',', skiprows=[1])
        
        # Eliminar columna duplicada
        if 'Hole Depth.1' in df.columns:
            df = df.drop(columns=['Hole Depth.1'])
        
        # Eliminar solo las filas donde ECD Dir sea -999.25 o -999.2500
        if 'ECD Dir' in df.columns:
            df['ECD Dir'] = df['ECD Dir'].replace([-999.25, -999.2500], np.nan)
            df = df.dropna(subset=['ECD Dir'])
        
        # Añadir el nombre del pozo para trazabilidad
        df['Well_ID'] = well_name
        
        df_list.append(df)
        
    master_df = pd.concat(df_list, ignore_index=True)
    return master_df

def save_interim_data(df, output_path):
    """
    Guarda el DataFrame procesado en un archivo CSV.
    """
    df.to_csv(output_path, index=False)
    print(f"Datos guardados exitosamente en: {output_path}")