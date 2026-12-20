"""Lectura de gráficas y resultados existentes. No entrena modelos ni inventa métricas."""
from pathlib import Path
import streamlit as st
import pandas as pd

def render_training_panel(art:Path):
    st.header('Evaluación del entrenamiento')
    st.caption('Solo muestra archivos realmente generados por train.py o entrenar_mejorado.py.')
    for filename in ('12_accuracy.png','12_loss.png','confusion_matrix.png','matriz_confusion.png'):
        hits=list(art.rglob(filename)) if art.exists() else []
        for path in hits[:2]:
            st.subheader(path.name.replace('_',' ').replace('.png',''))
            st.image(str(path),use_container_width=True)
    for filename in ('resultados.csv','resultados_12.csv','comparacion_modelos.csv','metrics.csv'):
        for path in list(art.rglob(filename))[:2] if art.exists() else []:
            try:
                data=pd.read_csv(path)
                st.subheader(path.name)
                st.dataframe(data,use_container_width=True,hide_index=True)
                acc=next((c for c in data if c.lower() in ('val_accuracy','accuracy','test_accuracy')),None)
                name=next((c for c in data if c.lower() in ('modelo','model')),None)
                if acc and name:st.bar_chart(data.set_index(name)[acc])
            except Exception as exc:st.warning(f'No se pudo abrir {path.name}: {exc}')
    st.caption('Si no hay gráficos, ejecuta los experimentos primero y conserva las salidas en artifacts/. Una brecha alta entre accuracy de entrenamiento y validación puede indicar sobreajuste.')
