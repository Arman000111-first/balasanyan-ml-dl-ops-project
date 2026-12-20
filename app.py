import os

import pandas as pd
import streamlit as st

from mlops.core import load_model

st.set_page_config(page_title="Анализ прогнозов", layout="wide")
st.title("Анализ прогнозов")
st.write("Загрузите CSV с колонкой prediction и при необходимости базовую выборку.")
uploaded = st.file_uploader("Новая выборка", type=["csv"])
baseline = st.file_uploader("Базовая выборка", type=["csv"])
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        if "prediction" not in data:
            if not st.button("Рассчитать прогноз по признакам"):
                st.stop()
            model = load_model(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
            data = data.assign(prediction=model.predict(data))
        values = data["prediction"].dropna()
        if values.empty:
            raise ValueError("Колонка prediction не содержит значений")
        st.metric("Количество объектов", len(data))
        st.dataframe(data.head())
        st.write(values.describe())
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 10:
            st.subheader("Распределение прогнозов")
            st.bar_chart(pd.cut(values, bins=10).value_counts(sort=False).rename_axis("Интервал").astype(int).reset_index().assign(Интервал=lambda x: x["Интервал"].astype(str)).set_index("Интервал"))
            st.subheader("Квантили прогнозов")
            quantiles = values.quantile([i / 10 for i in range(11)]).rename("Прогноз")
            st.line_chart(quantiles)
        else:
            counts = values.value_counts().rename_axis("Прогноз")
            st.bar_chart(counts.rename("Количество"))
            st.line_chart((counts / counts.sum()).sort_index().rename("Доля"))
        if baseline is not None:
            base = pd.read_csv(baseline)
            if "prediction" not in base:
                raise ValueError("В базовой выборке нужна колонка prediction")
            st.subheader("Сравнение распределений")
            if pd.api.types.is_numeric_dtype(values) and values.nunique() > 10:
                combined = pd.concat([base["prediction"], values]).dropna()
                bins = pd.cut(combined, bins=10).cat.categories
                comparison = pd.concat([pd.cut(base["prediction"], bins=bins).value_counts(normalize=True, sort=False).rename("База"), pd.cut(values, bins=bins).value_counts(normalize=True, sort=False).rename("Новая")], axis=1)
                comparison.index = comparison.index.astype(str)
            else:
                comparison = pd.concat([base["prediction"].value_counts(normalize=True).rename("База"), values.value_counts(normalize=True).rename("Новая")], axis=1).fillna(0).sort_index()
            st.bar_chart(comparison)
        st.download_button("Скачать CSV", data.to_csv(index=False).encode("utf-8"),
                           "predictions.csv", "text/csv")
    except (ValueError, OSError, TypeError) as exc:
        st.error(str(exc))
