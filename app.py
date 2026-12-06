"""Streamlit interface for the saved car price Ridge pipeline."""

from __future__ import annotations

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_ridge.pickle"
REQUIRED_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
TEXT_COLUMNS = [
    "name", "fuel", "seller_type", "transmission", "owner",
    "mileage", "engine", "max_power", "torque",
]
NUMBER_COLUMNS = ["year", "km_driven", "seats"]
EXAMPLE = {
    "name": "Maruti Swift Dzire VDI",
    "year": 2014,
    "km_driven": 145500,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": "23.4 kmpl",
    "engine": "1248 CC",
    "max_power": "74 bhp",
    "torque": "190Nm@ 2000rpm",
    "seats": 5,
}


@st.cache_resource
def load_model():
    # This file is part of the repository, not a user upload.
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


def prepare_input(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))
    if data.empty:
        raise ValueError("В CSV нет строк с автомобилями.")

    clean = data[REQUIRED_COLUMNS].copy()
    for column in TEXT_COLUMNS:
        if clean[column].isna().any() or clean[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"В столбце {column} есть пустые значения.")
        clean[column] = clean[column].astype(str).str.strip()

    for column in NUMBER_COLUMNS:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
        if clean[column].isna().any():
            raise ValueError(f"В столбце {column} нужны числа без пропусков.")
        if (clean[column] != clean[column].round()).any():
            raise ValueError(f"В столбце {column} нужны целые числа.")
        clean[column] = clean[column].astype(int)

    if (clean["year"] < 1900).any() or (clean["year"] > 2026).any():
        raise ValueError("Год выпуска должен быть от 1900 до 2026.")
    if (clean["km_driven"] < 0).any() or (clean["seats"] < 1).any():
        raise ValueError("Пробег не может быть отрицательным, а число мест — меньше одного.")
    return clean


def predict(data: pd.DataFrame) -> pd.DataFrame:
    clean = prepare_input(data)
    predictions = load_model().predict(clean)
    if not np.isfinite(predictions).all():
        raise ValueError("Не удалось рассчитать цену для некоторых строк.")
    result = data.copy()
    result["predicted_price"] = np.round(predictions).astype(int)
    first = ["name", "predicted_price"]
    return result[first + [column for column in result if column not in first]]


def show_eda():
    st.subheader("Что видно в данных")
    st.write(
        "Обучающая выборка содержала 6 999 записей. После удаления повторов "
        "осталось 5 840 автомобилей. Графики взяты из ноутбука: сравнение "
        "по типу коробки построено на всей исходной выборке, остальные — "
        "по обучающей."
    )
    st.image(str(ROOT / "assets" / "price_by_brand.png"), width="stretch")
    st.caption(
        "Цена заметно отличается между марками. Шкала цены логарифмическая, "
        "поэтому расстояние между отметками отражает кратное изменение цены."
    )
    left, right = st.columns(2)
    with left:
        st.image(str(ROOT / "assets" / "transmission_by_year.png"), width="stretch")
        st.caption("Распределение годов выпуска по типу коробки передач.")
    with right:
        st.image(str(ROOT / "assets" / "correlations.png"), width="stretch")
        st.caption("Линейные связи между числовыми признаками и ценой.")
    with st.expander("Выбросы и редкие автомобили"):
        st.image(str(ROOT / "assets" / "numeric_outliers.png"), width="stretch")
        st.caption("Отдельные крайние значения проверяли вручную; не все они были ошибками.")


def show_prediction():
    st.subheader("Рассчитать цену")
    st.write(
        "Загрузите CSV с признаками автомобилей или заполните форму для одного автомобиля. "
        "Цена выводится в тех же единицах, что и цены в исходном датасете."
    )
    upload_tab, form_tab = st.tabs(["Загрузить CSV", "Один автомобиль"])

    with upload_tab:
        st.write("Обязательные столбцы: `" + "`, `".join(REQUIRED_COLUMNS) + "`.")
        st.download_button(
            "Скачать пример CSV",
            data=pd.DataFrame([EXAMPLE]).to_csv(index=False).encode("utf-8-sig"),
            file_name="cars_example.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("CSV-файл", type="csv")
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
                result = predict(data)
            except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
                st.error(str(error))
            else:
                st.success(f"Готово. Автомобилей: {len(result)}.")
                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "Скачать прогнозы CSV",
                    data=result.to_csv(index=False).encode("utf-8-sig"),
                    file_name="cars_predictions.csv",
                    mime="text/csv",
                )

    with form_tab:
        with st.form("car_form"):
            name = st.text_input("Марка и модель", value=EXAMPLE["name"])
            col1, col2 = st.columns(2)
            with col1:
                year = st.number_input("Год выпуска", min_value=1900, max_value=2026, value=2014, step=1)
                km_driven = st.number_input("Пробег, км", min_value=0, value=145500, step=1000)
                fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
                seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
                owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
            with col2:
                mileage = st.text_input("Расход / экономичность", value=EXAMPLE["mileage"], help="Например: 23.4 kmpl")
                engine = st.text_input("Объём двигателя", value=EXAMPLE["engine"], help="Например: 1248 CC")
                max_power = st.text_input("Мощность", value=EXAMPLE["max_power"], help="Например: 74 bhp")
                torque = st.text_input("Крутящий момент и обороты", value=EXAMPLE["torque"], help="Например: 190Nm@ 2000rpm")
                seats = st.number_input("Мест", min_value=1, max_value=20, value=5, step=1)
            submitted = st.form_submit_button("Рассчитать цену", type="primary")

        if submitted:
            row = pd.DataFrame([{
                "name": name, "year": year, "km_driven": km_driven,
                "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
                "owner": owner, "mileage": mileage, "engine": engine,
                "max_power": max_power, "torque": torque, "seats": seats,
            }])
            try:
                price = predict(row)["predicted_price"].iloc[0]
            except ValueError as error:
                st.error(str(error))
            else:
                st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))


def show_model():
    st.subheader("Что влияет на прогноз")
    model = load_model()
    names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.Series(model.named_steps["model"].coef_, index=names)
    largest = weights.loc[weights.abs().nlargest(15).index].sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#c65b5b" if value < 0 else "#3278a4" for value in largest]
    ax.barh(largest.index, largest.values, color=colors)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_xlabel("Коэффициент Ridge после стандартизации")
    ax.set_ylabel("")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Показаны 15 наибольших по модулю коэффициентов. Синий означает вклад "
        "в сторону большей цены, красный — меньшей. Признаки могут быть связаны "
        "между собой, поэтому коэффициенты не доказывают причинное влияние."
    )
    with st.expander("Посмотреть все коэффициенты"):
        st.dataframe(
            weights.rename("Коэффициент").sort_values(key=abs, ascending=False),
            use_container_width=True,
        )
    st.write(
        "На тестовой выборке Ridge получила R² = 0,7826. У 30,8% автомобилей "
        "ошибка прогноза не превысила 10% от реальной цены."
    )


st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")
st.title("🚗 Сколько стоит автомобиль?")
st.write("Исследование данных и прогноз цены на основе Ridge-регрессии.")

try:
    load_model()
except Exception as error:
    st.error(f"Не удалось загрузить сохранённую модель: {error}")
    st.stop()

eda_tab, prediction_tab, model_tab = st.tabs(["Данные", "Прогноз", "Модель"])
with eda_tab:
    show_eda()
with prediction_tab:
    show_prediction()
with model_tab:
    show_model()
