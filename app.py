import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pickle"
# __file__ – путь к этому файлу; parent – его папка; / – склеить с именем файла
DATA_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


@st.cache_resource  # прочитать модель один раз на весь сервер
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data  # скачать данные один раз, а не на каждом клике
def load_data():
    df = pd.read_csv(DATA_URL)
    df = df.drop_duplicates(subset=df.columns.drop("selling_price"))  # дубликаты
    # убираем единицы измерения
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(df[col].str.split().str[0], errors="coerce")
    return df


if not MODEL_PATH.exists():
    st.error("Нет файла model.pickle. Сначала выполните ноутбук train_model.ipynb.")
    st.stop()

model = load_model()
features = list(model.feature_names_in_)  # колонки, на которых модель училась
df = load_data()

st.title("Цена автомобиля")
st.caption("Ridge-регрессия (alpha=10) на числовых и категориальных признаках")


# EDA

st.header("Данные")
st.write(f"Обучающая выборка: {df.shape[0]} машин.")
st.dataframe(df.head(), hide_index=True)

st.subheader("Распределение цены")
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(df["selling_price"], bins=50)
ax.set_xlabel("selling_price")
ax.set_ylabel("Количество машин")
st.pyplot(fig)
st.caption("Цена скошена вправо: большинство машин недорогие, дорогие образуют длинный хвост.")

st.subheader("Мощность и цена")
st.scatter_chart(df, x="max_power", y="selling_price")
st.caption("Чем мощнее машина, тем она в среднем дороже")

st.subheader("Цена по году выпуска")
price_by_year = df.groupby("year")["selling_price"].median()  # медианная цена машин каждого года
price_by_year.index = price_by_year.index.astype(str)  # чтобы годы подписывались как 2015, а не 2,015
st.line_chart(price_by_year, x_label="Год выпуска", y_label="Медианная цена")
st.caption("Чем новее машина, тем она дороже")

st.subheader("Корреляции числовых признаков")
corr = df.corr(numeric_only=True)
st.dataframe(corr.style.background_gradient(cmap="coolwarm", vmin=-1, vmax=1).format("{:.2f}"))


# Прогноз для одной машины

st.header("Прогноз для одной машины")

with st.form("car"):
    left, right = st.columns(2)
    with left:
        year = st.number_input("Год выпуска", min_value=1900, max_value=2025, value=2015)
        km_driven = st.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=60_000, step=5_000)
        mileage = st.number_input("Расход, км на литр", min_value=0.0, max_value=111.0, value=20.0, step=1.0)
        engine = st.number_input("Объём двигателя, см³", min_value=200, max_value=7000, value=1500, step=50)
        max_power = st.number_input("Мощность, л.с.", min_value=10.0, max_value=2000.0, value=100.0, step=10.0)
    with right:
        fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
        owner = st.selectbox(
            "Владелец",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
        )
        seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
    submitted = st.form_submit_button("Предсказать")

if submitted:
    car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats,
    }])
    price = model.predict(car)[0]

    if price > 0:
        st.metric("Предсказанная цена", f"{price:,.2f}".replace(",", " "))
    else:
        st.warning("Модель предсказала отрицательную цену, линейная модель иногда ошибается")


# Прогноз по файлу

st.header("Прогноз по файлу")
uploaded = st.file_uploader("CSV с машинами", type="csv")  # пока файла нет – None
if uploaded is None:
    st.info(f"Загрузите CSV с колонками: {', '.join(features)}. Пример – cars_sample.csv.")
else:
    batch = pd.read_csv(uploaded)
    missing = [column for column in features if column not in batch.columns]
    if missing:
        st.error(f"В файле нет колонок: {', '.join(missing)}")
    else:
        batch = batch.copy()
        batch["predicted_price"] = model.predict(batch[features]).round()
        st.dataframe(batch, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            data=batch.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            on_click="ignore",  # скачивание не перезапускает файл
        )


# Веса модели

st.header("Веса модели")

names = model.named_steps["preprocessor"].get_feature_names_out()
weights = pd.DataFrame({
    "признак": [name.split("__")[1] for name in names],
    "вес": model.named_steps["ridge"].coef_,
})
st.bar_chart(weights, x="признак", y="вес", horizontal=True, sort="-вес", height=600)

st.markdown(
    """
- Числовые признаки стандартизованы: вес - показывает изменение цены, если признак вырос на одно стандартное отклонение
- Категориальные признаки - разница в цене с базовой категорией (например, transmission_Manual – по сравнению с автоматом)
"""
)
