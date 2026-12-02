"""Titanic 生存預測 Streamlit 範例（繁體中文介面與註解）。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).resolve().parent / "titanic_cleaned.csv"
FEATURES = ["pclass", "sex", "sibsp", "parch", "fare"]
NUMERIC_FEATURES = ["pclass", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex"]


@st.cache_data
def load_data() -> pd.DataFrame:
    """讀取第一階段產生的 UTF-8 CSV。"""
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(data: pd.DataFrame):
    """以隨機森林訓練模型，並回傳保留測試集的準確率。"""
    x = data[FEATURES]
    y = data["survived"].astype(int)

    # 類別欄位做獨熱編碼；數值欄位維持原值，不將票價或識別值任意轉型。
    transform = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("number", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = Pipeline(
        [
            ("transform", transform),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=300, random_state=42, class_weight="balanced"
                ),
            ),
        ]
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, accuracy


def main() -> None:
    st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
    st.title("🚢 Titanic 乘客生存預測")
    st.write("填入乘客基本資料，使用隨機森林模型預測生還機率。")

    if not DATA_PATH.exists():
        st.error("找不到 titanic_cleaned.csv，請先執行 `python prepare_data.py`。")
        st.stop()

    data = load_data()
    model, accuracy = train_model(data)
    st.caption(f"資料筆數：{len(data)}；測試集準確率：{accuracy:.1%}")

    with st.form("passenger_form"):
        st.subheader("乘客資料")
        left, right = st.columns(2)
        with left:
            pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda v: f"{v} 等艙")
            sex = st.selectbox("性別", ["male", "female"], format_func=lambda v: "男性" if v == "male" else "女性")
            sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0)
        with right:
            parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0)
            fare = st.number_input("船票票價", min_value=0.0, value=32.0, step=1.0)
        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        passenger = pd.DataFrame(
            [{"pclass": pclass, "sex": sex, "sibsp": sibsp, "parch": parch, "fare": fare}],
            columns=FEATURES,
        )
        survived_probability = model.predict_proba(passenger)[0][1]
        prediction = int(survived_probability >= 0.5)
        if prediction:
            st.success(f"模型預測：較可能生還（生存機率 {survived_probability:.1%}）")
        else:
            st.info(f"模型預測：較可能未生還（生存機率 {survived_probability:.1%}）")
        st.caption("此結果為教學示範，模型使用清理後的 Titanic 歷史資料。")


if __name__ == "__main__":
    main()
