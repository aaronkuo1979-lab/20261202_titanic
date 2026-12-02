"""使用隨機森林預測鐵達尼號乘客生存機率的 Streamlit 網頁。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


DATA_FILE = Path(__file__).resolve().parent / "titanic_clean.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]


@st.cache_resource
def train_model(data_path: str) -> RandomForestClassifier:
    """讀取清理後的 CSV，訓練並快取隨機森林模型。"""
    data = pd.read_csv(data_path)
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(data[FEATURES], data["survived"])
    return model


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
st.title("🚢 鐵達尼號乘客生存預測")
st.write("輸入乘客資料後，按下按鈕查看隨機森林模型的預測結果。")

if not DATA_FILE.exists():
    st.error("找不到 titanic_clean.csv。請先在專案資料夾執行：python prepare_data.py")
    st.stop()

try:
    model = train_model(str(DATA_FILE))
except (OSError, ValueError, KeyError) as error:
    st.error(f"資料讀取或模型訓練失敗：{error}")
    st.stop()

with st.form("passenger_form"):
    st.subheader("乘客資料")
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
        sex_label = st.selectbox("性別", ["女性", "男性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("船票票價", min_value=0.0, max_value=600.0, value=32.2, step=1.0)

    with col2:
        sibsp = st.number_input("同行的兄弟姊妹／配偶數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行的父母／子女數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox("登船港口", ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"])

    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 將頁面選項轉回與訓練資料相同的數值編碼。
    embarked_code = {"瑟堡（C）": 0, "皇后鎮（Q）": 1, "南安普敦（S）": 2}[embarked_label]
    passenger = pd.DataFrame(
        [[pclass, 0 if sex_label == "女性" else 1, age, sibsp, parch, fare, embarked_code]],
        columns=FEATURES,
    )
    survival_probability = model.predict_proba(passenger)[0, 1]
    prediction = int(survival_probability >= 0.5)

    if prediction == 1:
        st.success(f"模型預測：可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：可能未生還（生還機率 {survival_probability:.1%}）")
    st.caption("此結果是以歷史資料訓練的模型估計，僅供示範。")
