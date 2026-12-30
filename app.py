import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import lime
import lime.lime_tabular

st.set_page_config(page_title="Dự đoán Nguy cơ Đột quỵ - AI", page_icon="🧠", layout="wide")

NUM_COLS = ['age', 'avg_glucose_level', 'bmi']

@st.cache_resource
def load_assets():
    preprocessor = joblib.load('stroke_preprocessor.joblib')
    models = joblib.load('calibrated_stroke_models.joblib')   # mô hình đã hiệu chuẩn xác suất
    with open('thresholds.json', encoding='utf-8') as f:
        meta = json.load(f)
    X_ref = pd.read_csv('X_train_raw_proc.csv')               # phân phối thật (chưa SMOTE) cho LIME
    cols = X_ref.columns.tolist()
    cat_idx = [i for i, c in enumerate(cols) if c not in NUM_COLS]
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_ref.values,
        feature_names=cols,
        class_names=['Bình thường (0)', 'Nguy cơ đột quỵ (1)'],
        categorical_features=cat_idx,
        categorical_names={i: ['Không', 'Có'] for i in cat_idx},
        mode='classification',
        random_state=42
    )
    return preprocessor, models, meta, lime_explainer, cols

preprocessor, models, meta, lime_explainer, cols = load_assets()
base_rate = meta['base_rate']

st.title("🧠 Hệ thống Hỗ trợ Sàng lọc & Dự đoán Nguy cơ Đột quỵ")
st.markdown("Ứng dụng Học máy kết hợp trí tuệ nhân tạo giải thích (**Explainable AI - LIME**) trong sàng lọc sớm.")
st.info("⚠️ Công cụ phục vụ **học tập và nghiên cứu**, huấn luyện trên bộ dữ liệu công khai nhỏ "
        "(chỉ ~5% là ca đột quỵ). Điểm nguy cơ được hiệu chuẩn theo tỷ lệ đó, nên ở quần thể có tỷ lệ đột quỵ thấp hơn "
        "(kiểm chứng ngoài: ~1,4%) điểm có thể **cao hơn thực tế**. Kết quả **không thay thế** chẩn đoán của bác sĩ.")
st.divider()

st.sidebar.header("⚙️ Cấu hình Mô hình")
model_names = list(models.keys())
selected_model_name = st.sidebar.selectbox(
    "Chọn thuật toán Học máy:",
    model_names,
    index=model_names.index(meta['best_model'])
)
model = models[selected_model_name]
thr = meta['thresholds'][selected_model_name]
st.sidebar.info(
    f"Đang dùng **{selected_model_name}**: đã tối ưu siêu tham số và **hiệu chuẩn xác suất**. "
    f"Cách xử lý mất cân bằng dữ liệu được chọn bằng cross-validation: **{meta['strategy'][selected_model_name]}**.\n\n"
    f"Mô hình tốt nhất theo CV: **{meta['best_model']}**."
)

st.subheader("📋 Nhập thông tin lâm sàng & lối sống")
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Độ tuổi (Age)", min_value=0, max_value=110, value=65)
    gender_vi = st.selectbox("Giới tính", ["Nam", "Nữ"])
    ever_married_vi = st.selectbox("Tình trạng hôn nhân", ["Đã kết hôn", "Chưa kết hôn"])
    residence_vi = st.selectbox("Khu vực sinh sống", ["Thành thị", "Nông thôn"])

with col2:
    hypertension_vi = st.selectbox("Tiền sử Tăng huyết áp", ["Không", "Có"])
    heart_disease_vi = st.selectbox("Tiền sử Bệnh tim", ["Không", "Có"])
    avg_glucose = st.number_input("Đường huyết trung bình (mg/dL)", min_value=40.0, max_value=350.0, value=185.0, step=0.5)
    bmi = st.number_input("Chỉ số khối cơ thể (BMI)", min_value=10.0, max_value=70.0, value=29.5, step=0.1)

with col3:
    work_vi = st.selectbox("Loại hình công việc", [
        "Tư nhân (Private)", "Tự kinh doanh (Self-employed)",
        "Công chức nhà nước (Govt_job)", "Trẻ em (Children)", "Chưa từng làm việc (Never_worked)"
    ])
    smoke_vi = st.selectbox("Tình trạng hút thuốc", [
        "Chưa bao giờ hút", "Đã từng hút thuốc", "Đang hút thuốc", "Không rõ"
    ])

work_map = {
    "Tư nhân (Private)": "Private",
    "Tự kinh doanh (Self-employed)": "Self-employed",
    "Công chức nhà nước (Govt_job)": "Govt_job",
    "Trẻ em (Children)": "children",
    "Chưa từng làm việc (Never_worked)": "Never_worked"
}
smoke_map = {
    "Chưa bao giờ hút": "never smoked",
    "Đã từng hút thuốc": "formerly smoked",
    "Đang hút thuốc": "smokes",
    "Không rõ": "Unknown"
}

# --- Kiểm tra tính hợp lý của đầu vào ---
if work_vi.startswith("Trẻ em") and age >= 18:
    st.warning("Loại hình công việc 'Trẻ em' không phù hợp với độ tuổi từ 18 trở lên, kết quả có thể sai lệch.")
if age < 18:
    st.warning("Dữ liệu huấn luyện chỉ có 2 ca đột quỵ dưới 18 tuổi, nên kết quả cho nhóm tuổi này kém tin cậy.")

input_df = pd.DataFrame([{
    'gender': 'Male' if gender_vi == "Nam" else 'Female',
    'age': age,
    'hypertension': 1 if hypertension_vi == "Có" else 0,
    'heart_disease': 1 if heart_disease_vi == "Có" else 0,
    'ever_married': 'Yes' if ever_married_vi == "Đã kết hôn" else 'No',
    'work_type': work_map[work_vi],
    'Residence_type': 'Urban' if residence_vi == "Thành thị" else 'Rural',
    'avg_glucose_level': avg_glucose,
    'bmi': bmi,
    'smoking_status': smoke_map[smoke_vi]
}])

st.divider()

if st.button("🔍 Phân tích & Dự đoán nguy cơ", type="primary", width="stretch"):
    input_processed = preprocessor.transform(input_df)
    prob_stroke = float(model.predict_proba(pd.DataFrame(input_processed, columns=cols))[0][1])
    prob_pct = prob_stroke * 100

    res_col1, res_col2 = st.columns([1, 1.4])

    with res_col1:
        st.subheader("📊 Kết quả Đánh giá")
        st.metric(label="Điểm nguy cơ đột quỵ (đã hiệu chuẩn)", value=f"{prob_pct:.1f}%")
        st.caption(f"Tỷ lệ đột quỵ trong dữ liệu huấn luyện: {base_rate*100:.1f}%. "
                   f"Điểm của bạn bằng khoảng {prob_stroke/base_rate:.1f} lần mức nền này.")

        if prob_stroke >= thr:
            st.error("🚨 **NGUY CƠ CAO HƠN MẶT BẰNG CHUNG:** Điểm vượt ngưỡng sàng lọc của mô hình. "
                     "Khuyến nghị thăm khám chuyên khoa tim mạch/thần kinh.")
        elif prob_stroke >= thr / 2:
            st.warning("⚠️ **NGUY CƠ TRUNG BÌNH:** Điểm gần ngưỡng sàng lọc. Nên theo dõi định kỳ huyết áp, "
                       "đường huyết và điều chỉnh lối sống.")
        else:
            st.success("✅ **NGUY CƠ THẤP:** Điểm thấp hơn ngưỡng sàng lọc của mô hình.")
        st.caption(f"Ngưỡng sàng lọc của {selected_model_name}: {thr*100:.1f}% "
                   "(chọn bằng cross-validation để ưu tiên không bỏ sót ca bệnh, không phải ngưỡng chẩn đoán).")

    with res_col2:
        st.subheader("🔎 Giải thích quyết định của AI (LIME)")
        exp = lime_explainer.explain_instance(
            data_row=input_processed[0],
            predict_fn=lambda x: model.predict_proba(pd.DataFrame(x, columns=cols)),
            num_features=8
        )
        fig = exp.as_pyplot_figure(label=1)
        fig.set_size_inches(8, 4.5)
        plt.title("Mức độ tác động của từng yếu tố (Xanh: Tăng nguy cơ | Đỏ: Giảm nguy cơ)", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
