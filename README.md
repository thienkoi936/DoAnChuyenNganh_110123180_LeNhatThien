# MÔ HÌNH HỌC MÁY CHO PHÂN LOẠI VÀ DỰ ĐOÁN NGUY CƠ ĐỘT QUỴ

## 1. Thông tin đồ án

* **Đơn vị:** Trường Đại học Trà Vinh
* **Trường:** Trường Kỹ thuật và Công nghệ
* **Khoa:** Công nghệ thông tin
* **Loại đồ án:** Đồ án chuyên ngành
* **Sinh viên thực hiện:** Lê Nhất Thiện
* **MSSV:** 110123180
* **Lớp:** DA23TTD
* **Giảng viên hướng dẫn:** ThS. Ngô Thanh Huy

## 2. Giới thiệu đề tài

Đề tài tập trung nghiên cứu và ứng dụng các thuật toán học máy vào bài toán phân loại và dự đoán nguy cơ đột quỵ từ mười thông tin nhân khẩu học và lâm sàng cơ bản, dựa trên hai bộ dữ liệu công khai trên Kaggle.

Bài toán được xây dựng theo dạng phân loại nhị phân và ước lượng xác suất:

* Lớp 0: Không ghi nhận đột quỵ.
* Lớp 1: Có ghi nhận đột quỵ.

## 3. Mục tiêu nghiên cứu

* Thu thập, kiểm tra và làm sạch hai tập dữ liệu công khai về đột quỵ, đồng thời xác định mối quan hệ giữa hai tập để bảo đảm kiểm chứng độc lập.
* Xây dựng quy trình tiền xử lý chống rò rỉ dữ liệu (`ColumnTransformer` fit chỉ trên tập huấn luyện).
* Phân tích và trực quan hóa dữ liệu khám phá (EDA).
* Huấn luyện và so sánh sáu thuật toán học máy: Logistic Regression, Decision Tree, SVM, Random Forest, XGBoost và LightGBM.
* So sánh ba chiến lược xử lý mất cân bằng dữ liệu: Không xử lý, SMOTE (nằm trong pipeline) và `class_weight`.
* Tối ưu siêu tham số bằng `GridSearchCV` 5-fold theo tiêu chí `PR-AUC` (`average_precision`).
* Chọn ngưỡng quyết định bằng chỉ số `F2-score` trên dự đoán out-of-fold, hiệu chuẩn xác suất (sigmoid/Platt scaling) và tính khoảng tin cậy bootstrap 95%.
* Kiểm chứng ngoài trên tập dữ liệu độc lập gồm 38.280 bệnh nhân.
* Giải thích mô hình bằng SHAP, LIME và permutation importance.
* Xây dựng ứng dụng web minh họa bằng Streamlit và lưu trữ mô hình, kết quả thực nghiệm.

## 4. Dữ liệu nghiên cứu

Đề tài sử dụng hai bộ dữ liệu công khai trên Kaggle:

* **Tập 1:** [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (5.110 bản ghi, 249 ca đột quỵ – 4,87%)
* **Tập 2:** [Cerebral Stroke Prediction-Imbalanced Dataset](https://www.kaggle.com/datasets/shashwatwork/cerebral-stroke-predictionimbalaced-dataset) (43.400 bản ghi, 783 ca đột quỵ – 1,80%)

Kết quả kiểm tra trùng lặp cho thấy toàn bộ **5.110 dòng** của Tập 1 nằm hoàn toàn trong Tập 2. Sau khi loại bỏ 5.110 dòng trùng và 10 dòng có giới tính `"Other"`, thu được **tập kiểm chứng ngoài độc lập** gồm **38.280 bản ghi** với **534 ca đột quỵ (1,39%)**.

### 4.1. Các tệp dữ liệu sử dụng

| STT | Tên tệp | Nội dung |
| :---: | :--- | :--- |
| 1 | `healthcare-dataset-stroke-data.csv` | Tập dữ liệu 1 (5.110 dòng), dùng để huấn luyện và kiểm thử nội bộ (sau khi loại 1 dòng giới tính `"Other"` còn 5.109 dòng) |
| 2 | `dataset.csv` | Tập dữ liệu 2 (43.400 dòng), dùng để tạo tập kiểm chứng ngoài độc lập (38.280 dòng) |

## 5. Các thuộc tính nghiên cứu

| STT | Thuộc tính | Ý nghĩa |
| :---: | :--- | :--- |
| 1 | `id` | Mã định danh (loại bỏ, không dùng làm đặc trưng) |
| 2 | `gender` | Giới tính (`Male`, `Female`, `Other`) |
| 3 | `age` | Tuổi (từ 0,08 đến 82) |
| 4 | `hypertension` | Tiền sử tăng huyết áp (`0`: Không, `1`: Có) |
| 5 | `heart_disease` | Tiền sử bệnh tim (`0`: Không, `1`: Có) |
| 6 | `ever_married` | Tình trạng hôn nhân (`Yes`, `No`) |
| 7 | `work_type` | Loại hình công việc (`Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked`) |
| 8 | `Residence_type` | Khu vực sinh sống (`Urban`, `Rural`) |
| 9 | `avg_glucose_level` | Đường huyết trung bình (mg/dL) |
| 10 | `bmi` | Chỉ số khối cơ thể (thiếu 201 giá trị ở Tập 1) |
| 11 | `smoking_status` | Tình trạng hút thuốc (`formerly smoked`, `never smoked`, `smokes`, `Unknown`) |
| 12 | `stroke` | Nhãn mục tiêu (`0`: Không đột quỵ, `1`: Có đột quỵ) |

## 6. Công nghệ và thư viện sử dụng

* Python 3
* Google Colab
* NumPy (`2.4.6`)
* Pandas (`2.2.3`)
* Scikit-learn (`1.6.1`)
* Imbalanced-learn (`0.14.2`)
* XGBoost (`3.4.1`)
* LightGBM (`4.6.0`)
* SHAP
* LIME (`0.2.0.1`)
* Matplotlib (`3.10.0`) & Seaborn
* Joblib (`1.6.0`)
* Streamlit (`1.67.0`)
* Cloudflare Tunnel

## 7. Cấu trúc các tệp trong repository

* `BCCN_LeNhatThien_110123180.docx`: Báo cáo đồ án chuyên ngành.
* `PL_DD_DQ.ipynb`: Notebook thực nghiệm toàn bộ quy trình trên Google Colab.
* `app.py`: Mã nguồn giao diện web dự đoán nguy cơ đột quỵ bằng Streamlit.
* `requirements.txt`: Danh sách thư viện và phiên bản dùng để tái lập môi trường.
* `DoAn_DotQuy_Full_Assets.zip`: Gói lưu trữ dữ liệu, các bảng kết quả (`.csv`), biểu đồ (`.png`), cấu hình (`thresholds.json`) và các mô hình đã huấn luyện/hiệu chuẩn (`.joblib`).

## 8. Quy trình tiền xử lý và thực nghiệm

1. **Làm sạch dữ liệu:** Loại cột `id` và các dòng có giới tính `"Other"`; điền giá trị thiếu của `smoking_status` thành `"Unknown"` ở tập kiểm chứng ngoài.
2. **Chia dữ liệu:** Tập 1 (5.109 mẫu) được chia phân tầng (`stratify`) theo tỷ lệ **80% huấn luyện** (4.087 mẫu, 199 ca đột quỵ) và **20% kiểm thử** (1.022 mẫu, 50 ca đột quỵ) với `random_state = 42`.
3. **Pipeline tiền xử lý** (fit duy nhất trên tập huấn luyện):
   * Biến số (`age`, `avg_glucose_level`, `bmi`): `KNNImputer(k=5)` → `StandardScaler`.
   * Biến nhị phân (`hypertension`, `heart_disease`): giữ nguyên (`passthrough`).
   * Biến phân loại (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`): `OneHotEncoder(drop='first', handle_unknown='ignore')`.
   * Kết quả sau mã hóa gồm **15 đặc trưng đầu vào**.
4. **Huấn luyện và tối ưu:** `GridSearchCV` với `StratifiedKFold(n_splits=5)` theo tiêu chí `average_precision` (PR-AUC) cho 5 kịch bản thực nghiệm (tách riêng tác động của tối ưu siêu tham số, `SMOTE` và `class_weight`).
5. **Chọn chiến lược, ngưỡng và hiệu chuẩn:** Chỉ chọn `SMOTE` hoặc `class_weight` nếu `CV PR-AUC` cao hơn "Không xử lý" tối thiểu **1 điểm phần trăm** (`MIN_GAIN = 0.01`). Ngưỡng quyết định được chọn theo cực đại `F2-score` trên dự đoán out-of-fold; xác suất được hiệu chuẩn sigmoid bằng `CalibratedClassifierCV(cv=3, ensemble=False)`.

## 9. Các mô hình học máy sử dụng

* **Logistic Regression** (tối ưu `C`)
* **Decision Tree** (tối ưu `max_depth`, `min_samples_split`)
* **Support Vector Machine – SVM** (tối ưu `C`, `kernel`)
* **Random Forest** (tối ưu `n_estimators`, `max_depth`)
* **XGBoost** (tối ưu `n_estimators`, `max_depth`, `learning_rate`)
* **LightGBM** (tối ưu `n_estimators`, `max_depth`, `learning_rate`)

## 10. Kết quả thực nghiệm chính

### 10.1. Kết quả trên tập kiểm thử nội bộ (ngưỡng tối ưu F2, chiến lược đã chọn)

| Mô hình | Chiến lược chọn | Ngưỡng | ROC-AUC [95% CI] | Recall [95% CI] | Precision [95% CI] | F2 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Không xử lý | 0,065 | 83,9 [78,1–89,5] | 80,0 [68,6–91,1] | 15,9 [11,5–20,4] | 44,4 |
| Decision Tree | Không xử lý | 0,054 | 81,8 [75,7–87,4] | 70,0 [56,5–83,3] | 15,3 [10,7–20,2] | 40,8 |
| **SVM** | **`class_weight`** | **0,073** | **83,8 [78,0–89,1]** | **78,0 [66,7–88,9]** | **17,3 [12,5–22,2]** | **45,9** |
| Random Forest | Không xử lý | 0,062 | 83,7 [78,1–89,0] | 76,0 [64,4–87,9] | 19,9 [14,5–25,5] | 48,6 |
| XGBoost | Không xử lý | 0,043 | 82,6 [77,2–88,2] | 82,0 [71,4–92,2] | 14,7 [10,7–19,0] | 42,9 |
| LightGBM | Không xử lý | 0,051 | 84,1 [78,4–89,7] | 78,0 [66,7–88,9] | 16,7 [12,1–21,6] | 45,0 |

### 10.2. Kết quả trên tập kiểm chứng ngoài (38.280 bệnh nhân, 534 ca đột quỵ)

| Mô hình | Chiến lược chọn | CV PR-AUC (%) | ROC-AUC toàn bộ (%) | ROC-AUC ≥18 tuổi (%) | PR-AUC (%) | Recall (%) | Precision (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Không xử lý | 18,63 | 85,0 [83,7–86,1] | 81,7 [80,3–83,1] | 6,2 | 77,9 | 4,7 |
| Decision Tree | Không xử lý | 14,99 | 82,6 [81,2–83,9] | 79,3 [77,7–81,3] | 5,2 | 68,0 | 4,5 |
| **SVM** | **`class_weight`** | **19,45** | **85,0 [83,6–86,1]** | **81,8 [80,2–83,2]** | **6,2** | **74,0** | **5,1** |
| Random Forest | Không xử lý | 18,00 | 85,0 [83,9–86,4] | 81,8 [80,2–83,3] | 6,4 | 67,4 | 5,6 |
| XGBoost | Không xử lý | 16,85 | 83,7 [82,4–85,2] | 80,5 [79,0–81,8] | 5,5 | 77,5 | 4,3 |
| LightGBM | Không xử lý | 16,44 | 84,5 [83,1–85,9] | 81,4 [79,6–83,0] | 6,0 | 74,2 | 5,0 |

## 11. Giải thích mô hình và ứng dụng web

* **Giải thích mô hình:** Kết quả từ SHAP, LIME và permutation importance đều cho thấy `age` là yếu tố chi phối mạnh nhất, tiếp theo là `hypertension`, `avg_glucose_level` và `heart_disease`. Thứ hạng đặc trưng giữa Tập 1 và Tập 2 rất ổn định (hệ số Spearman từ **0,97 đến 0,99**).
* **Ứng dụng web (Streamlit):** Cho phép người dùng chọn 1 trong 6 thuật toán (mặc định SVM), nhập 10 thông tin lâm sàng, kiểm tra tính hợp lệ đầu vào, xem điểm nguy cơ đã hiệu chuẩn, phân mức nguy cơ và biểu đồ giải thích LIME trực quan.

## 12. Hướng dẫn chạy chương trình

1. **Chạy notebook thực nghiệm:** Mở `PL_DD_DQ.ipynb` trên Google Colab, tải hai tệp `healthcare-dataset-stroke-data.csv` và `dataset.csv` vào thư mục gốc của phiên làm việc rồi chạy tuần tự từng ô lệnh (`Shift + Enter`).
2. **Khởi chạy ứng dụng web:** Chạy các ô lệnh ghi `app.py`, `requirements.txt` và khởi động Streamlit qua Cloudflare Tunnel:
   ```bash
   streamlit run app.py --server.port 8501 &>/dev/null &
   cloudflared tunnel --url http://localhost:8501
   ```
3. Mở đường link `trycloudflare.com` được tạo ra trên trình duyệt để sử dụng ứng dụng.

*(Lưu ý: Ứng dụng và kết quả nghiên cứu chỉ phục vụ mục đích học tập, không thay thế chẩn đoán của bác sĩ.)*

## 13. Kết luận

Đề tài đã xây dựng hoàn chỉnh quy trình ứng dụng học máy không rò rỉ dữ liệu cho bài toán phân loại và dự đoán nguy cơ đột quỵ từ hai bộ dữ liệu công khai trên Kaggle, đồng thời tạo được tập kiểm chứng ngoài độc lập gồm **38.280 bệnh nhân (534 ca đột quỵ)**.

Kết quả thực nghiệm cho thấy trên tập kiểm chứng ngoài, **SMOTE không vượt `class_weight` ở mô hình nào**, làm giảm hiệu năng của các mô hình dựa trên cây so với không xử lý, và chỉ có ích với SVM (nơi `class_weight` cũng cho hiệu quả tương đương). Năm trong sáu mô hình được chọn không xử lý mất cân bằng, riêng **SVM** sử dụng `class_weight` (đạt CV PR-AUC cao nhất **19,45%**). Trên tập kiểm chứng ngoài, các mô hình đạt **ROC-AUC từ 82,6% đến 85,0%** (79,3% đến 81,8% ở nhóm người lớn từ 18 tuổi), trong đó Logistic Regression, SVM và Random Forest cùng đạt **85,0%**. Hiệu chuẩn xác suất sigmoid đưa Brier score từ khoảng 0,15–0,19 (khi dùng SMOTE/class_weight) về khoảng 0,04, đồng thời cho thấy xác suất cần hiệu chuẩn lại khi tỷ lệ nền của quần thể thay đổi.

Kết quả nghiên cứu còn hạn chế do quy mô Tập 1 nhỏ (199 ca đột quỵ khi huấn luyện), Precision thấp (4,3% đến 5,6% trên tập ngoài), dữ liệu công khai chưa rõ nguồn gốc quần thể và ứng dụng chỉ chạy tạm thời trên Google Colab.

## 14. Hướng phát triển

* Bổ sung các biến lâm sàng có giá trị tiên lượng (huyết áp đo trực tiếp, lipid máu, rung nhĩ, tiền sử gia đình) và dữ liệu từ bệnh viện trong nước để kiểm chứng trên quần thể Việt Nam.
* Nghiên cứu thêm các kỹ thuật hiệu chuẩn khác (isotonic, hiệu chuẩn theo nhóm tuổi) và ước lượng tỷ lệ nền của quần thể đích để tự động điều chỉnh xác suất.
* Thử nghiệm các mô hình có tính giải thích nội tại như Explainable Boosting Machine (EBM) và so sánh với SHAP.
* Phân tích tính công bằng thuật toán (fairness) giữa các nhóm giới tính và độ tuổi; đánh giá chi phí – lợi ích khi chọn ngưỡng sàng lọc.
* Triển khai ứng dụng web lên hạ tầng ổn định (ví dụ Streamlit Community Cloud) thay cho Google Colab.
````[cite: 2]
