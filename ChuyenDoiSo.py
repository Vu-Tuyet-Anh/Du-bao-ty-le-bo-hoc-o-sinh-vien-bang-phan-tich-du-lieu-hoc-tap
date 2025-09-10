import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import webbrowser

# Đọc dữ liệu
df = pd.read_excel("du_lieu_sinh_vien.xlsx")
# --- XỬ LÝ DỮ LIỆU ---
# 1) Kiểm tra dữ liệu thiếu
print("Số lượng giá trị thiếu mỗi cột:")
print(df.isna().sum())
# 2) Cột số & phân loại
num_cols = ["TBC học tập","Số tín chỉ hoàn thành","Số tín chỉ chưa hoàn thành","Số môn học lại"]
cat_cols = ["Giới tính","Quê quán","Ngành học","Lớp"]

# Điền giá trị thiếu
for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())  # trung bình cho số
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])  # mode cho categorical

# 2) Loại bỏ giá trị ngoại lai
# Ví dụ TBC học tập chỉ trong 0-10
df = df[(df["TBC học tập"] >= 0) & (df["TBC học tập"] <= 10)]
# Số tín chỉ hoàn thành >=0
df = df[df["Số tín chỉ hoàn thành"] >= 0]
df = df[df["Số tín chỉ chưa hoàn thành"] >= 0]
df = df[df["Số môn học lại"] >= 0]

# 3) Feature engineering: 
df["Tỷ lệ môn trượt"] = df["Số môn học lại"] / (df["Số tín chỉ hoàn thành"] + df["Số tín chỉ chưa hoàn thành"] + 1e-5)

# 4) Có thể log-transform cho số tín chỉ chưa hoàn thành nếu phân bố quá lệch
df["Số tín chỉ chưa hoàn thành (log)"] = np.log1p(df["Số tín chỉ chưa hoàn thành"])

# --- CẬP NHẬT CỘT SỐ CHO PIPELINE ---
num_cols_updated = ["TBC học tập","Số tín chỉ hoàn thành","Số tín chỉ chưa hoàn thành",
                    "Số môn học lại","Tỷ lệ môn trượt","Số tín chỉ chưa hoàn thành (log)"]

# 3) Gán nhãn nguy cơ
df["Nguy cơ bỏ học"] = df["Số môn học lại"].apply(lambda x: "Không nguy cơ" if x < 5 else "Nguy cơ bỏ học")

# 4) Train/test split
X = df[num_cols + cat_cols]
y = df["Nguy cơ bỏ học"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5) Pipeline + Random Forest
pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])
rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
pipe = Pipeline([("prep", pre), ("clf", rf)])
pipe.fit(X_train, y_train)

# 6) Dự báo toàn bộ dữ liệu
df["Nguy cơ bỏ học (dự báo)"] = pipe.predict(X)
proba = pipe.predict_proba(X)
df["Xác suất nguy cơ (%)"] = np.max(proba, axis=1) * 100

# --- Dự báo toàn bộ dữ liệu ---
proba = pipe.predict_proba(X)
# Xác suất cho lớp "Nguy cơ bỏ học"
idx_risk = list(pipe.classes_).index("Nguy cơ bỏ học")
df["% Xác suất"] = proba[:, idx_risk] * 100
df["Nguy cơ bỏ học (dự báo)"] = df["% Xác suất"].apply(lambda x: "Nguy cơ bỏ học" if x >= 50 else "Không nguy cơ")

# 7) So sánh các mô hình
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
}
results=[]
for name, model in models.items():
    pipe_model=Pipeline([("prep", pre), ("clf", model)])
    pipe_model.fit(X_train, y_train)
    y_pred=pipe_model.predict(X_test)
    results.append((name, accuracy_score(y_test, y_pred)))
results_df = pd.DataFrame(results, columns=["Mô hình","Accuracy"])

# 8) Feature importance (lọc các đặc trưng cần thiết)
importances = pipe.named_steps["clf"].feature_importances_
feature_names_num = num_cols
feature_names_cat = pipe.named_steps["prep"].transformers_[1][1].get_feature_names_out(cat_cols)
feature_names = np.concatenate([feature_names_num, feature_names_cat])

fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})

# Gom nhóm các biến one-hot về chung 1 đặc trưng gốc
def simplify_feature(f):
    for c in cat_cols:
        if f.startswith(c):
            return c
    return f
fi_df["Feature"] = fi_df["Feature"].map(simplify_feature)
fi_df = fi_df.groupby("Feature", as_index=False)["Importance"].sum()

# Giữ lại các đặc trưng chính
selected_features = [
    "Ngành học", "Lớp", "TBC học tập",
    "Số tín chỉ hoàn thành", "Số tín chỉ chưa hoàn thành", "Số môn học lại"
]
fi_df = fi_df[fi_df["Feature"].isin(selected_features)]
fi_df = fi_df.sort_values("Importance", ascending=True)

# 9) Confusion matrix
y_test_pred = pipe.predict(X_test)
cm = confusion_matrix(y_test, y_test_pred, labels=pipe.classes_)
fig_cm = ff.create_annotated_heatmap(
    z=cm,
    x=list(pipe.classes_),
    y=list(pipe.classes_),
    colorscale='Blues',
    showscale=True
)
fig_cm.update_layout(title_text='Ma trận nhầm lẫn', width=800, height=500)

# 10) Biểu đồ Plotly
fig_hist = px.histogram(df, x="TBC học tập", nbins=20, title="TBC học tập	", width=800, height=500)
fig_count = px.histogram(df, x="Số môn học lại", color="Nguy cơ bỏ học", title="Phân bố số môn học lại", width=800, height=500)
fig_pie = px.pie(df, names="Nguy cơ bỏ học", title="Tỉ lệ nguy cơ bỏ học", width=800, height=500)
fig_scatter = px.scatter(df, x="TBC học tập", y="Số môn học lại", color="Nguy cơ bỏ học",
                         title="Quan hệ GPA – Số môn học lại – Nguy cơ bỏ học", width=800, height=500)
fig_bar_models = px.bar(results_df, x="Mô hình", y="Accuracy", text_auto=True, width=800, height=500, title="So sánh Accuracy các mô hình")
fig_bar_fi = px.bar(fi_df.head(10), x="Importance", y="Feature", orientation="h", width=800, height=500, title="Mức độ quan trọng của các đặc trưng")

# 11) Tạo HTML
html_file = "du_bao_bo_hoc.html"
# --- Xuất dữ liệu sang HTML ---
with open(html_file, "w", encoding="utf-8") as f:
    f.write("""
<html>
<head>
<title>Dự báo bỏ học sinh viên</title>
<style>
body { font-family: Arial, sans-serif; margin: 20px; background:#f7f7f7;}
h1,h2{color:#333;}
.card { background:white; margin:20px 0; padding:20px; border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.2);}
#resultTable {border-collapse: collapse; width: 100%; margin-top: 10px;}
#resultTable th, #resultTable td {border: 1px solid #ddd; padding: 8px; text-align:center;}
#resultTable th {background-color:#4CAF50; color:white;}
input, button { padding:5px 10px; margin:5px; border-radius:5px;}
</style>
</head>
<body>
<h1>Dự báo nguy cơ bỏ học sinh viên</h1>

<div class="card">
<h2>Tra cứu sinh viên theo Mã SV</h2>
<input type='text' id='msvInput' placeholder='Nhập Mã SV...'/>
<button onclick='searchStudent()'>Tìm kiếm</button>
<table id='resultTable'>
<thead>
<tr>
<th>Mã SV</th><th>Họ và tên</th><th>Ngày sinh</th><th>Giới tính</th>
<th>Quê quán</th><th>Ngành học</th><th>Lớp</th>
<th>TBC học tập</th><th>Số tín chỉ hoàn thành</th>
<th>Số tín chỉ chưa hoàn thành</th><th>Số môn học lại</th>
<th>% Xác suất</th><th>Nguy cơ bỏ học</th>
</tr>
</thead>
<tbody></tbody>
</table>
</div>

<script>
const students = [
""")
    # Xuất dữ liệu sinh viên sang JS
    for _, row in df.iterrows():
        f.write(f"""{{
            msv:'{row['Mã SV']}',name:'{row['Họ và tên']}',dob:'{row.get('Ngày sinh','')}',
            gender:'{row.get('Giới tính','')}',hometown:'{row.get('Quê quán','')}',major:'{row.get('Ngành học','')}',
            class:'{row.get('Lớp','')}',gpa:'{row.get('TBC học tập','')}',credits_done:'{row.get('Số tín chỉ hoàn thành','')}',
            credits_not_done:'{row.get('Số tín chỉ chưa hoàn thành','')}',failed_subjects:'{row.get('Số môn học lại','')}',
            proba:'{round(row['% Xác suất'],2)}%', risk:'{row['Nguy cơ bỏ học (dự báo)']}'
        }},\n""")
    f.write("""
];

function searchStudent(){
    const input = document.getElementById('msvInput').value.trim();
    const tbody = document.getElementById('resultTable').getElementsByTagName('tbody')[0];
    const student = students.find(s=>s.msv === input);
    if(student){
        const row = document.createElement('tr');
        let riskColor = student.risk === "Nguy cơ bỏ học" ? "red" : "green";
        row.innerHTML = `
            <td>${student.msv}</td><td>${student.name}</td><td>${student.dob}</td><td>${student.gender}</td>
            <td>${student.hometown}</td><td>${student.major}</td><td>${student.class}</td>
            <td>${student.gpa}</td><td>${student.credits_done}</td><td>${student.credits_not_done}</td>
            <td>${student.failed_subjects}</td><td>${student.proba}</td>
            <td style="color:${riskColor}; font-weight:bold;">${student.risk}</td>
        `;
        if (tbody.firstChild) {
            tbody.insertBefore(row, tbody.firstChild);
        } else {
            tbody.appendChild(row);
        }
    } else {
        alert("Không tìm thấy sinh viên!");
    }
}

</script>
""")

    # Chèn biểu đồ trực tiếp, không tạo div rỗng trước
    f.write('<div class="card">' + fig_hist.to_html(full_html=False, include_plotlyjs='cdn') + '</div>')
    f.write('<div class="card">' + fig_count.to_html(full_html=False, include_plotlyjs=False) + '</div>')
    f.write('<div class="card">' + fig_pie.to_html(full_html=False, include_plotlyjs=False) + '</div>')
    f.write('<div class="card">' + fig_scatter.to_html(full_html=False, include_plotlyjs=False) + '</div>')
    f.write('<div class="card">' + fig_bar_models.to_html(full_html=False, include_plotlyjs=False) + '</div>')
    f.write('<div class="card">' + fig_bar_fi.to_html(full_html=False, include_plotlyjs=False) + '</div>')
    f.write('<div class="card">' + fig_cm.to_html(full_html=False, include_plotlyjs=False) + '</div>')

    f.write("</body></html>")

webbrowser.open(html_file)
print(f"✅ Đã tạo file HTML: {html_file}")
