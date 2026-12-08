# Module 12: Python for AI and Data Science (Python cho AI và Khoa học dữ liệu)

> [!NOTE]
> Module bổ sung do repository biên soạn, hỗ trợ nền tảng Software Development và Data Analysis; không phải module hay tỷ trọng thi chính thức do NVIDIA công bố. Ưu tiên hiểu shape, luồng dữ liệu và ranh giới fit/transform hơn là thuộc mọi API.

## 1. Từ dữ liệu đến model: bản đồ cho Developer

![Quy trình chia dữ liệu trước khi fit preprocessing và model](../../assets/images/ml-pipeline.svg)

[Xem hình ở kích thước gốc](../../assets/images/ml-pipeline.svg)

| Công việc | Thư viện thường gặp | Cần hiểu |
| :--- | :--- | :--- |
| Mảng số, vector, ma trận | NumPy | Shape, axis, broadcasting, nhân ma trận |
| Làm sạch và tổng hợp bảng | Pandas | Filter, missing values, groupby, merge |
| ML cổ điển | scikit-learn | Estimator, fit/predict/transform, Pipeline |
| Tensor, gradient, neural network | PyTorch | Device, autograd, Dataset/DataLoader |
| Tokenize và dùng model có sẵn | Hugging Face | Tokenizer khớp model, attention mask, revision |
| Biểu đồ | Matplotlib | Trục, nhãn, đơn vị và dữ liệu nguồn |
| Data science trên GPU | RAPIDS | cuDF/cuML; xem [Module 08](./Module_08_NVIDIA_Ecosystem.md) |
| Tích hợp model service | HTTP client / SDK của backend | Timeout, schema, lỗi và token usage |

Các ví dụ cần môi trường có sẵn thư viện tương ứng; không phải thành phần phải cài để mở trang học. Dữ liệu nhỏ là minh họa, không chứng minh chất lượng production.

## 2. NumPy: nhìn shape trước khi tính

```python
import numpy as np

# Hai mẫu, mỗi mẫu có ba đặc trưng.
X = np.array([[1., 2., 3.],
              [4., 5., 6.]])       # (2, 3)
w = np.array([[0.1], [0.2], [0.3]]) # (3, 1)
b = np.array([1.])                 # (1,)
prediction = X @ w + b             # (2, 1): [[2.4], [4.2]]
print(prediction)
print(X.mean(axis=0))              # (3,): [2.5, 3.5, 4.5]
```

- **@:** nhân ma trận; chiều trong phải khớp: (2,3) @ (3,1) → (2,1).
- **\*:** nhân từng phần tử, có broadcasting; khác @.
- **Broadcasting:** so shape từ phải sang trái, mỗi chiều phải bằng nhau hoặc một chiều bằng 1 (chiều thiếu xem như 1).
- **Axis 0** trong bảng 2D: tổng hợp dọc các hàng, còn một giá trị mỗi cột; axis 1 tổng hợp các cột của mỗi hàng.
- **Bẫy:** prediction (2,1) trừ target (2,) có thể tạo kết quả (2,2) qua broadcasting. Chuyển cả hai về cùng shape trước khi tính loss.

**Ví dụ feature scaling:** trừ mean train có shape (3,) khỏi X (2,3) được broadcast theo mỗi hàng. Không lấy mean từ cả test.

Nguồn: [NumPy — broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [quickstart và axis](https://numpy.org/doc/stable/user/quickstart.html).

### 2.1. Broadcasting sai có thể vẫn chạy không báo lỗi

Giả sử prediction = `[[2],[4]]` có shape (2,1), target = `[1,3]` có shape (2,). NumPy broadcast phép trừ thành:

| | target 1 | target 3 |
| :--- | ---: | ---: |
| prediction 2 | 1 | -1 |
| prediction 4 | 3 | 1 |

Kết quả (2,2) thay vì hai residual `[1,1]`. MSE sai là $(1+1+9+1)/4=3$, còn MSE đúng là 1.

```python
# Nối tiếp X/w/b ở ví dụ mục 2.
target = np.array([2., 4.])
pred = prediction.reshape(-1)
assert pred.shape == target.shape
residual = pred - target
mse = np.mean(residual ** 2)  # (0.4**2 + 0.2**2)/2 = 0.10
```

Đây là hai bộ số minh họa riêng: bảng đầu dùng prediction 2/4, code dùng prediction 2.4/4.2 ở mục 2. Không chỉ nhìn loss là một scalar để kết luận shape đúng.

## 3. Pandas: lọc, groupby, merge và thời điểm dữ liệu

```python
import pandas as pd

orders = pd.DataFrame({
    "customer_id": [1, 1, 2],
    "amount": [100., 50., 80.],
    "status": ["paid", "pending", "paid"],
})
customers = pd.DataFrame({
    "customer_id": [1, 2],
    "segment": ["A", "B"],
})
paid = orders.loc[orders["status"].eq("paid")]
summary = paid.groupby("customer_id", as_index=False)["amount"].sum()
result = summary.merge(
    customers, on="customer_id", how="left", validate="many_to_one"
)
print(result)  # customer 1: 100; customer 2: 80
```

**Vì sao validate merge?** Nếu bảng customers vô tình trùng customer_id, join có thể nhân bản dòng và làm tổng doanh thu sai. Kiểm tra khóa, unmatched rows và cardinality trước khi train.

**Làm sạch:** kiểm tra dtype, missing values, trùng bản ghi và khoảng giá trị hợp lệ. Chọn điền khuyết dựa trên dữ liệu/miền; fit thống kê chỉ trên train. Không tự xóa outlier vì “khác số đông” nếu đó là fraud thật.

**Bẫy thời gian:** tổng chi tiêu 30 ngày sau khi khách đã churn không được làm feature dự đoán churn tại ngày hôm nay. Với nhiều record cùng người cần chia group hoặc thời gian theo mục tiêu, không chỉ shuffle từng dòng.

Nguồn: [Pandas — merge và validate](https://pandas.pydata.org/docs/user_guide/merging.html), [groupby](https://pandas.pydata.org/docs/user_guide/groupby.html).

## 4. scikit-learn: baseline và Pipeline không rò rỉ

Ví dụ hoàn chỉnh dưới đây dùng dữ liệu tổng hợp, tách test trước; cross-validation chỉ trong train. Hai ứng viên dùng **cùng folds và metric**, không nhìn test để chọn tham số.

```python
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=5,
    n_redundant=0, weights=[0.9, 0.1], random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42,
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

baseline = DummyClassifier(strategy="prior")
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)
for name, candidate in [("baseline", baseline), ("logistic", model)]:
    scores = cross_val_score(
        candidate, X_train, y_train, cv=cv, scoring="average_precision",
    )
    print(name, "CV AP:", scores.mean(), "SD:", scores.std())

# Ví dụ giả định đã quyết định dùng logistic sau đánh giá validation/CV.
model.fit(X_train, y_train)
test_probability = model.predict_proba(X_test)[:, 1]
print("Final test AP:", average_precision_score(y_test, test_probability))
```

**fit** học tham số/thống kê; **transform** dùng thống kê đã học; **predict** trả nhãn, predict_proba trả xác suất. Pipeline fit lại imputer/scaler trong **mỗi training fold**. AP là average precision, không gọi mặc định là PR-AUC hình thang.

Nếu thêm SMOTE, dùng **imblearn.pipeline.Pipeline** để resample training fold; không resample validation/test. Tuning threshold, class weight hoặc hyperparameters cũng chỉ dùng train/CV/validation. Không sửa model dựa trên test đã báo rồi tiếp tục coi test đó độc lập.

Nguồn: [scikit-learn — common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [Pipeline](https://scikit-learn.org/stable/modules/compose.html), [imbalanced-learn — leakage](https://imbalanced-learn.org/stable/common_pitfalls.html).

## 5. PyTorch: tensor, autograd và DataLoader

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.tensor([[2.]], device=device)
y = torch.tensor([[4.]], device=device)
model = torch.nn.Linear(1, 1, bias=False).to(device)
with torch.no_grad():
    model.weight.fill_(1.)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

model.train()
optimizer.zero_grad()               # Xóa gradient từ bước trước.
loss = torch.nn.functional.mse_loss(model(x), y)
loss.backward()                     # dL/dw = -8 ở ví dụ này.
optimizer.step()                    # w từ 1 thành 1.8.
print(model.weight.detach().cpu())

model.eval()                        # Đổi hành vi dropout/BatchNorm.
with torch.inference_mode():        # Tắt theo dõi autograd cho inference.
    print(model(x).cpu())            # Xấp xỉ [[3.6]].

dataset = TensorDataset(
    torch.tensor([[1.], [2.], [3.], [4.]]),
    torch.tensor([[2.], [4.], [6.], [8.]]),
)
loader = DataLoader(
    dataset, batch_size=2, shuffle=True,
    generator=torch.Generator().manual_seed(42),
)
for batch_x, batch_y in loader:
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    # Minh họa lấy batch; chưa thêm vòng training ở đây.
```

Model và tensor phải ở device tương thích; dữ liệu CPU không tự nằm trên GPU chỉ vì có GPU. Gradient mặc định **tích lũy**, nên zero_grad là quyết định rõ ràng trong loop. model.eval không tự tắt autograd, inference_mode không tự gọi eval.

**Dataset** cung cấp mẫu; **DataLoader** gom batch, shuffle và hỗ trợ workers. Pinned memory/non_blocking là tối ưu có điều kiện, xem [Module 01](./Module_01_AI_Infrastructure.md). Seed hỗ trợ tái lập, không bảo đảm bit-for-bit giữa mọi nền tảng; xem [Module 11](./Module_11_Experiment_Design_and_Data_Visualization.md).

Nguồn: [PyTorch — autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html), [Dataset/DataLoader](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html).

## 6. Hugging Face, biểu đồ và tích hợp dịch vụ

### Tokenizer và model phải đi cùng nhau

Đoạn sau là **mẫu ghép vào dự án**; model_dir là thư mục model đã được kiểm tra và tải sẵn, không phải tên model cụ thể cần tải:

```python
from transformers import AutoModel, AutoTokenizer

def encode_texts(model_dir, texts):
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
    )
    model = AutoModel.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False,
    ).eval()
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=128, return_tensors="pt",
    )
    import torch
    with torch.inference_mode():
        output = model(**inputs)
    return output
```

Dùng model hỗ trợ AutoModel và tokenizer có pad token phù hợp. Batch chứa input_ids và attention_mask; tokenizer/model khác vocabulary có thể gây lỗi hoặc kết quả vô nghĩa. Hàm trên trả model output, **không mặc định tạo sentence embedding chất lượng**; cần pooling/normalization theo model card. Với model từ xa, lưu revision cố định và xem license trước khi sử dụng.

### Vẽ loss có nhãn bằng Matplotlib

```python
import matplotlib.pyplot as plt

epochs = [1, 2, 3, 4]
train_loss = [0.9, 0.6, 0.4, 0.2]
validation_loss = [1.0, 0.7, 0.5, 0.6]
fig, ax = plt.subplots()
ax.plot(epochs, train_loss, marker="o", label="Train")
ax.plot(epochs, validation_loss, marker="s", label="Validation")
ax.set(xlabel="Epoch", ylabel="Loss", title="Synthetic example")
ax.legend()
fig.tight_layout()
fig.savefig("loss-example.png", dpi=150)
plt.close(fig)
```

Số liệu minh họa: validation tốt nhất ở epoch 3, không chọn epoch 4 chỉ vì train loss thấp nhất.

### Hợp đồng khi gọi API

Trước khi gọi endpoint: xác định schema, timeout, authentication và giới hạn payload. Phân biệt network timeout, lỗi HTTP, response không đúng schema và kết quả sai nghiệp vụ. Chỉ retry lỗi tạm thời với backoff có giới hạn; thao tác ghi cần idempotency. Không hard-code secret; chỉ log metadata phù hợp.

Xem mẫu gọi endpoint và xác thực JSON tại [Module 06, mục 6](./Module_06_Model_Customization.md). Không cần gọi API trả phí để học các ví dụ NumPy/scikit-learn/PyTorch ở trên.

**Serialization:** lưu cả preprocessing, model và label mapping cùng version; với PyTorch thường lưu state_dict và cấu hình kiến trúc. Không nạp pickle/joblib/checkpoint không tin cậy. ONNX là biểu diễn đồ thị, không tự bảo đảm mọi operator/model đều tương thích.

Nguồn: [Hugging Face — tokenizer](https://huggingface.co/docs/transformers/main/en/tokenizer_summary), [Matplotlib — quick start](https://matplotlib.org/stable/users/explain/quick_start.html), [PyTorch — lưu và tải](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

## 7. Tự kiểm tra

<details>
<summary>1. (32, 1) trừ (32,) có luôn ra 32 sai số không?</summary>

Không. Broadcasting có thể tạo ma trận (32,32); cần đồng nhất shape target/prediction.
</details>

<details>
<summary>2. Vì sao không fit scaler trên cả dữ liệu rồi mới cross-validation?</summary>

Mean/std đã dùng thông tin validation. Đặt scaler trong Pipeline để fit riêng trên training fold.
</details>

<details>
<summary>3. Vì sao gọi model.eval() mà vẫn có gradient?</summary>

eval chỉ chuyển chế độ của các lớp như dropout/BatchNorm; dùng no_grad hoặc inference_mode khi không cần autograd.
</details>

<details>
<summary>4. Join làm số dòng tăng gấp đôi: kiểm tra gì trước?</summary>

Cardinality và khóa trùng ở bảng được join. Dùng validate phù hợp, kiểm tra unmatched rows và tổng sau join.
</details>

**Ngày đối chiếu nguồn:** 2026-12-07. Các mẫu code mang tính giảng dạy; kết quả số ML phụ thuộc phiên bản, nền tảng và dữ liệu. Xem [Module 13](./Module_13_AI_System_Design_and_Troubleshooting.md) để luyện cách chẩn đoán.
