# Module 10: Additional Technical Topics (Các Chủ đề Kỹ thuật Bổ trợ Quan trọng)

> [!IMPORTANT]
> **Trọng tâm ôn thi NCA-GENL ở Module 10 (Thuộc Domain "Core ML & AI Knowledge - 30%" & "Software Development - 24%"):**
> Nắm vững giải phẫu một Nơ-ron và vòng lặp toán học **Forward Propagation $\to$ Loss Function (MSE vs. Cross-Entropy) $\to$ Backpropagation & Optimizers (SGD, Adam, AdamW)**; hiểu sâu hiện tượng **Vanishing Gradients vs. Exploding Gradients** qua phép ẩn dụ Trò chơi truyền tin và cách khắc phục bằng hàm kích hoạt **ReLU / GELU / SwiGLU** cùng **Skip/Residual Connections**; phân biệt **ReLU vs. Leaky ReLU vs. Sigmoid vs. Tanh vs. Softmax**; hiểu sự khác nhau giữa **Layer Normalization (LayerNorm / RMSNorm) vs. Batch Normalization** và vai trò của **Dropout**; nắm chắc 2 pha của **Diffusion Models (Forward vs. Reverse Diffusion)**, **Latent Diffusion (VAE + U-Net/DiT + CLIP)** và tham số **CFG Scale**; cùng các khái niệm **Vision Transformer (ViT)**, **NER (Named Entity Recognition)**, **Extractive vs. Abstractive Summarization**, **RAD (Rapid Application Development)** và hệ sinh thái **Hugging Face (`transformers`, `datasets`, `peft`, `safetensors`)**.

---

## 1. Cơ chế Toán học Huấn luyện Mạng Nơ-ron & Cấu tạo một Nơ-ron

### 1.1. Giải phẫu bên trong 1 Nơ-ron Nhân tạo (Artificial Neuron / Perceptron)
Lấy cảm hứng từ tế bào thần kinh sinh học trong não người (có sợi nhánh Dendrites nhận tín hiệu, thân tế bào Soma tổng hợp, và sợi trục Axon phát xung điện qua khớp thần kinh Synapse), mỗi nơ-ron nhân tạo hoạt động như một hàm toán học gồm **2 bộ phận nối tiếp nhau**:

```mermaid
flowchart LR
    X1["Đầu vào x₁ × Trọng số w₁"]
    X2["Đầu vào x₂ × Trọng số w₂"]
    X3["Đầu vào x₃ × Trọng số w₃"]
    Bias["Độ lệch b (Bias)"]

    Calc["1. Calculation Engine (Tổng Tuyến tính)<br/>z = (w₁x₁ + w₂x₂ + w₃x₃) + b = W·X + b"]
    
    Act["2. Decision Engine (Activation Function - Hàm Kích hoạt Phi tuyến)<br/>a = f(z) (Ví dụ: ReLU, GELU, SwiGLU, Sigmoid)<br/>Quyết định nơ-ron có 'bật sáng' (fire) và truyền tín hiệu đi tiếp hay không!"]

    Out["Đầu ra a truyền sang<br/>các nơ-ron tầng tiếp theo"]

    X1 & X2 & X3 & Bias --> Calc ==> Act ==> Out
```

* **Vai trò của Trọng số ($w_i$ - Weights) và Độ lệch ($b$ - Bias):**
  * **Weights ($w_i$):** Quyết định **mức độ quan trọng (cường độ ảnh hưởng)** của từng đặc trưng đầu vào $x_i$ (nếu $w_i > 0$ là kích thích, $w_i < 0$ là ức chế, $w_i = 0$ là bỏ qua hoàn toàn đặc trưng đó).
  * **Bias ($b$):** Hằng số dịch chuyển ngưỡng kích hoạt (giúp đường thẳng $z = wx + b$ không bị ép phải đi qua gốc tọa độ $(0,0)$).
* **Câu hỏi bản chất: Tại sao cần có Hàm kích hoạt phi tuyến (Non-linear Activation Function)?**
  * Nếu bỏ hàm kích hoạt phi tuyến đi (hoặc chỉ dùng hàm tuyến tính $f(z) = z$), thì dù có xếp chồng nhiều tầng tuyến tính liên tiếp nhau, tích của các phép nhân ma trận tuyến tính $W_{N}(\dots(W_2(W_1 x + b_1) + b_2)\dots)$ theo đại số tuyến tính vẫn **rút gọn thành một phép biến đổi tuyến tính duy nhất ($y = W_{\text{total}}x + b_{\text{total}}$ — tương đương mạng 1 lớp không có tầng ẩn)**!
  * Chính các **Hàm kích hoạt phi tuyến (Non-linearities)** mới giúp mạng nơ-ron sâu có khả năng biểu diễn các mối quan hệ phi tuyến phức tạp (**Định lý Xấp xỉ Vạn năng - Universal Approximation Theorem**) như nhận diện hình ảnh, giọng nói hay hiểu ngôn ngữ tự nhiên.

---

### 1.2. Bốn thành phần trong Vòng lặp Huấn luyện (The 4-Step Training Loop)
Mọi quá trình huấn luyện mạng nơ-ron trong PyTorch/TensorFlow đều lặp đi lặp lại 4 bước toán học sau cho mỗi Mini-batch:

```mermaid
flowchart LR
    Step1["Bước 1: Forward Propagation<br/>(Lan truyền xuôi)<br/>Đưa dữ liệu X đi qua các tầng<br/>tính ra dự đoán ŷ"]
    
    Step2["Bước 2: Loss Calculation<br/>(Tính Hàm mất mát)<br/>So sánh dự đoán ŷ với nhãn thật y<br/>để đo sai số L(y, ŷ)"]
    
    Step3["Bước 3: Backpropagation<br/>(Lan truyền ngược)<br/>Áp dụng Chain Rule tính đạo hàm<br/>Gradient ∂L/∂W từ cuối về đầu mạng"]
    
    Step4["Bước 4: Optimizer Step<br/>(Minh họa SGD cơ bản)<br/>W_new = W_old - η · (∂L/∂W)<br/>Adam/AdamW có thêm trạng thái và quy tắc cập nhật"]

    Step1 ==> Step2 ==> Step3 ==> Step4
    Step4 -.->|"Qua Mini-batch tiếp theo"| Step1
```

1. **Forward Propagation (Lan truyền xuôi):** Dữ liệu đầu vào $X$ đi xuôi từ tầng Input qua các tầng Hidden đến tầng Output để sinh ra **kết quả dự đoán ($\hat{y}$)**.
2. **Loss Function (Hàm mất mát / Hàm mục tiêu):** Đo lường khoảng cách sai số giữa dự đoán của mô hình ($\hat{y}$) và nhãn thực tế đúng (**Ground Truth $y$**).
   * *Bài toán Hồi quy (Regression - dự đoán số liên tục):* Dùng **MSE (Mean Squared Error)**: $L = \frac{1}{n}\sum (y - \hat{y})^2$ hoặc **MAE (L1 Loss)**.
   * *Bài toán Phân loại nhị phân (Binary Classification):* Dùng **Binary Cross-Entropy Loss (Log Loss)**.
   * *Bài toán Phân loại đa lớp & Dự đoán token tiếp theo trong LLM:* Dùng **Categorical Cross-Entropy Loss** (Negative Log-Likelihood của token đúng).
3. **Backpropagation (Lan truyền ngược):** Áp dụng quy tắc đạo hàm hàm hợp (**Chain Rule**) trong giải tích để truyền ngược tín hiệu sai số từ tầng Output về lại từng tầng ẩn phía trước, tính toán chính xác vector đạo hàm riêng (**Gradients** $\nabla_W L = \frac{\partial L}{\partial W}$) cho từng trọng số trong mạng.
4. **Optimizer (Thuật toán tối ưu hóa – SGD, Momentum, Adam, AdamW):** Dùng Gradient và Learning Rate để cập nhật trọng số. Công thức dưới đây minh họa **SGD cơ bản**, không phải công thức đầy đủ của Adam/AdamW:
   $$W_{t+1} = W_t - \eta \cdot \nabla L(W_t)$$
   * **SGD (Stochastic Gradient Descent):** Bước xuống đồi với tốc độ học cố định cho mọi tham số; dễ bị dao động ở các hẻm núi hẹp.
   * **Adam (Adaptive Moment Estimation) & AdamW:** Các lựa chọn phổ biến cho Transformer. Adam dùng trung bình trượt gradient và bình phương gradient để điều chỉnh bước theo tham số; AdamW tách weight decay khỏi cập nhật thích nghi. Weight decay của AdamW **không tương đương tổng quát với L2 trong loss của Adam**; lựa chọn optimizer vẫn cần thực nghiệm.

---

## 2. Vấn đề Triệt tiêu & Bùng nổ Đạo hàm (Vanishing & Exploding Gradients) và Các Hàm Kích hoạt

### 2.1. Hiện tượng Vanishing Gradients (Triệt tiêu đạo hàm) vs. Exploding Gradients (Bùng nổ đạo hàm)
Khi mạng nơ-ron có rất nhiều tầng sâu (ví dụ 50 – 100 tầng), trong quá trình **Backpropagation**, đạo hàm tại tầng đầu tiên (Layer 1) được tính bằng **tích nhân liên tiếp (Chain Rule)** của các đạo hàm từ tầng cuối cùng ngược về tầng đầu:
$$\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial a_N} \times \frac{\partial a_N}{\partial a_{N-1}} \times \dots \times \frac{\partial a_2}{\partial a_1} \times \frac{\partial a_1}{\partial W_1}$$

* **Vanishing Gradients (Triệt tiêu đạo hàm):**
  * Nếu mỗi tầng sử dụng hàm kích hoạt **Sigmoid** (vốn có đạo hàm cực đại chỉ bằng **$0.25$**, và ở hai đầu bão hòa đạo hàm gần bằng $0$), thì sau khi nhân liên tiếp qua 50 tầng:
    $$(0.25)^{50} \approx 8 \times 10^{-31} \to \mathbf{0}$$
  * **Phép ẩn dụ Trò chơi Truyền tin (Whispering Game / Telephone Game Analogy):**
    Giống như 100 người xếp thành một hàng dọc chơi trò truyền tin thì thầm. Người đứng cuối hàng (Output layer) nói rất rõ sai số ở đâu cho người thứ 99, nhưng qua mỗi người âm lượng lại giảm đi 4 lần. Đến khi truyền tới những người đứng đầu hàng (Early layers), âm thanh đã **tắt ngấm hoàn toàn (tiến về 0)** — những người đầu hàng không nghe thấy gì nên **các tầng đầu tiên ngừng học hoàn toàn ($W_{\text{new}} = W_{\text{old}} - 0$)**!
* **Exploding Gradients (Bùng nổ đạo hàm):**
  * Ngược lại, nếu các ma trận trọng số có giá trị lớn hơn $1$ (ví dụ $2.0$), sau khi nhân liên tiếp 50 tầng: $2^{50} \approx 1.12 \times 10^{15} \to \infty$ (`NaN`), khiến bước cập nhật trọng số văng khỏi quỹ đạo và phá hỏng mô hình ngay lập tức!

```mermaid
flowchart RL
    Out["Tầng Cuối (Output Layer)<br/>📢 Sai số rất rõ ràng<br/>Gradient = 1.0"]
    L50["Tầng Giữa (Hidden Layer 50)<br/>🔉 Tín hiệu yếu dần<br/>Gradient = 0.001"]
    L1["Tầng Đầu (Hidden Layer 1)<br/>🔇 Tín hiệu tắt ngấm (Vanished!)<br/>Gradient ≈ 0.00000001<br/>👉 Trọng số các tầng đầu đóng băng!"]

    Out ==>|"Backpropagation qua hàm Sigmoid"| L50 ==>|"Nhân liên tiếp đạo hàm ≤ 0.25"| L1
```

### 2.2. Bảng Tổng hợp Giải pháp Khắc phục Vanishing vs. Exploding Gradients (Hay hỏi thi!)
| Vấn đề Đạo hàm | Giải pháp Kỹ thuật Khắc phục Triệt để | Cơ chế Toán học |
| :--- | :--- | :--- |
| **1. Vanishing Gradients (Đạo hàm tiến về $0$)** | • **Đổi hàm kích hoạt sang họ `ReLU` (`ReLU`, `Leaky ReLU`, `GELU`, `SwiGLU`)**.<br/>• **Sử dụng Kết nối tắt: `Skip Connections / Residual Connections` ($y = F(x) + x$)**.<br/>• Dùng cổng nhớ LSTM/GRU hoặc đổi hẳn sang **Transformer**. | • Đạo hàm của `ReLU` với mọi số dương luôn bằng đúng hằng số **$1$** ($1 \times 1 \times \dots \times 1 = 1$), không bị suy hao!<br/>• Đường nối tắt $+ x$ tạo ra đạo hàm bằng $1$ truyền thẳng từ tầng cuối về tầng đầu như đường cao tốc không trạm thu phí. |
| **2. Exploding Gradients (Đạo hàm vọt lên $\infty$ / `NaN`)** | • **Kỹ thuật Cắt ngưỡng Đạo hàm: `Gradient Clipping`**.<br/>• **Chuẩn hóa Tầng: `Layer Normalization (LayerNorm)` / `BatchNorm`**.<br/>• Khởi tạo trọng số chuẩn (**Xavier / He Initialization**) & Giảm Learning Rate / thêm **Weight Decay**. | • **Gradient Clipping:** Nếu độ dài vector đạo hàm $\|\nabla L\| > \text{threshold}$ (ví dụ $1.0$), tự động thu nhỏ vector đạo hàm về đúng bằng $1.0$ trước khi cập nhật.<br/>• **LayerNorm:** Giữ các giá trị kích hoạt luôn nằm gọn quanh trung bình $0$, phương sai $1$. |

---

### 2.3. Bảng So sánh Toàn diện Các Hàm Kích hoạt (Activation Functions) trong Deep Learning & LLM
Trong đề thi NCA-GENL, bạn cần phân biệt rõ khi nào dùng hàm kích hoạt nào:

| Hàm kích hoạt | Công thức & Đồ thị | Miền giá trị đầu ra | Ưu điểm, Nhược điểm & Vị trí Sử dụng Chuẩn |
| :--- | :--- | :---: | :--- |
| **1. ReLU (Rectified Linear Unit)** | $$f(x) = \max(0, x)$$ *(Nếu $x < 0 \to 0$; nếu $x > 0 \to x$)* | $[0, +\infty)$ | • **Ưu:** Tính toán siêu nhanh trên GPU (chỉ là phép so sánh), **chống Vanishing Gradient tuyệt vời** cho miền dương (đạo hàm = $1$).<br/>• **Nhược:** Hiện tượng *"Dying ReLU"* (nếu nơ-ron rơi vào vùng âm liên tục thì đạo hàm = $0$).<br/>• **Vị trí:** Mặc định cho **các Tầng ẩn (Hidden Layers)** của CNN và MLP. |
| **2. Leaky ReLU / GELU / SwiGLU** | • Leaky ReLU: $\max(0.01x, x)$<br/>• **GELU / SwiGLU**: Biến thể mượt của ReLU | $(-\infty, +\infty)$ | • Khắc phục hiện tượng *Dying ReLU* bằng cách cho phép một lượng nhỏ đạo hàm ở miền âm.<br/>• **GELU** và **SwiGLU** là **hàm kích hoạt chuẩn bên trong khối FFN của mọi LLM hiện đại** (GPT-4, BERT, LLaMA-3, Mistral)! |
| **3. Sigmoid (Logistic)** | $$\sigma(x) = \frac{1}{1 + e^{-x}}$$ *(Đường cong chữ S)* | $(0, 1)$ | • **Nhược:** Tính hàm mũ $e^{-x}$ chậm, đầu ra không đối xứng qua $0$, **gây Vanishing Gradient nặng nề nếu đặt ở tầng ẩn**.<br/>• **Vị trí:** Chỉ dùng ở **Tầng đầu ra (Output Layer) cho bài toán Phân loại Nhị phân (Binary Classification)** để biểu diễn xác suất Đúng/Sai từ $0$ đến $1$. |
| **4. Tanh (Hyperbolic Tangent)** | $$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$ | $(-1, 1)$ | • Đối xứng qua tâm $0$ (Zero-centered) nên tốt hơn Sigmoid, dùng trong các cổng của LSTM, nhưng vẫn bị Vanishing Gradient ở hai đầu bão hòa. |
| **5. Softmax** | $$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}}$$ | $(0, 1)$ và $\sum P_i = 1.0$ | • Biến một vector điểm số thô (**Logits**) thành một **Phân phối xác suất chuẩn** (tổng xác suất các lớp bằng $1.0$).<br/>• **Vị trí:** Thường đặt ở **Tầng đầu ra (Output Layer) của bài toán Phân loại Đa lớp (Multi-class)**, đầu ra dự đoán từ vựng của **LLM** và bên trong công thức **Self-Attention**! |

---

## 3. Kỹ thuật Chuẩn hóa Tầng (LayerNorm vs. BatchNorm) & Chống Học vẹt (Dropout)

### 3.1. Layer Normalization (LayerNorm / RMSNorm) vs. Batch Normalization (BatchNorm)
* **Động cơ của normalization:** hỗ trợ điều kiện số học và quá trình tối ưu. “Giảm internal covariate shift” là một cách giải thích lịch sử cho BatchNorm, không phải cơ chế duy nhất đã được xác lập cho mọi normalization; [nghiên cứu về tối ưu hóa của BatchNorm](https://arxiv.org/abs/1805.11604) chỉ ra vai trò của độ trơn landscape.
* **LayerNorm:** Trừ mean và chia $\sqrt{\mathrm{Var}+\epsilon}$ trên các trục feature đã cấu hình, rồi áp dụng affine học được nếu có. Bước này **không biến phân phối thành Gaussian** và không bảo đảm output cuối có mean 0/std 1 hoặc nằm trong [-3,3]. Ví dụ tính tay ở [Module 04, mục 2.3](./Module_04_Transformer_Architecture.md); [công thức PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html).
* **Phép ẩn dụ Điểm thi Đại học (School Exam Z-Score Analogy):**
  Chuẩn hóa điểm giúp thấy phép trừ mean/chia độ lệch chuẩn, nhưng không tự làm bài thi các trường có độ khó tương đương. Đây chỉ là ẩn dụ số học; trong Transformer, LayerNorm hoạt động trên features của từng mẫu/token theo cấu hình, không chuẩn hóa điểm giữa các mẫu như StandardScaler.
* **Phân biệt nhanh BatchNorm vs. LayerNorm (Hay hỏi nâng cao):**
  * **Batch Normalization (BatchNorm):** Chuẩn hóa dọc theo từng cột đặc trưng **qua tất cả các mẫu trong cùng một Mini-batch** $\to$ Phụ thuộc vào kích thước Batch Size, rất phổ biến trong **Mạng thị giác CNN (ResNet)**.
  * **Layer Normalization (LayerNorm) & RMSNorm:** Chuẩn hóa ngang theo các chiều ẩn của **từng token độc lập** mà không phụ thuộc vào Batch Size hay độ dài câu $\to$ **Tiêu chuẩn rất phổ biến cho các kiến trúc Chuỗi / NLP / Transformer / LLM**!

### 3.2. Kỹ thuật Dropout (Chống Overfitting)
* **Cơ chế hoạt động:** Trong suốt quá trình **Training (Huấn luyện)**, ở mỗi bước lặp, lớp **Dropout** sẽ **ngẫu nhiên tắt (gán giá trị bằng $0$) một tỷ lệ $p\%$ các nơ-ron** trong tầng (ví dụ `Dropout rate p = 0.1` hoặc `0.2`, tức tắt ngẫu nhiên 10–20% nơ-ron).
* **Phép ẩn dụ Đội bóng / Công ty:** Nếu trong một nhóm làm việc có 1 ngôi sao quá giỏi, các thành viên khác sẽ ỷ lại ngồi chơi. Nếu mỗi ngày quản lý ngẫu nhiên cho 20% nhân viên nghỉ phép, tất cả các nhân viên còn lại bắt buộc phải tự rèn luyện kỹ năng đa năng để gánh vác công việc!
* **Tác dụng:** Ngăn chặn hiện tượng các nơ-ron phụ thuộc đồng bộ mù quáng vào nhau (**Co-adaptation**) để học thuộc lòng nhiễu của tập Train, buộc mạng nơ-ron học các biểu diễn đặc trưng phân tán và vững chắc hơn $\to$ **Giảm thiểu Overfitting cực kỳ hiệu quả!**
* **Lưu ý quan trọng khi kiểm thử và suy luận:** **Dropout thường chỉ kích hoạt trong lúc `Training` (`model.train()`)**; khi chuyển sang chạy **Suy luận / Đánh giá `Inference / Evaluation` (`model.eval()`), cần tắt Dropout** để sử dụng toàn bộ các nơ-ron của mạng nhằm cho ra dự đoán ổn định và nhất quán (trừ trường hợp đặc biệt khi chủ đích dùng kỹ thuật *Monte Carlo Dropout* để ước lượng độ bất định).

---

## 4. Thuật toán Khuếch tán Sinh ảnh/Video: Diffusion Models, Latent Diffusion & Vision Transformer (ViT)

### 4.1. Quy trình 2 Pha đối nghịch nhau của Diffusion Models (Cần nhớ rõ!):
**Diffusion Models (Mô hình Khuếch tán)** là kiến trúc cốt lõi đứng đằng sau các hệ thống tạo sinh hình ảnh, nghệ thuật và video như **Stable Diffusion, Midjourney, DALL-E 3, OpenAI Sora, NVIDIA Edify / Cosmos**.

```mermaid
flowchart TD
    subgraph P1["PHA 1: FORWARD DIFFUSION (Khuếch tán Xuôi - Diễn ra trong lúc HUẤN LUYỆN)"]
        direction LR
        Img0["🐱 Bức ảnh gốc sắc nét x₀<br/>(Step t = 0)"]
        Img1["🌫️ Ảnh hơi mờ nhiễu x₅₀<br/>(Step t = 50)"]
        ImgT["📺 Màn hình nhiễu hạt 100% x_T<br/>(Pure Gaussian Noise - Step t = 1000)"]
        
        Img0 ==>|"Cộng dần nhiễu Gaussian nhỏ q(x_t | x_{t-1})"| Img1 ==>|"Phá hủy cấu trúc ảnh"| ImgT
    end

    subgraph P2["PHA 2: REVERSE DIFFUSION (Khuếch tán Ngược - Diễn ra trong lúc SUY LUẬN / TẠO ẢNH)"]
        direction LR
        Noise["📺 Khung hình nhiễu ngẫu nhiên x_T<br/>+ Text Prompt: 'Một chú mèo đội mũ phi hành gia'"]
        Denoise["🎨 Mạng nơ-ron (U-Net / DiT) dự đoán lượng nhiễu ε_θ<br/>và trừ bỏ từng lớp nhiễu nhỏ qua từng bước"]
        NewImg["🚀🐱 Bức ảnh mới nguyên bản x₀,<br/>Chất lượng/độ bám prompt cần đánh giá"]
        
        Noise ==>|"Khử nhiễu có định hướng (Guided Denoising)"| Denoise ==>|"Hoàn tất sau 20-50 bước"| NewImg
    end
```

1. **Forward Diffusion Process (Khuếch tán xuôi – Pha Huấn luyện):** Bắt đầu từ một bức ảnh thật sắc nét ($x_0$), hệ thống **cộng thêm từng lượng nhỏ nhiễu chuẩn Gaussian (Gaussian Noise)** qua $T$ bước thời gian liên tiếp (ví dụ $T = 1000$) cho đến khi bức ảnh gốc bị phá hủy hoàn toàn, trở thành một màn hình tivi mất sóng nhiễu hạt trắng xóa ($x_T \sim \mathcal{N}(0, \mathbf{I})$).
2. **Reverse Diffusion Process (Khuếch tán ngược / Denoising – Pha Suy luận tạo ảnh mới):** Bắt đầu từ một khung hình nhiễu ngẫu nhiên hoàn toàn ($x_T$), dưới sự dẫn dắt của câu lệnh **Text Prompt** (thông qua cơ chế Cross-Attention), mạng nơ-ron ước lượng thành phần nhiễu/đại lượng mục tiêu tùy model ở mỗi bước và **bóc tách/khử bỏ từng lớp nhiễu nhỏ** lặp đi lặp lại ($x_T \to x_{T-1} \to \dots \to x_0$) cho đến khi lộ ra một bức ảnh được sinh theo conditioning; vẫn có thể sai chi tiết, thiếu đa dạng hoặc gần dữ liệu train.

### 4.2. Giải phẫu Kiến trúc Latent Diffusion Models (Stable Diffusion) & Tham số CFG Scale
Nếu chạy quá trình khử nhiễu 50 bước trực tiếp trên ma trận điểm ảnh phân giải cao $1024 \times 1024 \times 3$ (**Pixel Space**), khối lượng tính toán sẽ cực kỳ khổng lồ và chậm chạp. **Latent Diffusion Model (LDM)** giải quyết bài toán này bằng sự phối hợp của **3 thành phần cốt lõi**:

```mermaid
flowchart LR
    Prompt["Text Prompt:<br/>'A cyberpunk city in the rain'"]
    CLIP["1. Text Encoder (CLIP / T5)<br/>Chuyển Prompt thành<br/>Text Conditioning Vectors"]
    
    LatentNoise["Nhiễu ngẫu nhiên nhỏ gọn<br/>trong Không gian Tiềm ẩn<br/>(Ví dụ latent 128 × 128 × 4 cho ảnh 1024²)"]
    UNet["2. Denoising Network (U-Net / DiT)<br/>Khử nhiễu lặp 20-50 bước trong Latent Space<br/>(Nhận hướng dẫn từ CLIP qua Cross-Attention)"]
    CleanLatent["Biểu diễn Latent sạch<br/>đã khử hết nhiễu"]
    
    VAE["3. VAE Decoder<br/>(Variational Autoencoder)<br/>Giải nén từ Latent Space (ví dụ 128×128×4)<br/>ra Pixel Space phân giải cao!"]
    FinalImg["🖼️ Bức ảnh 1024 × 1024<br/>hoàn chỉnh!"]

    Prompt --> CLIP -->|"Cross-Attention (CFG Scale)"| UNet
    LatentNoise --> UNet --> CleanLatent --> VAE --> FinalImg
```

1. **VAE (Variational Autoencoder):** Bộ **VAE Encoder** nén bức ảnh từ không gian điểm ảnh lớn (Pixel Space) xuống một **Không gian tiềm ẩn (Latent Space)** nhỏ gọn hơn 48 lần (có thể mất thông tin, tùy cấu hình VAE) để huấn luyện; và sau khi khử nhiễu xong, **VAE Decoder** phóng đại ngược vector Latent đó ra bức ảnh độ phân giải cao hoàn chỉnh.
2. **U-Net hoặc DiT (Diffusion Transformer):** Trái tim thực hiện việc dự đoán và khử nhiễu từng bước ngay bên trong không gian Latent nhỏ gọn. *(Các mô hình thế hệ mới nhất như **Sora, Flux, Stable Diffusion 3** thay thế mạng tích chập U-Net bằng kiến trúc **DiT - Diffusion Transformer** để mở rộng quy mô tốt hơn).*
3. **CLIP (Contrastive Language-Image Pre-training - Bộ mã hóa văn bản):** Mô hình đa phương thức (do OpenAI giới thiệu) được huấn luyện trên 400 triệu cặp `(Ảnh, Chú thích)` để căn chỉnh văn bản và hình ảnh vào cùng một không gian vector. Trong Diffusion, **CLIP Text Encoder** biến câu Prompt của người dùng thành vector ngữ nghĩa rồi tiêm vào mạng U-Net/DiT qua tầng **Cross-Attention** để dẫn đường cho việc khử nhiễu.
   * **Tham số `CFG Scale` (Classifier-Free Guidance Scale):** Điều chỉnh mức độ mô hình "nghe lời" câu lệnh Text Prompt:
     * *CFG thấp ($1 - 3$):* Mô hình tự do sáng tạo nhưng dễ bỏ sót chi tiết trong Prompt.
     * *CFG khoảng $7-9$:* Một dải từng dùng trong một số pipeline Stable Diffusion; không phải mặc định tối ưu cho mọi model/scheduler.
     * *CFG cao:* Có thể gây artifacts hoặc giảm đa dạng; ngưỡng cụ thể phụ thuộc pipeline.
4. **Vision Transformer (ViT):** Cách áp dụng trực tiếp kiến trúc Transformer vào Thị giác máy tính — cắt bức ảnh thành một lưới các **ô vuông nhỏ cố định (Image Patches, ví dụ $16 \times 16$ pixels)**, trải phẳng mỗi ô vuông thành một vector rồi coi mỗi ô vuông đó giống hệt như **1 Token từ vựng** đưa vào Transformer Encoder!

---

### 4.3. Tính một phép convolution và hiểu latent image

![Kernel 2×2 trượt trên ma trận 3×3 tạo feature map 2×2](../../assets/images/convolution-worked.svg)

[Xem hình ở kích thước gốc](../../assets/images/convolution-worked.svg)

Input $X=\left[\begin{smallmatrix}1&2&3\\4&5&6\\7&8&9\end{smallmatrix}\right]$, kernel $K=\left[\begin{smallmatrix}1&0\\0&1\end{smallmatrix}\right]$, stride 1, padding 0, bias 0 → output $\left[\begin{smallmatrix}6&8\\12&14\end{smallmatrix}\right]$. Ô đầu là $1(1)+2(0)+4(0)+5(1)=6$. Đây là **cross-correlation** theo cách gọi convolution thông dụng của thư viện DL (không lật kernel). Max pooling 2×2 trên output này cho giá trị 14.

**Latent không phải ảnh thu nhỏ giữ nguyên mọi chi tiết.** Với VAE có spatial factor 8 và 4 latent channels, ảnh 512×512×3 có latent 64×64×4; ảnh 1024×1024×3 có latent 128×128×4. Đây là cấu hình minh họa, không đúng cho mọi VAE.

Tỷ lệ số phần tử ở ví dụ là $512^2(3)/(64^2(4))=48$; khác tỷ lệ giảm mỗi chiều là 8. Nén có thể làm mất thông tin. Số bước denoising và guidance scale phù hợp phụ thuộc model/scheduler; không có một dải CFG đẹp nhất cho mọi pipeline.

*Nguồn:* [PyTorch — Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [Diffusers — Stable Diffusion](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/text2img).

---

## 5. Các Tác vụ NLP Cốt lõi (NER, Summarization), Phương pháp RAD & Hệ sinh thái Hugging Face

### 5.1. Named Entity Recognition (NER - Nhận diện Thực thể Định danh) & Các Tác vụ NLP
* **NER là gì?** Là kỹ thuật NLP tự động quét qua văn bản phi cấu trúc để xác định ranh giới và phân loại các từ/cụm từ quan trọng vào các nhóm **Thực thể định danh có cấu trúc (Predefined Categories)**: **Tên người (`PER`), Tổ chức/Công ty (`ORG`), Địa điểm (`LOC`), Ngày giờ (`DATE/TIME`), Tiền tệ (`MONEY`), Mã bệnh/Thuốc (`MEDICAL`)**.

```mermaid
flowchart LR
    RawText["Câu nói tự nhiên (Unstructured Text):<br/>'Hãy lên lịch họp với Alex tại Favorite Cafe vào 5 giờ chiều ngày 22/10/2026'"]
    
    NER_Model["NER / token classification<br/>Tìm span người, nơi, thời gian"]
    
    JSON_Out["Entity spans minh họa:<br/>Alex: PERSON<br/>Favorite Cafe: LOCATION<br/>5 giờ chiều: TIME<br/>22/10/2026: DATE<br/>Nhãn thực tế tùy model/dataset"]

    RawText ==> NER_Model ==> JSON_Out
```

**NER chưa phải workflow đặt lịch:** nhận ra `Alex` khác với suy ra intent `schedule_meeting`, chuẩn hóa `5 giờ chiều` thành `17:00` theo timezone, hoặc có quyền tạo event. Các bước intent detection, entity linking/date normalization và gọi công cụ phải được thiết kế riêng. [Nguồn: Hugging Face — token classification](https://huggingface.co/docs/transformers/tasks/token_classification).

* **Phân biệt 2 phương pháp Tóm tắt văn bản (Text Summarization - Hay hỏi trong đề thi):**
  1. **Extractive Summarization (Tóm tắt Trích xuất):** Giống như dùng bút dạ quang **gạch chân và trích nguyên văn các câu quan trọng nhất** có sẵn trong bài viết gốc ghép lại (không tự viết thêm từ mới; thường dùng các mô hình Encoder như BERT).
  2. **Abstractive Summarization (Tóm tắt Trừu tượng / Diễn giải):** Giống như con người đọc hiểu toàn bộ văn bản rồi **tự dùng ngôn từ mới của mình để viết lại bản tóm tắt ngắn gọn, mượt mà** (sử dụng các mô hình **Encoder-Decoder như T5, BART** hoặc **Decoder-only LLM**).

---

### 5.2. Phương pháp Phát triển Phần mềm RAD & Hệ sinh thái Thư viện Hugging Face
1. **RAD (Rapid Application Development - Phát triển Ứng dụng Nhanh):**
   * Là phương pháp luận kỹ thuật phần mềm (Software Engineering Methodology) ưu tiên việc **xây dựng nhanh nguyên mẫu hoạt động được (Rapid Prototyping)**, phát hành thử nghiệm sớm và **lặp đi lặp lại liên tục dựa trên phản hồi trực tiếp của người dùng (Iterative User Feedback)** thay vì mất hàng tháng trời viết tài liệu thiết kế cứng nhắc từ đầu (như mô hình Thác nước - Waterfall).
   * *Tại sao RAD cực kỳ quan trọng trong đề thi NCA-GENL?* Vì các dự án Generative AI mang tính thực nghiệm rất cao (không biết trước Prompt nào hay mô hình nào sẽ hiệu quả nhất trên dữ liệu thật), nên áp dụng **RAD** (kết hợp các công cụ dựng UI nhanh như *Gradio, Streamlit* và microservice *NVIDIA NIM*) giúp đội ngũ AI kiểm chứng ý tưởng (PoC) chỉ trong vài ngày!
2. **Hệ sinh thái Thư viện `Hugging Face` (Tiêu chuẩn công nghiệp cho Developer AI):**
   * **`transformers`:** Thư viện Python cốt lõi cung cấp API thống nhất (`AutoTokenizer`, `AutoModelForCausalLM`, `pipeline`) để tải và chạy hàng trăm nghìn mô hình Pre-trained (NLP, Vision, Audio, Multimodal), tương thích mượt mà với cả **PyTorch** và **TensorFlow**.
   * **`datasets`:** Thư viện tải và xử lý các tập dữ liệu lớn siêu tốc dựa trên định dạng bộ nhớ Apache Arrow (Memory-mapping không làm tràn RAM).
   * **`tokenizers`:** Thư viện thực thi Subword Tokenization (BPE, WordPiece) được viết bằng ngôn ngữ **Rust** siêu nhanh.
   * **`peft` & `trl`:** Thư viện chuẩn để gắn LoRA/QLoRA (`peft`) và huấn luyện SFT / DPO / RLHF (`trl` - Transformer Reinforcement Learning).
   * **`safetensors`:** Định dạng lưu trữ trọng số mô hình mới an toàn và nạp nhanh (Zero-copy), thay thế cho định dạng `.bin` / `pickle` cũ của Python vốn tiềm ẩn nguy cơ bị chèn mã độc thực thi tự động (**Arbitrary Code Execution**).

### Minh họa Code Python sử dụng `Hugging Face transformers` trong 5 dòng code:
```python
from transformers import pipeline

# 1. Tác vụ Phân tích cảm xúc (Tự động tải mô hình Encoder-only như DistilBERT)
classifier = pipeline("sentiment-analysis")
print(classifier("NVIDIA TensorRT-LLM speeds up inference dramatically!"))
# Kết quả: [{'label': 'POSITIVE', 'score': 0.9998}]

# 2. Tác vụ Trích xuất thực thể định danh (NER)
ner_tagger = pipeline("ner", grouped_entities=True)
print(ner_tagger("Jensen Huang founded NVIDIA in Santa Clara."))
# Kết quả: [{'entity_group': 'PER', 'word': 'Jensen Huang'}, {'entity_group': 'ORG', 'word': 'NVIDIA'}, {'entity_group': 'LOC', 'word': 'Santa Clara'}]
```

---

## 5.3. Gradient, activation và mô hình chuỗi: minh họa nền tảng

![Đồ thị minh họa sigmoid, tanh, ReLU và SiLU cùng vùng bão hòa](../../assets/images/activation-functions.svg)

[Xem hình ở kích thước gốc](../../assets/images/activation-functions.svg)

*Đồ thị các hàm toán học, không phải kết quả benchmark. GELU có dạng gần SiLU nhưng không đồng nhất.*

### Một bước gradient tính bằng tay

Mô hình $\hat y=wx$, một mẫu $x=2,y=4$, loss $L=(wx-y)^2$, khởi tạo $w=1$:

- Forward: $\hat y=2$, loss = 4.
- Backprop: $\partial L/\partial w=2(wx-y)x=-8$.
- SGD với $\eta=0.1$: $w_{\text{new}}=1-0.1(-8)=1.8$.
- Forward lại: $\hat y=3.6$, loss = 0.16.

Công thức $w-\eta\nabla L$ trên là SGD đơn giản; **AdamW còn có moment, chuẩn hóa và weight decay tách rời**.

**Vì sao gradient biến mất?** Nếu 10 tầng mỗi tầng nhân hệ số đạo hàm 0.1 thì tích = $10^{-10}$. Ngược lại, mỗi tầng nhân 2 thì tích = $2^{10}=1024$. Đây là minh họa chain rule vô hướng; mạng thực dùng tích Jacobian. Residual connections cung cấp đường truyền gradient bổ sung, không bảo đảm giải quyết mọi bất ổn.

| Thành phần | Công thức / cách hiểu | Cần nhớ |
| :--- | :--- | :--- |
| Sigmoid | $1/(1+e^{-x})$ | Output (0,1), gradient nhỏ ở hai đầu |
| Tanh | $\tanh(x)$ | Output (-1,1), cũng bão hòa |
| ReLU | $\max(0,x)$ | Gradient 0 phía âm, có thể gặp dead neurons |
| SiLU / Swish | $x\sigma(x)$ | Trơn; khác với cả ReLU và GELU |
| GELU | $x\Phi(x)$ | $\Phi$ là CDF chuẩn; thường dùng trong Transformer |
| SwiGLU | $\mathrm{SiLU}(xW_g)\odot(xW_u)$ rồi chiếu đầu ra | Khối gated feed-forward, không chỉ là tên khác của SiLU |
| BCE | Loss cho nhị phân/multilabel theo giả định độc lập | Dùng BCEWithLogitsLoss trực tiếp với logits nếu API yêu cầu |
| Multiclass CE | Loss cho một nhãn trong C lớp | CrossEntropyLoss của PyTorch nhận logits; không softmax trước |

**Normalization:** BatchNorm tính thống kê theo batch và các trục không phải channel (tùy dạng input); LayerNorm theo các trục feature đã khai báo của từng mẫu/token; RMSNorm chuẩn hóa theo RMS, thường không trừ mean như LayerNorm. Không xem đây là phép chuẩn hóa dataset thay StandardScaler.

### CNN, RNN, LSTM, GRU qua tác vụ

| Kiến trúc | Cách xử lý | Ví dụ dễ nhớ |
| :--- | :--- | :--- |
| CNN | Kernel chia sẻ trọng số quét vùng cục bộ → feature maps | Kernel nhận cạnh ở nhiều vị trí ảnh |
| Pooling | Tổng hợp max/average trong vùng | Giảm kích thước không gian; có thể mất chi tiết |
| RNN | Cập nhật hidden state tuần tự theo thời gian | Đọc từng từ và giữ “ghi chú” trạng thái |
| LSTM | Cổng điều khiển cùng cell state | Giữ/bỏ thông tin lâu hơn RNN đơn giản |
| GRU | Cổng update/reset với cấu trúc gọn hơn LSTM | Một lựa chọn mô hình chuỗi khác |
| Transformer | Attention giữa các vị trí | Huấn luyện theo chuỗi có thể song song; autoregressive decode vẫn tuần tự |

**Ví dụ CNN:** ảnh đơn kênh 5×5, kernel 3×3, stride 1, padding 0 → một feature map 3×3. Hai output filters tạo 2 feature maps; không có nghĩa ảnh đầu vào có hai channel.

**Tự kiểm tra:** backprop có trực tiếp cập nhật weight không? **Không:** nó tính gradient; optimizer dùng gradient để cập nhật.

Nguồn đối chiếu 2026-12-07: [PyTorch — autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html), [torch.nn — activations, losses, normalization và CNN/RNN](https://docs.pytorch.org/docs/stable/nn.html), [AdamW](https://arxiv.org/abs/1711.05101).

---

## 6. Bẫy đề thi NCA-GENL & Câu hỏi Thực chiến (Exam Traps & Mini Quiz)

> [!WARNING]
> **Các bẫy kinh điển trong đề thi Module 10:**
> 1. **Bẫy ReLU vs. Sigmoid vs. Softmax:**
>    * Dùng ở **Hidden Layers** để tính toán nhanh và **chống Vanishing Gradients** $\to$ **ReLU** (hoặc **GELU / SwiGLU**).
>    * Ép đầu ra về khoảng **$(0, 1)$** và dùng ở **Output Layer cho phân loại nhị phân** $\to$ **Sigmoid**.
>    * Chuyển vector điểm số Logits thành **phân phối xác suất có tổng bằng $1.0$** ở Output Layer của LLM hoặc trong Self-Attention $\to$ **Softmax**.
> 2. **Bẫy Diffusion:** Pha nào **thêm nhiễu Gaussian (adds noise)** vào ảnh gốc trong lúc huấn luyện? $\to$ **Forward Diffusion**. Pha nào **khử nhiễu từng bước (removes noise / denoising)** từ màn hình nhiễu ngẫu nhiên để tạo ra bức ảnh mới lúc suy luận? $\to$ **Reverse Diffusion**.
> 3. **Bẫy LayerNorm vs. Dropout:** Chuẩn hóa đầu ra của mỗi tầng về trung bình $0$, độ lệch chuẩn $1$ để giữ ổn định huấn luyện Transformer $\to$ **Layer Normalization**. Tắt ngẫu nhiên một tỷ lệ nơ-ron trong lúc train để chống Overfitting $\to$ **Dropout** (và nhớ tắt Dropout khi chạy Inference!).
> 4. **Bẫy Loss Function vs. Backpropagation vs. Optimizer:** Đo độ lệch sai số $\to$ **Loss Function**. Truyền ngược sai số tính đạo hàm Gradient $\to$ **Backpropagation**. Dùng Gradient cập nhật trọng số $\to$ **Optimizer (Adam/AdamW/SGD)**.

### Câu hỏi tự kiểm tra (Mini Quiz):
1. **Câu 1:** Tại sao các mạng nơ-ron sâu hiện đại ưu tiên sử dụng hàm kích hoạt **ReLU (hoặc GELU)** ở các tầng ẩn thay vì hàm **Sigmoid**?
   * *Đáp án:* Vì ReLU tính toán cực kỳ nhanh và giữ đạo hàm bằng hằng số $1$ cho các giá trị dương, giúp **ngăn chặn hiện tượng triệt tiêu đạo hàm (Vanishing Gradients)** khi lan truyền ngược qua nhiều tầng sâu (trong khi Sigmoid có đạo hàm tối đa chỉ $0.25$ khiến tín hiệu đạo hàm bị nhân nhỏ dần về $0$).
2. **Câu 2:** Phương pháp phát triển phần mềm nào ưu tiên việc dựng nhanh nguyên mẫu (rapid prototyping) và thu thập phản hồi của người dùng lặp đi lặp lại liên tục, rất phù hợp cho giai đoạn thử nghiệm các ứng dụng Generative AI?
   * *Đáp án:* **RAD (Rapid Application Development)**.
3. **Câu 3:** Trong kiến trúc **Latent Diffusion Model (như Stable Diffusion)**, thành phần nào chịu trách nhiệm nén bức ảnh từ không gian điểm ảnh lớn (Pixel Space) xuống không gian tiềm ẩn nhỏ gọn (Latent Space) và giải mã ngược lại thành bức ảnh hoàn chỉnh sau khi đã khử nhiễu?
   * *Đáp án:* **VAE (Variational Autoencoder)**.
4. **Câu 4:** Một kỹ sư đang xây dựng hệ thống tự động đọc hàng nghìn hợp đồng thương mại để bóc tách chính xác Tên công ty, Tên người đại diện, Địa chỉ trụ sở và Ngày ký kết vào bảng cơ sở dữ liệu. Đây là bài toán NLP gì?
   * *Đáp án:* **NER (Named Entity Recognition - Nhận diện thực thể định danh)**.
5. **Câu 5:** Trong quá trình huấn luyện mạng Transformer sâu, ngoài việc sử dụng hàm kích hoạt phù hợp, thành phần kiến trúc nào tạo ra một "đường nối tắt" cộng trực tiếp đầu vào $x$ vào đầu ra của tầng con ($x + \text{SubLayer}(x)$) để giúp đạo hàm truyền thẳng về các tầng đầu mà không bị suy giảm?
   * *Đáp án:* **Skip Connections / Residual Connections (Kết nối tắt / Kết nối dư)**.
6. **Câu 6:** Khi chuyển một mô hình mạng nơ-ron từ chế độ Huấn luyện (`Training`) sang chế độ Suy luận thực tế (`Inference / Evaluation`), lớp **Dropout** phải được xử lý như thế nào?
   * *Đáp án:* Lớp **Dropout phải được vô hiệu hóa (tắt đi)** để toàn bộ 100% các nơ-ron trong mạng đều tham gia tính toán, đảm bảo kết quả dự đoán đạt độ chính xác cao nhất và nhất quán.
