# Module 4: Transformer Architecture (Kiến trúc Transformer Chuyên sâu)

> [!IMPORTANT]
> **Trọng tâm ôn thi NCA-GENL ở Module 4 (repo không gán tỷ trọng thi riêng cho chương):**
> Thuộc lòng bài báo lịch sử **"Attention Is All You Need" (2017)**; nắm chắc **6 bước trong Pipeline xử lý đầu-cuối của Transformer** và giải phẫu bên trong 1 khối Transformer (**LayerNorm, Residual Connections, FFN/MLP**); hiểu sâu lý do dùng **Subword Tokenization (BPE, WordPiece, SentencePiece)**, **Positional Encoding (Sinusoidal & RoPE)**, bản chất toán học của **Self-Attention ($Q, K, V$), Masked Causal Attention, Cross-Attention** và sự tiến hóa **MHA $\to$ MQA $\to$ GQA + KV Cache + FlashAttention**; nắm rõ **các chiến lược và tham số điều khiển sinh văn bản (Greedy, Beam Search, Temperature, Top-K, Top-P)**; và đặc biệt là bảng phân loại **3 biến thể kiến trúc (Encoder-only vs. Decoder-only vs. Encoder-Decoder)** cùng kiến trúc **MoE (Mixture of Experts)**.

---

## 1. Nguồn gốc lịch sử và Tầm ảnh hưởng

* **Tháng 6 năm 2017:** Nhóm 8 nhà nghiên cứu tại Google Brain và Google Research (Ashish Vaswani et al.) công bố bài báo khoa học kinh điển mang tên **"Attention Is All You Need"** tại hội nghị NeurIPS.
* **Ý nghĩa của tên bài báo:** Trước năm 2017, giới AI mặc định rằng để dịch máy hay xử lý chuỗi ngôn ngữ, bắt buộc phải dùng mạng hồi quy (**RNN / LSTM / GRU**) hoặc mạng tích chập (CNN) làm khung xương chính, còn cơ chế Attention (như Bahdanau/Luong Attention) chỉ là linh kiện phụ trợ gắn thêm vào RNN. Bài báo này đưa ra tuyên bố táo bạo: *Hãy vứt bỏ hoàn toàn cấu trúc tuần tự của RNN đi, chỉ cần cơ chế Self-Attention là đủ để xây dựng một mô hình ngôn ngữ vừa nhanh hơn gấp chục lần trên GPU vừa thông minh hơn vượt trội!*
* **Tầm ảnh hưởng:** Khai sinh ra kiến trúc **Transformer** (chính là chữ **T** trong **GPT** - *Generative Pre-trained Transformer* và **BERT** - *Bidirectional Encoder Representations from Transformers*), trở thành động cơ cốt lõi đằng sau toàn bộ cuộc cách mạng Generative AI ngày nay (từ ngôn ngữ, lập trình, sinh học phân tử đến cả thị giác máy tính **ViT** và video **DiT**).

---

## 2. Quy trình xử lý đầu-cuối của Transformer (End-to-End Pipeline) & Giải phẫu Khối Transformer

### 2.1. Hành trình 6 bước của một Prompt đi qua Transformer
Hãy theo dõi hành trình của một câu đố ngôn ngữ từ lúc người dùng gõ vào bàn phím cho đến khi mô hình sinh ra câu trả lời:
**Input Prompt:** `"A puppy is to dog as kitten is to..."`

```mermaid
flowchart TD
    Input["Chuỗi văn bản thô (Raw Text Input)<br/>'A puppy is to dog as kitten is to'"]
    
    S1["Bước 1: Tokenization (Mã hóa phân đoạn)<br/>Cắt văn bản thành các mảnh Tokens (từ hoặc subword)<br/>['A', ' puppy', ' is', ' to', ' dog', ' as', ' kitten', ' is', ' to']"]
    
    S2["Bước 2: Encoding (Ánh xạ sang Token IDs)<br/>Mảng ID giả định để minh họa, không thuộc tokenizer cụ thể<br/>[101, 2166, 2003, 2000, 2670, 2004, 8392, 2003, 2000]"]
    
    S3["Bước 3: Token Embedding + Positional Encoding<br/>Biến mỗi ID thành Vector số thực dày đặc (VD: d_model = 4096 chiều)<br/>Sinusoidal có thể cộng vào input; RoPE xoay Q/K trong attention"]
    
    S4["Bước 4: N × Transformer Blocks (Self-Attention Q,K,V + FFN + Residual + LayerNorm)<br/>Tính toán ma trận liên kết ngữ cảnh đa tầng:<br/>'kitten' liên kết ngữ nghĩa chặt chẽ với 'puppy' (con non) và 'dog' (loài vật)"]
    
    S5["Bước 5: Decoding & Prediction (Linear LM Head -> Logits -> Softmax)<br/>Tính phân phối xác suất cho toàn bộ từ điển (áp dụng Temperature / Top-K / Top-P):<br/>P('cat') = 0.78 | P('feline') = 0.12 | P('pet') = 0.04"]
    
    S6["Bước 6: Output Generation (Sampling & Detokenization)<br/>Lấy mẫu chọn Token ID thắng cuộc và giải mã ngược thành chữ:<br/>👉 'cat' (Sau đó nối 'cat' vào chuỗi đầu vào nếu cần sinh tiếp token sau)"]

    Input --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

### 2.2. Giải phẫu bên trong 1 Khối Transformer Tiêu chuẩn (Inside a Transformer Block)
Một mô hình như LLaMA-3 8B xếp chồng $N = 32$ khối Transformer giống hệt nhau (LLaMA-3 70B xếp chồng $80$ khối). Bên trong **mỗi khối (1 Layer)** gồm **2 tầng con (Sub-layers)** cực kỳ quan trọng mà đề thi thường hỏi:

```mermaid
flowchart LR
    In["Vector Đầu vào của Tầng l<br/>(X)"]
    
    LN1["1. LayerNorm / RMSNorm<br/>(Theo feature; RMSNorm không trừ mean)"]
    MHA["2. Multi-Head Self-Attention<br/>(Trộn thông tin NGỮ CẢNH giữa các Token với nhau)"]
    Add1(("Cộng (+) <br/>Residual / Skip Connection"))
    
    LN2["3. LayerNorm / RMSNorm"]
    FFN["4. Feed-Forward Network (FFN / MLP)<br/>(Mạng 2-3 lớp Linear + GELU/SwiGLU xử lý ĐỘC LẬP từng Token:<br/>Ví dụ d -> d_ff -> d; kích thước và gating tùy model)"]
    Add2(("Cộng (+) <br/>Residual / Skip Connection"))
    
    Out["Vector Đầu ra truyền lên Tầng l+1<br/>(X_next)"]

    In --> LN1 --> MHA --> Add1
    In -.->|"Đường nối tắt (Skip Connection: x + Attention(x))<br/>Chống Vanishing Gradients!"| Add1
    
    Add1 --> LN2 --> FFN --> Add2
    Add1 -.->|"Đường nối tắt (Skip Connection: h + FFN(h))"| Add2
    Add2 --> Out
```

> [!TIP]
> **Góc nhìn Kiến trúc cho Developer:**
> * **Khối Self-Attention:** Đóng vai trò là **"Bộ phận Giao tiếp (Communication)"** — giúp các token khác nhau trong câu nhìn thấy nhau và trao đổi thông tin ngữ cảnh.
> * **Khối Feed-Forward Network (FFN / Position-wise MLP):** Đóng vai trò là **bộ biến đổi phi tuyến theo vị trí (position-wise computation)** — sau khi mỗi token đã thu thập xong ngữ cảnh từ Attention, nó đi qua mạng FFN (tỷ lệ tham số tùy kiến trúc) để biến đổi biểu diễn. Không nên hiểu tri thức chỉ nằm trong FFN hoặc mỗi neuron tương ứng một sự kiện.

---

### 2.3. Theo dõi shape và kiểm tra normalization bằng số

Ví dụ giả định vocabulary 4 token, embedding dimension 2:

| ID | Token minh họa | Hàng embedding |
| :--- | :--- | :--- |
| 0 | BOS | [0.0, 0.0] |
| 1 | Tôi | [1.0, 0.0] |
| 2 | thích | [0.0, 1.0] |
| 3 | AI | [0.5, 0.5] |

Input IDs `[1,2]` → embedding shape (2,2). Attention/FFN biến đổi các vector này, LM head đưa mỗi vị trí về 4 logits (mỗi logit ứng với một token vocabulary). ID không phải tọa độ ngữ nghĩa; các vector trong bảng tự đặt để dễ đọc.

**Attention vs FFN:** attention trộn thông tin **giữa token** trong mask cho phép; position-wise FFN dùng cùng bộ trọng số để biến đổi **từng vector token**. “Độc lập theo vị trí” không có nghĩa mất ngữ cảnh: vector đã mang ngữ cảnh sau attention.

**LayerNorm vs RMSNorm, bỏ qua epsilon và affine để tính tay:** với $x=[1,3]$:

- LayerNorm: mean = 2, variance = 1 → $(x-2)/1=[-1,1]$.
- RMSNorm: RMS $=\sqrt{(1^2+3^2)/2}=\sqrt5$ → $[0.447,1.342]$, mean **không bằng 0**.
- Khi có epsilon và scale/bias học được, đầu ra thực tế còn thay đổi. Sơ đồ 2.2 minh họa **pre-norm**; Transformer gốc dùng post-norm, không phải mọi model xếp lớp giống nhau.

*Nguồn:* [PyTorch — LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html), [RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Xem [hình train/inference tại Module 03](./Module_03_Generative_AI_and_LLM.md) để nối từ token tới next-token prediction.

---

## 3. Giải phẫu 5 Thành phần Kỹ thuật Cốt lõi của Transformer

### 3.1. Subword Tokenization (Mã hóa từ con)
Khi thiết kế bộ Tokenizer (Bước 1), tại sao các kỹ sư không cắt theo từng từ nguyên vẹn (Whole-word) hoặc cắt theo từng chữ cái đơn lẻ (Character-level)?

| Phương pháp Tokenization | Cách cắt chuỗi | Nhược điểm chí mạng |
| :--- | :--- | :--- |
| **1. Whole-word (Từ nguyên vẹn)** | Cắt theo khoảng trắng: `["unbelievable", "dogs"]` | • Từ điển phình to hàng triệu từ (do chia động từ, số nhiều, từ ghép).<br/>• Gặp từ mới, tên riêng hoặc từ gõ sai chính tả là dính lỗi **OOV (Out-of-Vocabulary)** $\to$ biến thành token mù `<UNK>`. |
| **2. Character-level (Từng chữ cái)** | Cắt từng ký tự: `['u', 'n', 'b', 'e', ...]` | • Từ điển siêu nhỏ (vài trăm ký tự), không bị OOV.<br/>• Nhưng **bản thân chữ cái `'u'` không mang ngữ nghĩa**, và chuỗi token bị kéo dài gấp 5–7 lần làm nổ tung chi phí tính toán Attention! |
| **3. Subword Tokenization (Mã hóa từ con - PHỔ BIẾN HIỆN NAY)** | Giữ nguyên từ phổ biến (`"dog"`), tách từ hiếm/phức tạp thành **Tiền tố + Gốc từ + Hậu tố** | **Điểm cân bằng hiệu quả (Sweet Spot):** Từ điển gọn nhẹ (thường 32K – 128K+ tokens), giữ được ngữ nghĩa gốc từ và **giảm đáng kể vấn đề OOV** so với word-level tokenization! |

> **Lưu ý kỹ thuật về OOV trong Subword Tokenization:** Subword tokenization thường làm giảm vấn đề OOV so với word-level tokenization. Các tokenizer có cơ chế **byte fallback** hoặc **byte-level coverage** (như Byte-level BPE trong GPT/LLaMA) có thể biểu diễn chuỗi UTF-8 bất kỳ ở mức byte; tuy nhiên khả năng bao phủ chính xác phụ thuộc vào thiết kế tokenizer (ví dụ WordPiece không có byte fallback vẫn có thể sinh `<UNK>` khi gặp ký tự lạ ngoài bảng chữ cái) và tập ký tự hỗ trợ. Do đó không nên khẳng định **mọi** subword tokenizer đều không bao giờ gặp OOV.

* **Ví dụ kinh điển về Subword Tokenization:** Ba từ `unbelievable`, `unbreakable`, `unlikeable` không cần lưu thành 3 mục từ riêng biệt mà được lắp ghép từ 5 mảnh subword có nghĩa:
  $$\text{\texttt{un}} + \{\text{\texttt{believ}}, \text{\texttt{break}}, \text{\texttt{like}}\} + \text{\texttt{able}}$$
* **Quy tắc ước lượng nhanh cho Developer:** Trong tiếng Anh, trung bình **$1\text{ token} \approx 0.75\text{ từ (words)} \approx 4\text{ ký tự}$** (tức là $100\text{ tokens} \approx 75\text{ từ}$).
* **Các thuật toán và bộ công cụ Subword Tokenization cần phân biệt:**
  1. **BPE (Byte-Pair Encoding):** Bắt đầu từ các ký tự đơn lẻ, lặp đi lặp lại việc gộp cặp ký tự xuất hiện cùng nhau nhiều nhất thành token mới (Dùng trong **GPT-2/3/4 (`tiktoken`), LLaMA-3, RoBERTa**).
  2. **WordPiece:** Tương tự BPE nhưng chọn cặp gộp dựa trên việc tối đa hóa xác suất hợp lý (Likelihood) của dữ liệu huấn luyện, đánh dấu mảnh từ con bằng ký hiệu `##` như `play`, `##ing` (Dùng trong **BERT, DistilBERT**).
  3. **SentencePiece:** Bộ công cụ xử lý văn bản thô, hỗ trợ **Unigram và BPE**; thường biểu diễn khoảng trắng bằng ký hiệu `▁`. Không đồng nhất SentencePiece với thuật toán Unigram; loại model/tokenizer cần xem cấu hình cụ thể.

---

### 3.2. Positional Encoding (Mã hóa vị trí)
* **Vấn đề kỹ thuật:** Full self-attention không có positional information hay mask phụ thuộc vị trí là **tương đương theo hoán vị (permutation equivariant)**: hoán vị các hàng input thì các hàng output hoán vị theo, $f(PX)=Pf(X)$, bỏ qua dropout ngẫu nhiên. Đây không phải invariant $f(PX)=f(X)$. Pooling đối xứng như mean có thể làm biểu diễn toàn chuỗi trở thành invariant; causal mask phá giả định full-attention này. Vì vậy không nên nói mọi vector đầu ra của hai câu sau đều giống hệt:
  * Câu 1: *"The **cat** chased the **dog**."* (Mèo đuổi chó)
  * Câu 2: *"The **dog** chased the **cat**."* (Chó đuổi mèo)
**Lưu ý:** quan hệ equivariant ở trên áp dụng cho full self-attention theo các giả định đã nêu, không phải mọi Transformer có causal mask, positional bias hoặc cách đọc output theo vị trí. [Nguồn: Set Transformer](https://arxiv.org/abs/1810.00825).

* **Giải pháp – Positional Encoding:**
  * Thông tin vị trí được đưa vào qua embedding hoặc phép tính attention tùy kiến trúc; không phải mọi phương pháp đều cộng vị trí trước tầng đầu tiên.
  * **Các phương pháp Positional Encoding chính:**
    1. **Sinusoidal Positional Encoding (Bài báo Transformer gốc 2017):** Cộng trực tiếp một vector tạo bởi các hàm lượng giác $\sin$ và $\cos$ có tần số sóng khác nhau vào Word Embedding: $\text{Input} = \text{WordEmbedding}(x) + \text{PositionalEncoding}(pos)$.
    2. **RoPE (Rotary Position Embedding):** Thay vì cộng vector vị trí, xoay từng cặp thành phần của Query ($Q$) và Key ($K$) theo vị trí, giúp dot product thể hiện quan hệ vị trí tương đối. Độ dài context sử dụng tốt còn phụ thuộc cấu hình, dữ liệu huấn luyện và kỹ thuật mở rộng; RoPE một mình không bảo đảm context dài chính xác.

---

### 3.3. Cơ chế Self-Attention (Tự chú ý) và Bộ ba Vector Query ($Q$), Key ($K$), Value ($V$)
* **Phép ẩn dụ:** Self-Attention hoạt động giống như một **chiếc bút dạ quang thần kỳ (Magical Highlighter)** rà soát toàn bộ câu văn ngay lập tức. Khi xử lý đại từ `"it"` trong hai câu kinh điển sau:
  * Câu A: *"The **animal** didn't cross the street because **it** was too **tired**."* $\to$ về nghĩa, `"it"` thường được hiểu là **animal**; đây là ví dụ giải thích quan hệ ngữ cảnh, không phải attention weights thực đo.
  * Câu B: *"The animal didn't cross the **street** because **it** was too **wide**."* $\to$ về nghĩa, `"it"` thường được hiểu là **street**. Head/layer cụ thể có thể không cho trọng số lớn nhất đúng như ẩn dụ.

#### Giải mã Toán học $Q, K, V$ theo góc nhìn Developer (Rất hay hỏi trong đề thi!):
Để tính toán sự liên kết giữa các từ, mỗi vector đầu vào $X$ của một token sẽ được nhân với 3 ma trận trọng số học được ($W_Q, W_K, W_V$) để sinh ra **3 vector đóng 3 vai trò khác nhau** (giống hệt như khi bạn tìm kiếm video trên YouTube hoặc truy vấn Hash Map / Database):

```mermaid
flowchart LR
    Token["Vector của mỗi Token<br/>(Embedding + Positional)"]
    
    Q["1. Vector QUERY (Q = X·W_Q)<br/>🔍 'Câu truy vấn tìm kiếm'<br/>Token hiện tại đang cần tìm kiếm<br/>thông tin ngữ cảnh gì từ các từ khác?"]
    
    K["2. Vector KEY (K = X·W_K)<br/>🏷️ 'Nhãn / Tiêu đề chỉ mục'<br/>Token này đang nắm giữ loại thông tin<br/>ngữ pháp/ngữ nghĩa gì để chào mời?"]
    
    V["3. Vector VALUE (V = X·W_V)<br/>📦 'Nội dung thực sự'<br/>Thông tin ngữ nghĩa thực chất sẽ được<br/>trích xuất nếu Query khớp với Key!"]

    Dot["Bước 1: Nhân vô hướng Q · Kᵀ<br/>(Đo độ tương đồng giữa Query của từ i và Key của mọi từ j)<br/>Chia cho √dₖ rồi qua hàm Softmax -> Ra Trọng số Attention (Tổng = 1.0)"]
    
    Out["Bước 2: Nhân Trọng số Attention với V<br/>👉 Vector đầu ra là tổng có trọng số của các Value,<br/>đã ngấm trọn vẹn ngữ cảnh cả câu!"]

    Token --> Q & K & V
    Q & K --> Dot
    Dot & V --> Out
```

* **Công thức Scaled Dot-Product Attention kinh điển (Cần hiểu từng thành phần):**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
  1. **$QK^T$ (MatMul 1):** Nhân tích vô hướng giữa vector Query của từng từ với vector Key của tất cả các từ trong câu để tạo ra **Ma trận Điểm Tương đồng (Attention Scores Matrix)** kích thước $N \times N$ (với $N$ là số lượng token trong chuỗi).
  2. **Chia cho $\sqrt{d_k}$ (Scale):** Nếu các thành phần của Q/K độc lập, trung bình 0, phương sai 1, dot product có phương sai $d_k$; chia $\sqrt{d_k}$ đưa phương sai về 1 dưới giả định này. Mục tiêu là hạn chế scores lớn làm softmax quá nhọn và gradient nhỏ; Q/K đã học không luôn thỏa các giả định lý tưởng.
  3. **$\text{softmax}(\cdot)$:** Chuyển hóa điểm số thô thành phân phối xác suất (**Attention Weights**) nằm trong khoảng $[0, 1]$ và tổng trên mỗi hàng bằng đúng $1.0$.
  4. **Nhân với $V$ (MatMul 2):** Nhân ma trận trọng số xác suất vừa tìm được với ma trận **Value ($V$)** để gom thông tin ngữ nghĩa về cho từng token.

### 3.4. Phân biệt 3 Cơ chế Attention: Bidirectional Self-Attention vs. Masked Causal Attention vs. Cross-Attention
Đề thi rất hay hỏi sự khác nhau về cách hoạt động của Attention trong Encoder và Decoder:
1. **Bidirectional Self-Attention (Dùng trong khối Encoder như BERT):** Mọi token ở vị trí $i$ được phép nhìn thấy **toàn bộ các token ở cả phía trước ($< i$) và phía sau ($> i$)** trong câu.
2. **Masked / Causal Self-Attention (Dùng trong khối Decoder như GPT, LLaMA):** Vì nhiệm vụ của Decoder là dự đoán từ tiếp theo nên khi đang ở vị trí thứ $i$, nó **tuyệt đối không được phép "ăn gian" nhìn trộm các từ ở tương lai ($> i$)**. Kỹ thuật thực hiện: Cộng một ma trận mặt nạ tam giác trên chứa giá trị **$-\infty$ (Negative Infinity Mask)** vào $QK^T$ trước khi qua hàm Softmax (vì $e^{-\infty} = 0$), ép toàn bộ trọng số chú ý về tương lai bằng $0$!
3. **Cross-Attention (Encoder-Decoder Attention - Dùng trong mô hình Seq2Seq như T5, BART hoặc tiêm Text Prompt vào U-Net của Stable Diffusion):**
   * Vector **Query ($Q$)** được lấy từ **khối Decoder** (hoặc ảnh đang khử nhiễu).
   * Còn vector **Key ($K$)** và **Value ($V$)** được lấy từ đầu ra của **khối Encoder** (hoặc văn bản gốc)! Giúp Decoder vừa viết câu dịch vừa đối chiếu sang toàn bộ câu gốc ở Encoder.

---

### 3.5. Multi-Head Attention (MHA), KV Cache, GQA và FlashAttention
* **Multi-Head Attention (MHA - Chú ý đa đầu):**
  Một câu văn tự nhiên luôn chứa đựng nhiều tầng thông tin cùng lúc (ngữ pháp chủ-vị, quan hệ sở hữu, thời gian, cảm xúc). Thay vì chỉ tính Attention 1 lần trên toàn bộ số chiều, **Multi-Head Attention** chia nhỏ vector thành $h$ "đầu chú ý" (**Attention Heads**, ví dụ 32 heads) chạy song song và độc lập với nhau trên các không gian con khác nhau, sau đó nối (`Concat`) lại:

```mermaid
flowchart TD
    Input["Tin nhắn trong Nhóm Chat lập kế hoạch Sinh nhật bất ngờ"]
    
    H1["🕵️ Head 1 (Thám tử bí mật)<br/>Chú ý ngày giờ & lời dặn giữ bí mật"]
    H2["🍕 Head 2 (Chuyên gia ẩm thực)<br/>Chú ý 'pizza' & 'bánh kem sô-cô-la'"]
    H3["🎈 Head 3 (Chuyên gia trang trí)<br/>Chú ý 'bong bóng', 'pháo kim tuyến', màu 'vàng-đen'"]
    H4["🎵 Head 4 (Phụ trách âm nhạc)<br/>Chú ý 'nhạc thập niên 90', 'Spice Girls'"]
    H5["😏 Head 5 (Phân tích sắc thái)<br/>Phát hiện giọng điệu đùa cợt / châm biếm"]
    
    Concat["Gộp toàn bộ góc nhìn (Concatenate & Linear Projection W_O)<br/>👉 Hiểu trọn vẹn toàn cảnh ngữ nghĩa, ngữ pháp & cảm xúc của cuộc hội thoại!"]

    Input --> H1 & H2 & H3 & H4 & H5 --> Concat
```

* **Tối ưu hóa Attention trong LLM hiện đại (Kiến thức sát sườn với TensorRT-LLM ở Module 8):**
  1. **KV cache:** Trong decoder causal thông thường ở inference với weights/cấu hình cố định, lưu K/V các token trước giúp tránh tính lại chúng; token mới vẫn phải tương tác với context cho phép. Speedup phụ thuộc workload và backend, không có hệ số cố định.
  2. **MHA/MQA/GQA:** GQA cho nhóm query heads dùng chung KV heads. Với các yếu tố còn lại như nhau, cache giảm theo tỷ lệ số KV heads, không mặc định luôn 4–8 lần; chất lượng cần đánh giá, không được bảo đảm giống hệt MHA.
  3. **FlashAttention:** Attention exact theo công thức (có sai khác floating point) dùng tiling/online softmax để giảm HBM I/O và tránh materialize toàn bộ score matrix. Không phải sparse/approximate attention, không chứa cả chuỗi tùy dài trong SRAM cùng lúc và không đổi chi phí attention dense thành tuyến tính theo N.

Nguồn: [GQA](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135).

---

### 3.6. Chiến lược Giải mã & Các Tham số Điều khiển Sinh văn bản (Decoding & Sampling Parameters)
Ở Bước 5 của Pipeline, sau khi lớp Softmax tính ra xác suất cho toàn bộ từ điển, làm sao mô hình chọn ra từ tiếp theo?
* **Các chiến lược chọn từ cơ bản:**
  * **Greedy Decoding (Giải mã tham lam):** Luôn chọn đúng 1 token có xác suất cao nhất ở mỗi bước ($\arg\max P(w_t)$). Nhanh, nhất quán nhưng dễ bị lặp câu từ máy móc.
  * **Beam search:** Giữ một số hữu hạn giả thuyết theo sequence score, thường là tổng log-probability có thể kèm length penalty. Trả ứng viên tốt nhất trong phần không gian đã tìm, **không bảo đảm tối ưu toàn cục**, và không cộng trực tiếp xác suất từng token thành xác suất chuỗi.
  * **Stochastic Sampling (Lấy mẫu ngẫu nhiên có kiểm soát):** Điều khiển qua **3 siêu tham số suy luận (`Temperature`, `Top-K`, `Top-P`)** dưới đây:

| Tham số | Bản chất Toán học & Cơ chế | Khi giá trị THẤP | Khi giá trị CAO |
| :--- | :--- | :--- | :--- |
| **1. Temperature ($T$)** | Chia điểm thô (logits $z_i$) cho $T$ trước khi đưa vào hàm Softmax: $$P_i = \frac{\exp(z_i / T)}{\sum \exp(z_j / T)}$$ Điều chỉnh "độ nhọn" hay "độ phẳng" của phân phối xác suất token. | **$T \to 0$ (VD: $0.0 - 0.2$):** Làm nhọn phân phối; giảm độ đa dạng khi lấy mẫu. Nhiều API quy ước `temperature=0` là **greedy decoding** (chọn token có logit cao nhất). Thường ưu tiên cho *sinh Code, SQL, trích xuất JSON, Hỏi đáp RAG* khi cần giảm tính ngẫu nhiên của bước sampling. | **$T \ge 0.8 - 1.2$:** Làm phẳng phân phối; các từ xác suất thấp hơn có thêm cơ hội được chọn. Đầu ra **đa dạng, giàu tính biến thiên hơn**, nhưng nếu đặt quá cao ($T > 1.5$) dễ sinh văn bản rời rạc và tăng nguy cơ ảo giác $\to$ *Thường dùng cho viết sáng tạo, Brainstorming*. |
| **2. Top-K Sampling** | Cắt theo **số lượng ứng viên cố định**: Sắp xếp các token theo xác suất giảm dần, chỉ giữ lại **$K$ token đứng đầu**, loại bỏ phần đuôi còn lại rồi chuẩn hóa lại xác suất để lấy mẫu. | **$K = 1$:** Tương đương Greedy Decoding (chỉ lấy 1 từ có xác suất cao nhất). | **$K = 40$ hoặc $50$:** Cho phép chọn trong 40–50 từ hợp lý nhất, cắt bỏ phần đuôi dài (long tail) chứa các từ xác suất rất thấp. *(Hạn chế: $K$ cố định nên kém linh hoạt khi phân phối quá nhọn hoặc quá phẳng).* |
| **3. Top-P (Nucleus Sampling)** | Cắt động theo **tổng xác suất tích lũy (Cumulative Probability)**: Sắp xếp các từ từ cao xuống thấp và cộng dồn xác suất cho đến khi chạm ngưỡng $P$ thì dừng lại (tập hạt nhân - Nucleus). | **$P = 0.1$ (10%):** Chỉ xét nhóm hạt nhân nhỏ các từ có xác suất cao nhất. | **$P = 0.90$ (90%):** Tự động co giãn số lượng từ ứng viên theo ngữ cảnh — nếu mô hình rất tự tin (`P("cat") = 0.92`), tập ứng viên thu hẹp; nếu câu mở có nhiều hướng đi, tập ứng viên tự mở rộng để giữ sự tự nhiên. |

> [!WARNING]
> **Lưu ý quan trọng về `temperature = 0` và tính tái lập (Reproducibility):**
> Temperature chỉ điều chỉnh độ đa dạng của phân phối xác suất khi chọn token (**sampling diversity**), **không phải là bảo chứng cho tính đúng sự thật (truthfulness) hay độ chính xác nghiệp vụ**. Ngay cả khi đặt `temperature=0` (greedy decoding), **không đảm bảo đầu ra luôn đúng sự thật, an toàn hay giống hệt 100% giữa mọi lần chạy** (do khác biệt về floating-point non-determinism trên GPU, dynamic batching, phần cứng/backend hoặc phiên bản model). Khi ứng dụng LLM để sinh Code, SQL hoặc JSON trong sản xuất, lập trình viên phải kết hợp **schema validation** (như Pydantic/JSON Schema), **kiểm thử tự động (unit tests)**, **phân quyền tối thiểu (least-privilege DB permissions)** và các bước xác minh độc lập (Tham khảo: [PyTorch Reproducibility Notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)).

*(Ngoài ra còn có **Frequency Penalty** phạt các từ đã xuất hiện nhiều lần để chống lặp từ, và **Presence Penalty** khuyến khích mô hình chuyển sang chủ đề mới).*

---

## 4. Phân loại 3 Biến thể Kiến trúc Transformer & Mô hình Mixture of Experts (MoE)

### 4.1. Ba biến thể kiến trúc Transformer (CỰC KỲ QUAN TRỌNG!)
Từ bài báo Transformer gốc năm 2017 (vốn gồm cả khối Encoder bên trái và khối Decoder bên phải để dịch máy), giới công nghệ đã tách và phát triển thành **3 nhánh kiến trúc chuyên biệt**:

```mermaid
flowchart TD
    Trans["Kiến trúc Transformer Gốc (Vaswani et al., 2017)"]
    
    subgraph E_Only["1. Encoder-Only (Hiểu & Phân tích - NLU)"]
        E_Desc["📖 Học giả đọc sách trong thư viện<br/>Chú ý 2 chiều (Bidirectional Self-Attention)<br/>Nhìn cả trái & phải cùng lúc để hiểu sâu ngữ nghĩa"]
        E_Models["Mô hình: BERT, RoBERTa, DeBERTa, DistilBERT, Nomic-Embed"]
        E_Tasks["Tác vụ: Phân loại cảm xúc (Sentiment Analysis),<br/>Lọc Spam, Trích xuất thực thể (NER),<br/>Tạo Vector Embedding & Reranker cho RAG"]
        E_Desc --> E_Models --> E_Tasks
    end

    subgraph D_Only["2. Decoder-Only (Sinh văn bản & Hội thoại - NLG)"]
        D_Desc["✍️ Nhà biên kịch viết truyện nối tiếp<br/>Chú ý 1 chiều có mặt nạ (Masked Causal Self-Attention)<br/>Dự đoán từ tiếp theo liên tục (Autoregressive)"]
        D_Models["Mô hình: GPT-3/4, LLaMA 3, Claude, Mistral, Nemotron"]
        D_Tasks["Tác vụ: Sinh văn bản mở, Chatbot hội thoại đa năng,<br/>Trợ lý viết Code, Suy luận logic, AI Agents"]
        E_Desc ~~~ D_Desc
        D_Desc --> D_Models --> D_Tasks
    end

    subgraph ED_Both["3. Encoder-Decoder (Biến đổi chuỗi sang chuỗi - Seq2Seq)"]
        ED_Desc["🌐 Dịch giả đội 2 chiếc mũ<br/>Encoder đọc hiểu trọn vẹn chuỗi nguồn (2 chiều)<br/>Decoder sinh ra chuỗi đích mới (1 chiều + Cross-Attention)"]
        ED_Models["Mô hình: T5, Flan-T5, BART, mBART, NLLB, Whisper"]
        ED_Tasks["Tác vụ: Dịch máy đa ngôn ngữ (Machine Translation),<br/>Tóm tắt văn bản dài thành ngắn (Text Summarization)"]
        ED_Desc --> ED_Models --> ED_Tasks
    end

    Trans --> E_Only
    Trans --> D_Only
    Trans --> ED_Both
```

### Bảng so sánh tổng hợp 3 biến thể Transformer (Học thuộc lòng trước khi thi!)
| Loại kiến trúc | Ẩn dụ thực tế | Cơ chế Huấn luyện & Attention cốt lõi | Mô hình tiêu biểu | Tác vụ tối ưu nhất (Use Cases) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Encoder-only (Autoencoding)** | **Học giả thông thái ngồi thư viện:** Đọc hết cả cuốn sách một cách im lặng, ghi nhớ sâu sắc toàn bộ ngữ cảnh trước-sau, sẵn sàng trả lời câu hỏi phân tích. | **Masked Language Modeling (MLM) + Bidirectional Attention:** Che ngẫu nhiên ~15% từ trong câu (`[MASK]`) và nhìn ngữ cảnh từ **cả 2 phía trái và phải** cùng lúc để đoán từ bị che. | **BERT**, RoBERTa, DeBERTa, ELECTRA, DistilBERT | **Hiểu ngôn ngữ (NLU):** Phân loại cảm xúc (Sentiment Analysis), lọc email Spam, trích xuất thực thể (**NER**), tạo Vector Embedding cho Semantic Search/RAG. |
| **2. Decoder-only (Autoregressive)** | **Nhà biên kịch / Kể chuyện tài ba:** Nhận một ý tưởng ngắn ban đầu (Prompt), sau đó viết nối tiếp từng từ, từng câu trôi chảy, câu sau dựa vào câu trước. | **Causal Language Modeling (CLM) + Masked Causal Attention:** Chỉ nhìn vào các từ đã xuất hiện **phía trước (bên trái)** để dự đoán từ tiếp theo (che tương lai). | **GPT-3/4**, **LLaMA 3**, Claude, Mistral, **NVIDIA Nemotron** | **Sinh ngôn ngữ (NLG):** Sinh văn bản mở, Chatbot hội thoại đa năng, trợ lý lập trình viết code, suy luận đa bước. |
| **3. Encoder-Decoder (Seq2Seq)** | **Người dịch thuật mang hai chiếc mũ:** Buổi sáng đội mũ học giả đọc hiểu trọn vẹn văn bản tiếng Pháp (**Encode**), buổi chiều đội mũ nhà văn chấp bút viết bản dịch tiếng Anh (**Decode**). | **Sequence-to-Sequence + Cross-Attention:** Khối Encoder nén toàn bộ chuỗi đầu vào thành biểu diễn ngữ cảnh; khối Decoder sinh ra chuỗi đầu ra mới tương ứng. | **T5**, **Flan-T5**, **BART**, NLLB | **Biến đổi chuỗi sang chuỗi:** Dịch máy giữa các ngôn ngữ (**Machine Translation**), tóm tắt văn bản dài thành đoạn ngắn (**Summarization**). |

### 4.2. Kiến trúc Chuyên gia Hỗn hợp: Mixture of Experts (MoE)
Các mô hình lớn hiện đại (như **Mixtral 8x7B, DeepSeek-V3, GPT-4, DBRX**) sử dụng kiến trúc biến thể **Sparse Mixture of Experts (MoE)**:
* Thay vì dùng 1 khối mạng Feed-Forward (FFN) khổng lồ duy nhất mà mọi token đều phải chạy qua 100% tham số (**Dense Model**), tầng MoE được chia thành nhiều mạng FFN con gọi là các **Chuyên gia (Experts)** (ví dụ 8 expert networks; nhãn Toán/Code/Văn chỉ là ẩn dụ, không mặc định được gán trước hoặc chuyên môn hóa rõ ràng) đứng sau một **Mạng Định tuyến (Router / Gating Network)**.
* Khi một token đi tới, **Router** chỉ chọn kích hoạt **Top-K chuyên gia phù hợp nhất (ví dụ $K = 2$ trên 8 chuyên gia)** để xử lý token đó!
* **Lợi ích vàng:** Mô hình có tổng dung lượng tri thức của một mô hình rất lớn (ví dụ Mixtral 8x7B có tổng cộng **47B tham số**), nhưng tốc độ suy luận và chi phí tính toán FLOPs trên mỗi token lại nhẹ và nhanh ngang ngửa một mô hình nhỏ (**chỉ kích hoạt ~13B Active Parameters**)! *(Lưu ý: Dù chỉ kích hoạt 13B tham số lúc tính toán, nhưng toàn bộ 47B tham số vẫn phải được nạp sẵn vào VRAM).*

---

## 4.3. Tính attention và sampling bằng số nhỏ

![Attention: query khớp hai key, softmax tạo trọng số rồi cộng các value](../../assets/images/attention-worked.svg)

[Xem hình ở kích thước gốc](../../assets/images/attention-worked.svg)

*Ví dụ số tự biên soạn, một query và hai key; không mô tả attention thực đo từ LLM.*

Giả sử $q=[1,0]$, $k_1=[1,0]$, $k_2=[0,1]$, $d_k=2$; $v_1=[2,0]$, $v_2=[0,2]$:

1. Dot product: $qk_1^\top=1$, $qk_2^\top=0$.
2. Scale: logits attention $[1/\sqrt{2},0]\approx[0.707,0]$.
3. Softmax: $[0.670,0.330]$.
4. Tổng có trọng số: $0.670[2,0]+0.330[0,2]=[1.340,0.660]$.

Nếu key thứ hai thuộc tương lai và bị causal mask, cộng $-\infty$ vào logit tương ứng → weights $[1,0]$ → output $[2,0]$. **Padding mask** loại vị trí đệm, còn **causal mask** loại vị trí tương lai; hai mục đích khác nhau.

**Ví dụ temperature:** giữ nguyên logits vocabulary $z=[2,1,0]$:

| Temperature $T>0$ | $P(A)$ | $P(B)$ | $P(C)$ |
| :--- | ---: | ---: | ---: |
| 0.5 | 0.867 | 0.117 | 0.016 |
| 1 | 0.665 | 0.245 | 0.090 |
| 2 | 0.506 | 0.307 | 0.186 |

Tăng $T$ làm phân phối phẳng hơn. Ở $T=1$, top-k = 2 giữ A/B. Top-p = 0.8 cũng giữ A/B vì $0.665<0.8$ nhưng $0.665+0.245=0.910\ge0.8$; chuẩn hóa lại thành khoảng $[0.731,0.269]$. Không cắt đúng 20% khối xác suất trong mọi trường hợp. Công thức chia cho $T$ không dùng trực tiếp tại $T=0$; greedy là quy ước triển khai phổ biến.

## 4.4. Tokenizer, vị trí và KV cache: phân biệt đúng

| Chủ đề | Cốt lõi | Bẫy thường gặp |
| :--- | :--- | :--- |
| BPE | Học các phép gộp đơn vị con | Cách tách tùy vocabulary và preprocessing |
| WordPiece | Học vocabulary subword theo tiêu chí thuật toán | Không đồng nhất mọi bước với BPE |
| SentencePiece | Bộ công cụ huấn luyện/tokenize, hỗ trợ Unigram và BPE | Không phải một thuật toán duy nhất ngang hàng với BPE |
| Token ID → embedding | ID là chỉ số hàng trong embedding matrix | ID 100 không có nghĩa gần ID 101 về ngữ nghĩa |
| Absolute / relative position | Mã vị trí tuyệt đối / quan hệ vị trí | Không phải mọi model dùng cùng cách |
| RoPE | Xoay Q/K theo vị trí để dot product mang quan hệ tương đối | RoPE một mình không bảo đảm mở rộng context chính xác |
| MHA / GQA / MQA | KV riêng / nhóm query dùng chung KV / tất cả dùng một KV head | Cần xem số **KV heads**, không chỉ query heads |
| KV cache | Lưu K/V của token trước để tránh tính lại | Cache tăng theo batch và chiều dài |

Với cùng $B,S,L,d_{\text{head}}$ và bytes/phần tử, cache tỷ lệ với số KV heads. Ví dụ 8 query heads: MHA dùng 8 KV heads, GQA minh họa dùng 2, MQA dùng 1 → dung lượng KV tỷ lệ **8 : 2 : 1**. Xem công thức và ngân sách tại [Module 01, mục 3.4](./Module_01_AI_Infrastructure.md).

**Tự kiểm tra:** tăng context gấp đôi, các yếu tố khác giữ nguyên, KV cache thay đổi thế nào? **Xấp xỉ gấp đôi** với cache thông thường không nén, không sliding window.

Nguồn đối chiếu 2026-12-07: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Hugging Face — tokenization](https://huggingface.co/docs/transformers/main/en/tokenizer_summary), [KV cache và MQA/GQA](https://huggingface.co/docs/transformers/llm_tutorial_optimization).

---

## 5. Lưu ý Ôn tập & Câu hỏi Luyện tập Minh họa (Review Notes & Practice Quiz)

> [!WARNING]
> **Các điểm cần lưu ý ở Module 4:**
> 1. **Lựa chọn kiến trúc theo tác vụ:**
>    * *Phân tích cảm xúc (Sentiment Analysis)*, *Trích xuất thực thể (NER)*, *Tạo Vector Embedding* $\to$ Thường ưu tiên **Encoder-only (BERT)**.
>    * *Xây dựng Chatbot đối thoại, sinh văn bản mở, viết code* $\to$ Thường ưu tiên **Decoder-only (GPT / LLaMA)**.
>    * *Dịch tài liệu đa ngôn ngữ (Translation)* hoặc *Tóm tắt văn bản (Summarization)* $\to$ Thường ưu tiên **Encoder-Decoder (T5 / BART)** (hoặc Decoder-only hiện đại tùy yêu cầu hệ thống).
> 2. **Lưu ý về Temperature & Top-P:**
>    * Khi cần giảm tính ngẫu nhiên trong lúc lấy mẫu cho các tác vụ có cấu trúc (như sinh code Python/SQL, trích xuất JSON) $\to$ Thường chỉnh **Temperature thấp ($T \approx 0$)**, đồng thời kết hợp kiểm tra cú pháp/schema và kiểm thử đầu ra.
>    * Phương pháp lấy mẫu nào giới hạn động tập từ ứng viên dựa trên **tổng xác suất tích lũy (cumulative probability threshold)**? $\to$ Chọn **Top-P (Nucleus Sampling)**.
>    * Phương pháp lấy mẫu nào cắt theo số lượng cố định **$K$ từ có xác suất cao nhất**? $\to$ Chọn **Top-K Sampling**.
> 3. **Lưu ý Query, Key, Value ($Q, K, V$):** Trong cơ chế Self-Attention, điểm số chú ý (Attention Weight) giữa hai từ được tính bằng tích vô hướng chuẩn hóa giữa hai vector nào trước khi nhân với Value ($V$)? $\to$ Giữa **Query ($Q$) và Key ($K$)** chia cho $\sqrt{d_k}$.

### Câu hỏi luyện tập minh họa (Mini Quiz):
1. **Câu 1:** Một lập trình viên đang tích hợp LLM để chuyển đổi câu hỏi tiếng Việt của nhân viên thành câu lệnh truy vấn SQL. Để giảm độ đa dạng ngẫu nhiên khi lấy mẫu token (sampling diversity), tham số `Temperature` thường được cấu hình như thế nào, và cần lưu ý gì thêm khi đưa vào vận hành?
   * *Đáp án:* Đặt **Temperature ở mức thấp (gần `0` hoặc bằng `0` cho greedy decoding)** để làm nhọn phân phối xác suất, ưu tiên các token có xác suất cao nhất. Tuy nhiên, vì `temperature=0` không tự động đảm bảo câu lệnh SQL luôn đúng sự thật, an toàn hay tái lập tuyệt đối trên mọi backend, lập trình viên cần kết hợp thêm bước kiểm tra schema, giới hạn quyền truy cập DB (read-only) và kiểm thử thực thi.
2. **Câu 2:** Nếu loại bỏ hoàn toàn bước **Positional Encoding** khỏi kiến trúc Transformer (không có thông tin vị trí hay causal mask), cơ chế Self-Attention sẽ gặp phải hạn chế gì?
   * *Đáp án:* Full self-attention không có thông tin thứ tự theo giả định nêu trong câu hỏi là **permutation equivariant**: hoán vị token thì output đổi thứ tự tương ứng. Không được gọi mọi output là invariant/giống hệt. Nếu tiếp tục mean-pooling, biểu diễn toàn chuỗi mới bất biến với hoán vị; xem mục 3.2.
3. **Câu 3:** Tại sao các bộ Tokenizer hiện đại của LLM (như BPE hoặc WordPiece) lại sử dụng phương pháp **Subword Tokenization** thay vì Whole-word Tokenization?
   * *Đáp án:* Để giữ kích thước bộ từ điển (Vocabulary) hợp lý trong khi **giảm đáng kể vấn đề Out-of-Vocabulary (OOV)** đối với các từ hiếm, từ ghép phức tạp hoặc từ mới thông qua việc tách và ghép các mảnh từ con (và có thể kết hợp byte-level fallback để bao phủ rộng hơn tùy thiết kế tokenizer).
4. **Câu 4:** Một công ty truyền thông muốn xây dựng một công cụ tự động phân loại hàng triệu bình luận của độc giả thành 3 nhãn: *Tích cực, Tiêu cực, Trung lập* (Sentiment Analysis), đồng thời trích xuất tên các nhân vật và địa danh được nhắc đến trong bài báo (NER). Biến thể kiến trúc Transformer nào là phù hợp và hiệu quả về mặt chi phí tính toán nhất?
   * *Đáp án:* **Encoder-only (như BERT, RoBERTa)** vì cơ chế Bidirectional Self-Attention đọc hiểu ngữ cảnh hai chiều trái-phải cùng lúc, rất hiệu quả cho các bài toán hiểu và phân tích ngôn ngữ (NLU).
5. **Câu 5:** Trong công thức Scaled Dot-Product Attention $\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$, tại sao tích vô hướng $QK^T$ lại được chia cho $\sqrt{d_k}$ trước khi đưa vào hàm Softmax?
   * *Đáp án:* Để **giữ phương sai của tích vô hướng $QK^T$ không phình quá lớn khi số chiều $d_k$ cao**, tránh đẩy hàm Softmax vào vùng bão hòa có đạo hàm rất nhỏ gây ra hiện tượng **triệt tiêu đạo hàm (Vanishing Gradients)**.
6. **Câu 6:** Một mô hình sử dụng kiến trúc **Mixture of Experts (MoE)** như Mixtral 8x7B có tổng cộng khoảng 47 tỷ tham số nhưng chi phí tính toán FLOPs trên mỗi token lại tương đương một mô hình ~13 tỷ tham số. Cơ chế nào giúp đạt được điều này?
   * *Đáp án:* Nhờ một **Mạng định tuyến (Router / Gating Network)** chỉ chọn kích hoạt một số ít chuyên gia (**Top-K Experts**, ví dụ 2 trên 8 mạng FFN) cho mỗi token thay vì tính toán qua toàn bộ các mạng FFN của mô hình.
