# Module 3: Generative AI & Large Language Models (AI Tạo sinh & Mô hình Ngôn ngữ Lớn)

> [!IMPORTANT]
> **Trọng tâm ôn thi NCA-GENL ở Module 3:**
> Nắm vững sự khác biệt toán học và bản chất giữa **Discriminative AI ($P(Y \mid X)$) vs. Generative AI ($P(X)$ / $P(X, Y)$)**; so sánh **4 họ mô hình tạo sinh (GANs, VAEs, Diffusion, Autoregressive Transformers)**; **3 động lực bùng nổ (Tipping Point)**; khái niệm **Foundation Models (FM)** (huấn luyện bằng **Self-Supervised Learning** trên dữ liệu không nhãn), **Định luật Mở rộng (Chinchilla Scaling Laws)**, **Năng lực Trỗi dậy (Emergent Abilities)** và tính đa phương thức (**Multimodal**); quy trình **3 giai đoạn huấn luyện LLM hiện đại (Pre-training $\to$ SFT $\to$ RLHF / DPO / RLAIF)**; và con đường tiến hóa NLP từ **One-Hot / TF-IDF $\to$ Word2Vec (CBOW & Skip-gram) / GloVe $\to$ RNN/LSTM $\to$ Transformer**.

---

## 1. Bản chất của Generative AI (AI Tạo sinh)

### 1.1. Phân biệt Mô hình Phân biệt (Discriminative AI) vs. Mô hình Tạo sinh (Generative AI)
Trong đề thi NCA-GENL, câu hỏi thường yêu cầu phân biệt sự khác nhau về bản chất toán học và đầu ra giữa mô hình ML/DL truyền thống (Discriminative) và Generative AI:

* **Discriminative AI (Mô hình Phân biệt / Dự đoán):**
  * *Bản chất toán học:* Học **ranh giới quyết định (Decision Boundary)** phân chia giữa các lớp dữ liệu sẵn có, tức là tính xác suất có điều kiện $P(Y \mid X)$ (biết đặc trưng đầu vào $X$, dự đoán nhãn $Y$).
  * *Ví dụ:* Nhìn bức ảnh đoán xem đó là `"Chó"` hay `"Mèo"` (CNN ResNet); đọc email đoán xem là `"Spam"` hay `"Không Spam"` (BERT / Logistic Regression); dự đoán giá cổ phiếu ngày mai. Mô hình này chỉ biết phân loại hoặc chấm điểm chứ **không thể tự vẽ ra một bức ảnh con mèo mới**.
* **Generative AI (Mô hình Tạo sinh):**
  * *Bản chất toán học:* Học **phân phối xác suất nội tại của toàn bộ tập dữ liệu** $P(X)$ (hoặc phân phối đồng thời $P(X, Y)$), từ đó có khả năng lấy mẫu (Sample) từ phân phối đã học để **sinh mẫu từ phân phối đã học**. Mẫu có thể gần hoặc trùng dữ liệu train; generative không tự bảo đảm tính nguyên bản, đúng sự thật hay quyền sử dụng.

```mermaid
flowchart TD
    subgraph TradML["1. Traditional ML (Discriminative - Học máy cổ điển)"]
        direction LR
        I1["Đầu vào Đơn giản<br/>(Dữ liệu dạng bảng: Tuổi, Thu nhập)"] --> M1["Mô hình ML<br/>(XGBoost / Logistic / SVM)"] --> O1["Đầu ra Đơn giản<br/>(Nhãn: Duyệt vay / Từ chối)"]
    end

    subgraph TradDL["2. Traditional Deep Learning (Discriminative DL)"]
        direction LR
        I2["Đầu vào Phức tạp<br/>(Bức ảnh triệu điểm ảnh / File Audio)"] --> M2["Mô hình DL<br/>(CNN - ResNet / YOLO)"] --> O2["Đầu ra Đơn giản<br/>(Nhãn: 'Con mèo' - 99%)"]
    end

    subgraph GenAI_Flow["3. Generative AI (AI Tạo sinh)"]
        direction LR
        I3["Đầu vào Phức tạp<br/>(Prompt văn bản, hình ảnh, âm thanh)"] --> M3["Mô hình GenAI<br/>(Transformer / Diffusion)"] --> O3["Đầu ra Phức tạp & Nguyên bản<br/>(Bài luận văn, Source Code, Tranh nghệ thuật 4K, Video)"]
    end
```

### 1.2. So sánh 4 Họ Kiến trúc Mô hình Tạo sinh Cốt lõi (Generative Model Families)
Trước và song song với Transformer, giới nghiên cứu đã phát triển nhiều kiến trúc Generative AI khác nhau mà đề thi thường nhắc tới:

| Họ Mô hình Tạo sinh | Cơ chế Hoạt động Cốt lõi | Ưu điểm & Nhược điểm | Ứng dụng Tiêu biểu |
| :--- | :--- | :--- | :--- |
| **1. GANs (Generative Adversarial Networks - 2014)** | Gồm 2 mạng đấu kháng nhau như trò chơi mèo vờn chuột:<br/>• **Generator (Kẻ làm tiền giả):** Cố sinh ra ảnh giả giống thật nhất.<br/>• **Discriminator (Cảnh sát):** Cố phân biệt ảnh thật hay ảnh giả. | • *Ưu:* Sinh ảnh rất nhanh và sắc nét.<br/>• *Nhược:* Rất khó huấn luyện ổn định, dễ bị sụp đổ chế độ (**Mode Collapse** - chỉ sinh đi sinh lại một vài mẫu giống nhau). | Tạo khuôn mặt người ảo (StyleGAN), nâng cấp độ phân giải ảnh (Super-Resolution), Deepfake thế hệ đầu. |
| **2. VAEs (Variational Autoencoders)** | Encoder học phân phối latent có điều kiện; decoder tái tạo dữ liệu. VAE cơ bản thường dùng prior Gaussian và regularization để posterior gần prior, không mặc định latent thực tế khớp Gaussian hoàn hảo. | • *Ưu:* Không gian latent hỗ trợ lấy mẫu/nội suy.<br/>• *Nhược:* Chất lượng phụ thuộc objective, dữ liệu và decoder; một số VAE cho ảnh mờ. | Nén ảnh vào latent, ví dụ thành phần VAE của Stable Diffusion; phát hiện bất thường trong cấu hình phù hợp. |
| **3. Diffusion Models (Mô hình Khuếch tán)** | Học đảo ngược quá trình thêm nhiễu; khi sinh thường khởi đầu từ nhiễu rồi **khử nhiễu từng bước**, có thể có điều kiện như text prompt. | • *Ưu:* Có thể sinh ảnh/video chất lượng và đa dạng; thường ổn định hơn huấn luyện GAN đối kháng.<br/>• *Nhược:* Nhiều bước khử nhiễu tốn thời gian; không bảo đảm miễn mọi vấn đề thiếu đa dạng hoặc học thuộc dữ liệu. | Stable Diffusion là ví dụ latent diffusion; runtime, số bước và kiến trúc quyết định tốc độ thực tế. |
| **4. Autoregressive Transformers (Tự hồi quy)** | Mô hình hóa xác suất chuỗi bằng cách dự đoán phần tử (token) tiếp theo dựa trên toàn bộ các token đã sinh ra trước đó: $$P(w_1, \dots, w_T) = \prod_{t=1}^T P(w_t \mid w_{<t})$$ | • *Ưu:* Huấn luyện song song cực tốt trên GPU, mở rộng quy mô lên hàng nghìn tỷ tham số, suy luận logic xuất sắc.<br/>• *Nhược:* Sinh token tuần tự lúc Inference, chi phí Attention bậc hai $O(N^2)$ theo chiều dài chuỗi. | **GPT-4, LLaMA-3, Claude 3.5, Mistral, NVIDIA Nemotron**. |

---

### 1.3. Tốc độ chấp nhận kỷ lục & Ba động lực bùng nổ (3 Pillars of the Tipping Point)
* **Kỷ lục lịch sử:** ChatGPT chỉ mất đúng **2 tháng** để cán mốc **100 triệu người dùng**, bỏ xa TikTok (9 tháng), Instagram (2.5 năm) và Netflix (10 năm).
* **Ba động lực cốt lõi hội tụ tạo nên điểm bùng phát (Tipping Point):**
  1. **Massive Amounts of Data:** Lượng dữ liệu số hóa khổng lồ tích lũy từ Internet suốt nhiều thập kỷ (văn bản Common Crawl, Wikipedia, sách báo, hình ảnh, video, mã nguồn mở GitHub).
  2. **Cloud Computing & Hyperscale Data Centers:** Năng lực điện toán đám mây quy mô lớn giúp việc kết nối hàng chục nghìn GPU thành một siêu máy tính huấn luyện trở nên khả thi.
  3. **AI Accelerators & Transformer Architecture:** Đột phá kép về phần cứng chip tăng tốc AI (GPU NVIDIA với Tensor Cores, NVLink) và kiến trúc thuật toán **Transformer (2017)** (loại bỏ nút thắt tuần tự của RNN trong quá trình huấn luyện, cho phép song song hóa hiệu quả trên các vị trí token).

---

## 2. Mô hình Nền tảng (Foundation Models - FM) & Định luật Mở rộng (Scaling Laws)

Khái niệm **Foundation Model** được định nghĩa và phổ biến bởi Viện HAI thuộc Đại học Stanford (2021):

* **Định nghĩa:** Mô hình được huấn luyện trên dữ liệu rộng ở quy mô lớn, có thể thích ứng cho nhiều tác vụ hạ nguồn. Không có ngưỡng số tham số tối thiểu chung. Self-supervised learning rất phổ biến; dữ liệu cũng có thể gồm cặp ảnh–chú thích hoặc các loại nhãn tùy objective.
  * *Làm rõ cơ chế Self-Supervised Learning cho Developer:* Tại sao dữ liệu không có nhãn do con người gán mà mô hình vẫn tính được hàm Loss để học? Vì thuật toán **tự động rút trích nhãn giám sát từ chính cấu trúc của dữ liệu thô**!
    * *Trong Ngôn ngữ (Autoregressive / Masked):* Lấy câu văn *"Trời hôm nay rất đẹp"* trên Internet, che chữ *"đẹp"* đi (`"Trời hôm nay rất ___"`), bắt mô hình đoán chữ tiếp theo rồi đối chiếu trực tiếp với chữ *"đẹp"* có sẵn trong văn bản gốc để tính Cross-Entropy Loss.
    * *Trong Thị giác (Contrastive / Masked Autoencoders):* Che 75% các ô vuông (patches) của một bức ảnh và bắt mô hình vẽ lại phần bị che.
    * Nhờ **Self-Supervised Learning**, nhân loại đã phá bỏ được rào cản tốn kém nhất của Supervised Learning truyền thống (thuê con người ngồi gắn nhãn từng mẫu), cho phép nạp hàng chục nghìn tỷ từ vựng trên toàn bộ Internet vào huấn luyện!
* **Tính đa năng (Versatility / Homogenization - One Model, Many Tasks):** Khác với mô hình ML truyền thống (Narrow AI - mỗi tác vụ phải huấn luyện 1 mô hình riêng từ đầu), một Foundation Model đóng vai trò như "nền móng chung", có thể thích ứng (**Adapt / Prompt / Fine-tune**) cho hàng trăm tác vụ hạ nguồn (**Downstream Tasks**) khác nhau.

```mermaid
flowchart TD
    Data["Dữ liệu rộng, đa dạng<br/>(Có thể có cặp hoặc nhãn tùy objective)"]
    
    FM["FOUNDATION MODEL<br/>Huấn luyện quy mô lớn; thường dùng self-supervised learning"]
    
    T1["Tóm tắt văn bản<br/>(Summarization)"]
    T2["Dịch thuật đa ngôn ngữ<br/>(Translation)"]
    T3["Hỏi đáp & Chatbot<br/>(Q&A / Assistant)"]
    T4["Sinh & Debug mã nguồn<br/>(Code Generation)"]
    T5["Phân tích dữ liệu khoa học<br/>(Protein / Weather / Medical Imaging)"]

    Data ==>|"Pre-training: chi phí tùy quy mô"| FM
    FM -->|Adaptation / Fine-tuning / Prompting| T1 & T2 & T3 & T4 & T5
```

### 2.1. Định luật Mở rộng (Scaling Laws) & Năng lực Trỗi dậy (Emergent Abilities)
1. **Định luật Mở rộng (Neural Scaling Laws - Kaplan et al. & Chinchilla Scaling Laws - Hoffmann et al.):**
   * Phát hiện thực nghiệm quan trọng: Sai số (Cross-Entropy Loss) của mô hình ngôn ngữ thường giảm theo quy luật lũy thừa (power law) trong miền khảo sát khi ta tăng đồng thời **3 yếu tố**:
     1. **Kích thước mô hình ($N$ - Số lượng tham số Parameters)**.
     2. **Kích thước tập dữ liệu huấn luyện ($D$ - Số lượng Tokens)**.
     3. **Ngân sách tính toán ($C$ - Compute FLOPs)**.
   * **Định luật Chinchilla (Compute-Optimal Scaling):** Chỉ ra rằng thay vì chỉ chạy đua làm mô hình thật to mà học ít dữ liệu, để tối ưu hóa hiệu năng trên mỗi đồng chi phí GPU, trong miền khảo sát, số tham số ($N$) và số token ($D$) nên tăng cân đối theo ngân sách compute, với quy tắc thực nghiệm xấp xỉ **$D \approx 20 \times N$** (ví dụ mô hình 70B tham số trong quy tắc này tương ứng $\sim 1.4\text{ nghìn tỷ tokens}$, và ngày nay như LLaMA-3 8B/70B được train tới **15 nghìn tỷ tokens** để tối ưu hóa suy luận!).
2. **Năng lực Trỗi dậy (Emergent Abilities):**
   * Một số benchmark cho thấy điểm tăng mạnh theo quy mô, nhưng còn phụ thuộc metric và cách chấm; không có ngưỡng 1B/10B/100B chung cho mọi kỹ năng. Các năng lực thường được khảo sát gồm:
     * **In-Context Learning (Few-shot learning):** Học cách làm một nhiệm vụ mới toanh chỉ qua vài ví dụ ngay trong Prompt mà không cần cập nhật trọng số.
     * **Multi-step Arithmetic & Chain-of-Thought Reasoning:** Giải toán đố nhiều bước, lập luận logic nhân quả, viết code phức tạp.

### 2.2. Đa phương thức (Multimodal Foundation Models)
Một Foundation Model hiện đại không chỉ giới hạn ở chữ viết mà có thể xử lý, căn chỉnh không gian biểu diễn (Shared Embedding Space) và chuyển đổi qua lại nhiều định dạng dữ liệu (**Modalities**) cùng lúc:
* **Text** (Văn bản, Code) $\leftrightarrow$ **Vision** (Hình ảnh, Video - *VLMs như GPT-4o, LLaVA, NVIDIA VILA*) $\leftrightarrow$ **Audio** (Giọng nói, Âm nhạc) $\leftrightarrow$ **3D / Robotics / Physical AI** (**NVIDIA Cosmos**) $\leftrightarrow$ **Scientific Data** (Cấu trúc Protein/DNA với **NVIDIA BioNeMo**, dự báo khí hậu toàn cầu với **NVIDIA Earth-2 / FourCastNet**).

---

## 3. Mô hình Ngôn ngữ Lớn (LLM) & Quy trình Huấn luyện 3 Giai đoạn

* **Định nghĩa:** **LLM (Large Language Model)** là một loại **Foundation Model chuyên sâu về ngôn ngữ**, được thiết kế để hiểu, xử lý và sinh ra văn bản tự nhiên (hoặc mã nguồn) bằng cách học phân phối xác suất của ngôn ngữ trên hàng nghìn tỷ token.
* **Công thức tạo nên một LLM xuất sắc:**
  $$\text{LLM Xuất Sắc} = \text{Dữ liệu Sạch \& Đa Dạng} + \text{Kiến trúc Co giãn (Transformer)} + \text{Quy trình Huấn luyện \& Căn chỉnh Đa tầng}$$

### Làm rõ Quy trình Huấn luyện 3 Giai đoạn của LLM hiện đại (Pre-training $\to$ SFT $\to$ Alignment):
Đây là phần kiến thức rất quan trọng trong đề thi NCA-GENL để hiểu sự khác biệt giữa **Base Model**, **Instruct Model** và **Aligned Chat Model**:

```mermaid
flowchart LR
    S1["Giai đoạn 1: Pre-training<br/>(Huấn luyện trước Tự giám sát)<br/>📚 Đọc hàng nghìn tỷ token không nhãn<br/>🎯 Mục tiêu: Next-token Prediction (CLM)<br/>Ngân sách tùy dữ liệu, model và mục tiêu<br/>👉 Tạo ra: BASE MODEL<br/>(Có tri thức rộng nhưng chỉ biết viết nối tiếp câu,<br/>khả năng làm theo chỉ dẫn chưa được tối ưu)"]
    
    S2["Giai đoạn 2: SFT<br/>(Supervised Fine-Tuning / Instruction Tuning)<br/>Học các cặp dữ liệu chỉ dẫn và đáp án:<br/>(Instruction Prompt -> Ideal Response)<br/>Số mẫu và thời gian tùy thiết kế<br/>👉 Tạo ra: INSTRUCT MODEL<br/>(Biết đóng vai trợ lý và làm theo hướng dẫn)"]
    
    S3["Giai đoạn 3: Alignment (RLHF / DPO)<br/>(Căn chỉnh theo Giá trị & Sở thích Con người)<br/>⚖️ Học từ dữ liệu so sánh cặp (Chosen vs Rejected)<br/>theo 3 tiêu chí: Helpful, Honest, Harmless (3H)<br/>👉 Tạo ra: ALIGNED CHAT MODEL<br/>(Hướng tới hành vi hữu ích/an toàn; vẫn cần đánh giá)"]

    S1 ==> S2 ==> S3
```

* **Ví dụ thực tế phân biệt hành vi của Base Model vs. Instruct/Chat Model:**
  * Nếu bạn đưa Prompt: *"Thủ đô của nước Pháp là gì?"*
  * **Base Model (chỉ mới qua Giai đoạn 1):** Vì nó chỉ học hoàn thành văn bản giống trên mạng, nó có thể viết tiếp: *"Thủ đô của nước Đức là gì? Thủ đô của nước Ý là gì? (Trích đề thi Địa lý lớp 7)..."*!
  * **Instruct / Aligned Model (đã qua Giai đoạn 2 & 3):** Hiểu đây là một câu hỏi chỉ thị và trả lời ngay: *"Thủ đô của nước Pháp là Paris."*

#### Máy có đáp án khi training, nhưng vì sao không được nhìn trước?

![Causal LM: labels dịch một vị trí khi train; inference sinh nối tiếp token mới](../../assets/images/training-inference.svg)

[Xem hình ở kích thước gốc](../../assets/images/training-inference.svg)

Chuỗi token giả định `[BOS, Tôi, thích, AI, EOS]` tạo các cặp:

| Tiền tố được phép dùng | Target |
| :--- | :--- |
| BOS | Tôi |
| BOS Tôi | thích |
| BOS Tôi thích | AI |
| BOS Tôi thích AI | EOS |

**Training:** toàn bộ chuỗi đã có nên có thể tính loss nhiều vị trí song song, nhưng causal mask ngăn vị trí dự đoán nhìn target tương lai. **Teacher forcing** dùng token đúng trong tiền tố train. Với masked LM, việc che token và quyền dùng ngữ cảnh khác causal LM.

**Inference:** chưa có token đáp án tiếp theo; lấy token được chọn, nối vào tiền tố rồi lặp. KV cache tái sử dụng K/V trước đó; không biến autoregressive generation thành sinh độc lập mọi token cùng lúc. Tên BOS/EOS và việc có dùng chúng tùy tokenizer/model.

**Giới hạn scaling:** $D\approx20N$ không phải “học ít hơn thì model không chạy”. Nó liên quan phân bổ ngân sách train trong nghiên cứu Chinchilla. Inference budget, chất lượng dữ liệu và domain còn ảnh hưởng lựa chọn thực tế.

*Nguồn đối chiếu 2026-12-07:* [Hugging Face — causal LM](https://huggingface.co/docs/transformers/tasks/language_modeling), [Foundation Models](https://arxiv.org/abs/2108.07258), [Chinchilla](https://arxiv.org/abs/2203.15556), [giới hạn diễn giải emergent abilities](https://arxiv.org/abs/2304.15004).

### Phân biệt chuyên sâu ở Giai đoạn 3: RLHF (PPO) vs. DPO vs. RLAIF
Trong đề thi NCA-GENL, bạn cần nắm rõ cách thức các kỹ sư căn chỉnh (Align) mô hình:

| Phương pháp Căn chỉnh | Quy trình Kỹ thuật | Ưu điểm & Đặc điểm Nhận diện trong Đề thi |
| :--- | :--- | :--- |
| **1. RLHF (Reinforcement Learning from Human Feedback)** | Quy trình 2 pha phức tạp:<br/>• **Pha A:** Cho LLM sinh nhiều câu trả lời cho cùng 1 prompt; con người xếp hạng ($A > B > C$) để huấn luyện một **Mô hình Phần thưởng riêng biệt (Reward Model - RM)**.<br/>• **Pha B:** Dùng thuật toán học tăng cường **PPO (Proximal Policy Optimization)** để tối ưu LLM sao cho đạt điểm thưởng cao nhất từ RM (kèm hàm phạt **KL-Divergence** để LLM không bị biến dạng quá xa so với bản SFT). | Hiệu quả cao, tạo nên thành công của ChatGPT/GPT-4, nhưng **tốn rất nhiều VRAM** (thường phải quản lý actor/critic/reference/reward trong pipeline PPO; chia sẻ, offload và cách phân phối bộ nhớ tùy triển khai) và quá trình RL dễ mất ổn định. |
| **2. DPO (Direct Preference Optimization)** | **Bỏ qua hoàn toàn việc huấn luyện Reward Model và không cần vòng lặp Reinforcement Learning (PPO)!** Dùng biến đổi toán học để tối ưu trực tiếp trọng số của LLM bằng hàm mất mát phân loại (Binary Cross-Entropy Loss) ngay trên tập dữ liệu cặp **(Câu trả lời được chọn `Chosen` vs. Câu trả lời bị loại `Rejected`)**. | Bỏ vòng reward-model + PPO riêng nên pipeline thường đơn giản hơn; VRAM/tốc độ và chất lượng vẫn phụ thuộc cấu hình, mô hình tham chiếu và dữ liệu. Được dùng phổ biến để căn chỉnh LLaMA-3, Mistral, Zephyr. |
| **3. RLAIF (RL from AI Feedback)** | Thay vì thuê con người chấm điểm từng cặp câu trả lời tốn kém, sử dụng một **LLM khổng lồ thông minh hơn (như GPT-4 hoặc Nemotron-4 340B Reward)** làm giám khảo chấm điểm phản hồi tự động. | Mở rộng quy mô căn chỉnh lên hàng triệu mẫu với chi phí thấp và tốc độ nhanh. |

---

## 4. Con đường tiến hóa kỹ thuật NLP: Từ One-Hot / TF-IDF $\to$ Word Embedding $\to$ RNN $\to$ Transformer

Để hiểu tại sao kiến trúc Transformer lại vĩ đại, đề thi yêu cầu bạn nắm rõ từng bậc thang tiến hóa của cách máy tính biểu diễn ngôn ngữ:

### 4.1. Bậc 0: Biểu diễn Rời rạc Cổ điển (One-Hot Encoding, Bag-of-Words & TF-IDF)
Trước khi có mạng nơ-ron nhúng từ, máy tính biến chữ thành số như thế nào?
1. **One-Hot Encoding:** Nếu từ điển có $50.000$ từ, mỗi từ là một vector dài $50.000$ phần tử toàn số `0`, chỉ có duy nhất một số `1` tại vị trí index của từ đó.
   * *2 Nhược điểm chí mạng:* Vector quá dài và thưa (**Sparse & High-dimensional**); tích vô hướng giữa mọi cặp từ khác nhau đều bằng `0` ($\overrightarrow{\text{Chó}} \cdot \overrightarrow{\text{Mèo}} = 0$ và $\overrightarrow{\text{Chó}} \cdot \overrightarrow{\text{Tủ lạnh}} = 0$) $\to$ **Hoàn toàn không biết hai từ nào có nghĩa gần nhau!**
2. **Bag-of-Words (BoW) & TF-IDF (Term Frequency – Inverse Document Frequency):**
   * Đếm tần suất xuất hiện của từ trong văn bản (**TF**), nhân với độ hiếm của từ đó trên toàn bộ kho tài liệu (**IDF** = phạt nặng những từ dừng xuất hiện ở mọi nơi như *"the", "is", "của", "và"*, tôn vinh những từ khóa đặc trưng hiếm gặp).
   * *Hạn chế:* Làm mất hoàn toàn thứ tự từ trong câu và không hiểu được từ đồng nghĩa.

---

### 4.2. Bậc 1: Static Word Embeddings (Nhúng từ tĩnh) & Hai kiến trúc của Word2Vec (2013)
* **Word Embedding là gì?** Là kỹ thuật ánh xạ mỗi từ vựng thành một **Vector số thực dày đặc có số chiều cố định nhỏ gọn** (**Dense Vector**, thường từ `100` đến `4096` chiều, ví dụ `[0.12, -0.85, 0.44, ...]`).
* **Bảo toàn ngữ nghĩa (Semantic Preservation - Distributional Hypothesis):** *"Bạn sẽ biết ý nghĩa của một từ thông qua những từ hay đi kèm với nó"*. Các từ có ý nghĩa tương tự hoặc xuất hiện trong ngữ cảnh giống nhau sẽ tự động tụ lại gần nhau trong không gian vector (khoảng cách Cosine giữa `"Chó"` và `"Mèo"` rất gần nhau, cách xa `"Máy bay"`).
* **Tính chất đại số tuyến tính trên ngữ nghĩa (Vector Arithmetic):**
  $$\overrightarrow{\text{King}} - \overrightarrow{\text{Man}} + \overrightarrow{\text{Woman}} \approx \overrightarrow{\text{Queen}}$$
  $$\overrightarrow{\text{Paris}} - \overrightarrow{\text{France}} + \overrightarrow{\text{Germany}} \approx \overrightarrow{\text{Berlin}}$$
* **Thuật toán Word2Vec (Mikolov et al. - Google, 2013):** Sử dụng mạng nơ-ron nông 2 lớp học tự giám sát qua 2 kiến trúc đối ngược nhau (Cần phân biệt rõ trong đề thi!):
  1. **CBOW (Continuous Bag of Words):** Lấy **các từ ngữ cảnh xung quanh (Surrounding Context Words)** làm đầu vào để dự đoán **1 từ bị khuyết ở chính giữa (Target Center Word)**. (Ví dụ: Đầu vào `["Con", "ngồi", "trên", "thảm"]` $\to$ Đoán từ giữa `"mèo"`). *Đặc điểm:* Huấn luyện nhanh hơn, biểu diễn rất tốt các từ phổ biến.
  2. **Skip-gram:** Lấy **1 từ đích ở chính giữa (Center Word)** làm đầu vào để dự đoán **các từ ngữ cảnh xung quanh nó** trong một cửa sổ trượt. (Ví dụ: Đầu vào `"mèo"` $\to$ Đoán `"Con"`, `"ngồi"`, `"trên"`, `"thảm"`). *Đặc điểm:* Huấn luyện chậm hơn một chút nhưng biểu diễn các **từ hiếm (Rare words)** chính xác hơn nhiều so với CBOW!
* *(Bên cạnh Word2Vec còn có **GloVe** dựa trên ma trận đồng xuất hiện toàn cục và **FastText** tách từ thành các mảnh ký tự n-gram để xử lý từ viết sai chính tả).*

```mermaid
flowchart LR
    subgraph Space["Không gian Vector Ngữ nghĩa (Semantic Vector Space)"]
        direction TB
        K["Vector 'King'<br/>[0.9, 0.8, 0.1]"]
        M["Vector 'Man'<br/>[0.2, 0.8, 0.1]"]
        W["Vector 'Woman'<br/>[0.2, 0.1, 0.1]"]
        Q["Vector 'Queen'<br/>[0.9, 0.1, 0.1]"]
        
        M -.->|"Quan hệ Hoàng gia (+0.7 chiều đầu)"| K
        W -.->|"Quan hệ Hoàng gia (+0.7 chiều đầu)"| Q
        K ==>|"King - Man + Woman"| Q
    end
```

---

### 4.3. Bậc 2: Hạn chế của Embedding tĩnh & Sự ra đời của Mạng hồi quy (RNN / LSTM / GRU)
1. **Hạn chế của Static Word Embedding (Word2Vec/GloVe) – Bài toán Từ đa nghĩa (Polysemy):**
   * Trong Word2Vec, mỗi từ trong từ điển chỉ được gán đúng **1 vector cố định duy nhất (Static Embedding)** bất chấp ngữ cảnh!
   * Ví dụ: Từ **`"bank"`** trong câu *"I deposited money in the **bank**"* (Ngân hàng) và *"I sat by the river **bank**"* (Bờ sông), hoặc từ **`"apple"`** (quả táo vs. hãng Apple) bị ép dùng chung 1 vector giống hệt nhau! Hơn nữa, nó không xử lý được cấu trúc câu dài.
2. **Recurrent Neural Networks (RNN) & LSTM (Long Short-Term Memory):**
   * Để xử lý chuỗi văn bản theo thứ tự thời gian, **RNN** đưa từng từ vào mạng lần lượt từ trái sang phải ($t_1 \to t_2 \to t_3 \dots$) và duy trì một vector **Trạng thái ẩn (Hidden State $h_t$)** đóng vai trò làm "bộ nhớ ngắn hạn" truyền từ bước trước sang bước sau: $h_t = f(W \cdot h_{t-1} + U \cdot x_t)$.
   * **LSTM** và **GRU** cải tiến RNN bằng cách thêm các cổng điều khiển (**Forget Gate, Input Gate, Output Gate**) và đường truyền **Cell State** để giữ thông tin lâu hơn một chút.
   * **HAI HẠN CHẾ LỚN CỦA RNN / LSTM (Khái niệm đáng ôn theo Blueprint):**
     * **Thứ nhất – Nút thắt xử lý tuần tự (Sequential Bottleneck $\to$ Khó song song hóa theo chiều dài chuỗi khi huấn luyện):** Để tính được trạng thái ẩn $h_t$ của từ thứ $100$, mạng RNN phải đợi tính xong từ thứ $1, 2, \dots, 99$. Sự phụ thuộc tuần tự theo bước thời gian này hạn chế khả năng tính toán đồng thời các vị trí token trong cùng một chuỗi trên GPU khi huấn luyện!
     * **Thứ hai – Khó khăn với phụ thuộc tầm xa & Triệt tiêu đạo hàm theo thời gian (Long-Range Dependencies & Vanishing Gradients through Time):** Khi chuỗi văn bản dài, thông tin từ những từ ở đầu câu dễ bị suy giảm qua nhiều bước truyền trạng thái liên tiếp (BPTT), khiến mô hình khó giữ được ngữ cảnh xa.

---

### 4.4. Bậc 3: Cuộc cách mạng Transformer (2017) – Song song hóa theo vị trí token khi huấn luyện với Self-Attention
Kiến trúc **Transformer** thay thế cơ chế truyền trạng thái tuần tự của RNN bằng cơ chế **Self-Attention (Tự chú ý)** kết hợp **Contextualized Embeddings** (mỗi từ có một vector biểu diễn phụ thuộc ngữ cảnh của câu):

> **Lưu ý kỹ thuật quan trọng:** Transformer có khả năng **song song hóa tốt trên các vị trí token trong quá trình huấn luyện** (do toàn bộ chuỗi huấn luyện đã biết trước) so với RNN truyền thống. Tuy nhiên, với mô hình sinh văn bản **autoregressive** (như GPT, LLaMA), **quá trình decoding lúc suy luận thường tạo token tuần tự từng bước một**, dù các phép toán ma trận bên trong mỗi bước và trên nhiều request (batching) có thể được song song hóa trên GPU. Hiệu suất sử dụng GPU/Tensor Cores thực tế phụ thuộc vào workload, batch size, độ dài chuỗi, kernels (như FlashAttention) và giới hạn băng thông bộ nhớ (memory-bandwidth bound ở pha decode).

```mermaid
flowchart TD
    subgraph RNN_Arch["1. Kiến trúc RNN / LSTM (Phụ thuộc tuần tự theo bước thời gian t₁ -> t₂ -> t₃)"]
        direction LR
        W1["Từ 1<br/>(t₁)"] -->|h₁| W2["Từ 2<br/>(t₂)"] -->|h₂| W3["Từ 3<br/>(t₃)"] -->|h₃| W4["Từ 4<br/>(t₄ - Phải đợi t₁..t₃ tính xong)"]
    end

    subgraph Trans_Arch["2. Kiến trúc Transformer (Song song hóa các token khi Training + Self-Attention)"]
        direction TB
        AllWords["Khi Training: Xử lý đồng thời các vị trí token trong chuỗi: [Từ 1, Từ 2, Từ 3, Từ 4] (+ Positional Encoding)"]
        Attn["Cơ chế Self-Attention:<br/>Nhân ma trận (Q × Kᵀ) tính trực tiếp mức độ liên kết giữa các cặp token trong cửa sổ ngữ cảnh (O(1) path length)"]
        GPU_Out["Tận dụng hiệu quả Tensor Cores cho phép nhân ma trận;<br/>Lưu ý: Khi Autoregressive Decoding, token mới vẫn được sinh tuần tự từng bước!"]
        
        AllWords ==> Attn ==> GPU_Out
    end
```

---

## 4.1. Bản đồ khái niệm: kiến trúc, dữ liệu và cách học

Các tên dưới đây mô tả **những trục khác nhau**, nên có thể xuất hiện cùng nhau trong một hệ thống.

| Trục | Khái niệm | Ví dụ dễ nhớ |
| :--- | :--- | :--- |
| Cách sinh | Autoregressive | Viết từng token dựa trên phần đã có |
| Cách biểu diễn | Autoencoder (AE) | Nén ảnh rồi tái tạo; AE thường không tự tạo latent có thể lấy mẫu tốt |
| Mô hình latent xác suất | VAE | Học phân phối latent và regularization để hỗ trợ lấy mẫu |
| Cách huấn luyện tạo sinh | GAN | Generator và discriminator học đối kháng |
| Cách sinh | Diffusion | Học khử nhiễu; không bảo đảm miễn mọi vấn đề thiếu đa dạng |
| Không gian khử nhiễu | Latent diffusion | Khử nhiễu trong latent rồi decoder đưa về ảnh |
| Loại đầu vào/đầu ra | Multimodal | Nhận ảnh hóa đơn và câu hỏi, trả lời bằng chữ |
| Cách tổ chức mạng | Mixture of Experts (MoE) | Router chọn một số expert; không đồng nghĩa với multimodal |

**Ví dụ kết hợp:** hệ thống có thể vừa multimodal, vừa dùng MoE, vừa sinh văn bản autoregressive. Số tham số *active* không phải tổng tham số phải lưu; routing và communication còn tạo overhead.

### Một lộ trình phổ biến để tạo trợ lý

```mermaid
flowchart LR
    P["Pretraining: học từ dữ liệu lớn"] --> S["SFT: học ví dụ chỉ dẫn và đáp án"]
    S --> A["Preference alignment: RLHF hoặc DPO"]
    A --> I["Inference: phục vụ người dùng"]
```

- **SFT:** học trên cặp chỉ dẫn–đáp án mẫu.
- **RLHF theo pipeline reward-model + RL phổ biến:** học mô hình thưởng từ ưu tiên rồi tối ưu policy bằng RL.
- **DPO:** tối ưu trực tiếp từ các cặp đáp án được thích/không được thích, thường cùng mô hình tham chiếu; không cần huấn luyện reward model riêng rồi chạy vòng RL như pipeline trên.
- **Inference:** thường không cập nhật trọng số từ mỗi lượt chat. Kiến thức đưa thêm bằng RAG cũng không tự trở thành trọng số.

Đây là lộ trình minh họa, không phải các bước bắt buộc của mọi model. Alignment giúp điều chỉnh hành vi, không bảo đảm mô hình luôn đúng hoặc an toàn.

**Tự kiểm tra:** model nhìn ảnh và trả lời bằng chữ có bắt buộc dùng MoE không? **Không**, multimodal nói về modality, MoE nói về tổ chức tính toán.

Nguồn đối chiếu 2026-12-07: [DPO — bài báo gốc](https://arxiv.org/abs/2305.18290), [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).

---

## 5. Lưu ý Ôn tập & Câu hỏi Luyện tập Minh họa (Review Notes & Practice Quiz)

> [!WARNING]
> **Các điểm cần lưu ý ở Module 3:**
> 1. **So sánh RNN vs. Transformer:** Tại sao Transformer huấn luyện hiệu quả hơn RNN trên GPU? $\to$ Vì trong quá trình huấn luyện, Transformer **loại bỏ sự phụ thuộc tuần tự theo bước thời gian giữa các vị trí token** của RNN, cho phép tính toán trên toàn bộ chuỗi huấn luyện **song song (in parallel)** và nắm bắt phụ thuộc tầm xa trực tiếp qua **Self-Attention**. (Lưu ý: lúc suy luận autoregressive, việc sinh từng token đầu ra vẫn diễn ra tuần tự).
> 2. **Bẫy CBOW vs. Skip-gram (Word2Vec):** Dùng các từ xung quanh đoán 1 từ ở giữa $\to$ **CBOW**. Dùng 1 từ ở giữa đoán các từ ngữ cảnh xung quanh $\to$ **Skip-gram**.
> 3. **Bẫy RLHF vs. DPO:** Phương pháp căn chỉnh (Alignment) nào giúp tinh chỉnh LLM theo sở thích con người một cách trực tiếp trên các cặp dữ liệu ưu tiên mà **không cần huấn luyện một mô hình phần thưởng (Reward Model) riêng biệt và không cần PPO**? $\to$ Chọn **DPO (Direct Preference Optimization)**.
> 4. **Foundation model và objective:** self-supervised learning phổ biến trong pretraining LLM, nhưng không phải mọi foundation model chỉ dùng dữ liệu không nhãn; cần xem modality/objective và cách thích ứng cho nhiều tác vụ.

### Câu hỏi tự kiểm tra (Mini Quiz):
1. **Câu 1:** Trong quá trình hoàn thiện một mô hình LLM, giai đoạn nào sử dụng phản hồi đánh giá của con người để điều chỉnh mô hình sao cho câu trả lời trở nên an toàn, hữu ích và không độc hại?
   * *Đáp án:* Giai đoạn **Alignment (Căn chỉnh)** sử dụng **RLHF (Reinforcement Learning from Human Feedback)** hoặc **DPO (Direct Preference Optimization)**.
2. **Câu 2:** Đâu là sự khác biệt cơ bản giữa mô hình Discriminative AI (như phân loại ảnh) và mô hình Generative AI?
   * *Đáp án:* Discriminative AI học ranh giới phân loại $P(Y \mid X)$ để trả về nhãn dự đoán cho dữ liệu có sẵn, trong khi Generative AI học phân phối xác suất của dữ liệu $P(X)$ để **sinh mẫu từ phân phối đã học**, không bảo đảm mẫu khác mọi dữ liệu train hoặc đúng sự thật.
3. **Câu 3:** Trong hai kiến trúc của thuật toán nhúng từ **Word2Vec**, kiến trúc nào nhận đầu vào là một từ đích duy nhất ở vị trí trung tâm và cố gắng dự đoán các từ ngữ cảnh xung quanh nó (đặc biệt hiệu quả cho các từ hiếm)?
   * *Đáp án:* **Skip-gram** (ngược lại với CBOW dùng các từ xung quanh để đoán từ trung tâm).
4. **Câu 4:** Một nhóm nghiên cứu muốn huấn luyện trước (Pre-train) một Foundation Model từ hàng tỷ trang văn bản thu thập trên Internet nhưng không có kinh phí thuê người gắn nhãn cho từng câu. Phương pháp học máy nào cho phép mô hình tự che đi các từ trong câu hoặc tự lấy từ tiếp theo làm nhãn mục tiêu để học?
   * *Đáp án:* **Self-Supervised Learning (Học tự giám sát)**.
5. **Câu 5:** Tại sao biểu diễn từ bằng **Static Word Embeddings (như Word2Vec)** lại gặp khó khăn khi xử lý câu văn: *"He went to the **bank** to deposit cash after walking along the river **bank**"*?
   * *Đáp án:* Vì Word2Vec chỉ gán một **vector tĩnh cố định duy nhất** cho từ `"bank"` bất kể ngữ cảnh, nên không thể phân biệt được hai nghĩa hoàn toàn khác nhau ("ngân hàng" và "bờ sông") của từ đa nghĩa (Polysemy) này — **contextualized embeddings** giúp biểu diễn cùng token khác nhau theo ngữ cảnh, nhưng không bảo đảm giải hết mọi trường hợp mơ hồ.
6. **Câu 6:** Trong quy tắc compute-optimal gần đúng của Chinchilla, khi đi tới một điểm trên đường scaling có số tham số $N$ và số token $D$ đều gấp đôi, compute huấn luyện thay đổi thế nào nếu $C\approx6ND$?
   * *Đáp án:* $C'=6(2N)(2D)=4C$. **Ngân sách phải tăng khoảng bốn lần**, không giữ nguyên. Ở ngân sách cố định, tăng N buộc giảm D theo mô hình xấp xỉ này; cần tìm phân bổ tối ưu, không thể đồng thời tăng đôi cả hai mà vẫn giữ C.
