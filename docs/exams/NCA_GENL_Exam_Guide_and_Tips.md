# NVIDIA Certified Associate (NCA-GENL): Cẩm nang Ôn thi & Bảng Tổng hợp

> [!IMPORTANT]
> Tài liệu gồm chiến thuật ôn thi và 10 bảng phản xạ nhanh. Các bộ 30 + 50 câu cũ được tách thành tài liệu tham khảo; đề 06–07 là đề tổng hợp từ Practice Exam 01–04.

> [!NOTE]
> **Scoring, đối chiếu 2026-12-07:** [NVIDIA Certification FAQ](https://www.nvidia.com/en-us/learn/certification/) nêu kết quả pass/fail. Các trang chính thức được kiểm tra trong lần này chưa xác nhận quy tắc “không trừ điểm câu sai”; không coi mẹo tự luyện hoặc mốc 70% của repo là quy tắc chấm thi thật.

---

## 1. Cấu trúc Kỳ thi, Chiến thuật Phân bổ Thời gian & 5 Miền Kiến thức Chính thức

> [!NOTE]
> **Thông số đối chiếu ngày 2026-12-02:** [Trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) công bố **50–60 câu trắc nghiệm, 1 giờ, tiếng Anh**. Đề 06–07 chọn 50 câu trong 60 phút theo tỷ trọng năm miền kiến thức.

```mermaid
flowchart LR
    subgraph Exam["Thông số Kỳ thi NCA-GENL"]
        direction TB
        I1["📋 Số lượng câu hỏi: 50–60 câu trắc nghiệm"]
        I2["⏱️ Thời gian làm bài: 60 phút (~1 phút / câu) | Thi trực tuyến có giám thị (Online Proctored)"]
        I3["💵 Lệ phí thi: $125 USD | Ngôn ngữ: Tiếng Anh | Hiệu lực: 2 năm kể từ ngày cấp"]
        I4["Scoring: đối chiếu hướng dẫn thi hiện hành<br/>Không suy quy tắc thi thật từ mốc tự luyện"]
    end

    subgraph Blueprint["5 Miền Kiến thức Chính thức (Official Blueprint Domains)"]
        direction TB
        D1["1. Core Machine Learning & AI Knowledge: 30% (~15-18 câu)<br/>(ML/DL, PCA/K-Means, Transformer, Attention Q/K/V, Tokenization, Diffusion, Activations)"]
        D2["2. Software Development: 24% (~12-14 câu)<br/>(Python APIs, Hugging Face, RAG Pipeline, NVIDIA NeMo, TensorRT-LLM, Triton, NIM, ONNX)"]
        D3["3. Experimentation: 22% (~11-13 câu)<br/>(Hypothesis/A-B/Ablation, Prompting, LoRA/QLoRA, Temp/Top-P, BLEU/ROUGE/F1/PPL, CV)"]
        D4["4. Data Analysis & Visualization: 14% (~7-8 câu)<br/>(EDA, Outliers/IQR, Missing Data, Charts, Imbalanced Data, Data Leakage, RAPIDS, Drift)"]
        D5["5. Trustworthy AI: 10% (~5-6 câu)<br/>(Hallucination, Bias, Prompt Injection, NeMo Guardrails/Colang, Confidential Computing, XAI)"]
    end

    Exam ==> Blueprint
```

### Chiến thuật Làm bài trong 60 Phút (Exam-Day Strategy):
1. **Quy tắc 45 Giây (Pass 1):** Đọc câu hỏi từ dưới lên (đọc câu hỏi cuối cùng trước khi đọc đoạn văn tình huống dài) để bắt từ khóa. Câu nào nhận diện được ngay qua **10 Bảng Phản Xạ Nhanh** dưới đây $\to$ Chọn ngay trong 30–45 giây.
2. **Đánh dấu Cờ (Flag for Review - Pass 2):** Nếu gặp câu hỏi tình huống dài hoặc phân vân giữa 2 đáp án quá 60 giây, hãy chọn tạm đáp án có cơ sở kỹ thuật tốt nhất, bấm **Flag** và đi tiếp ngay để đảm bảo hoàn thành toàn bộ đề thi. Dành 10–15 phút cuối quay lại giải quyết các câu gắn cờ.
3. **Mẹo loại trừ Đáp án Nhiễu (Distractors) thường gặp:**
   * Đáp án nào nói *"Triton là phần cứng GPU"* hoặc *"Triton dùng để huấn luyện mô hình"* $\to$ **Loại ngay** (Triton là phần mềm máy chủ suy luận).
   * Đáp án nào chỉ dựa vào *"Accuracy"* cho bài toán dữ liệu mất cân bằng nghiêm trọng (như gian lận 1%, bệnh hiếm 2%) $\to$ **Loại ngay** (hãy xét **Recall, Precision, F1-Score, PR-AUC** theo chi phí FP/FN).
   * Đáp án nào chọn *"Full Fine-Tuning"* hoặc *"Training from Scratch"* khi doanh nghiệp chỉ cần tra cứu tài liệu nội bộ cập nhật thường xuyên với ngân sách thấp và cần trích dẫn nguồn $\to$ **Ưu tiên chọn RAG!**

---

## 2. Mười Bảng Phản Xạ Nhanh ("Nhìn Từ Khóa – Chọn Đáp Án Chuẩn Kỹ Thuật")

### Bảng 1: Chọn Kiến trúc Transformer & Mô hình theo Bài toán (Module 4)
| Từ khóa bài toán trong đề thi | Kiến trúc phù hợp | Mô hình đại diện | Cơ chế cốt lõi |
| :--- | :--- | :--- | :--- |
| Phân loại văn bản, Phân tích cảm xúc (Sentiment), Lọc Spam, Trích xuất thực thể (**NER**), Tạo Vector Embedding & Reranker | **Encoder-only (Autoencoding)** | **BERT**, RoBERTa, DeBERTa, DistilBERT | Đọc hiểu ngữ cảnh **2 chiều (Bidirectional Self-Attention)** / Masked Language Modeling (MLM) |
| Sinh văn bản mở, Chatbot hội thoại, Trợ lý viết Code, Suy luận logic đa bước, AI Agents | **Decoder-only (Autoregressive)** | **GPT-4**, **LLaMA 3**, Claude, Mistral, **Nemotron** | Dự đoán từ tiếp theo **1 chiều từ trái sang phải (Masked Causal Self-Attention)** |
| **Dịch máy** giữa các ngôn ngữ (Translation), **Tóm tắt** văn bản dài thành ngắn (Abstractive Summarization) | **Encoder-Decoder (Seq2Seq)** | **T5**, **Flan-T5**, BART, mBART, NLLB | Encoder đọc hiểu toàn bộ chuỗi nguồn $\to$ Decoder sinh chuỗi đích mới qua **Cross-Attention** |
| Mô hình có tổng số tham số rất lớn nhưng chỉ kích hoạt một phần nhỏ tham số trên mỗi token để suy luận nhanh | **Mixture of Experts (MoE)** | **Mixtral 8x7B**, DeepSeek, GPT-4 | Mạng **Router / Gating Network** chọn kích hoạt **Top-K Experts (FFN)** cho từng token |

### Bảng 2: Chọn Độ đo Đánh giá (Evaluation Metrics) theo Tác vụ (Module 5, 6 & 7)
| Tác vụ AI cần đánh giá | Độ đo (Metric) chuẩn xác | Bản chất kỹ thuật cần nhớ |
| :--- | :--- | :--- |
| **Dịch máy (Machine Translation)** | **BLEU** | Thiên về **Precision** (Đếm tỷ lệ cụm từ n-grams trùng khớp chính xác với bản dịch mẫu). |
| **Tóm tắt văn bản (Text Summarization)** | **ROUGE** (ROUGE-1, ROUGE-2, ROUGE-L) | Thiên về **Recall** (Đo mức độ bao phủ, tránh bỏ sót các ý chính của văn bản gốc). |
| **Tương đồng Vector Cấp Câu vs. BERTScore vs. RAG** | **Cosine Similarity** (Sentence Vector) \| **BERTScore** (Token-level P/R/F1) \| **Recall@k, MRR, nDCG + Faithfulness & Answer Relevance** (RAG) | **Sentence Cosine Similarity** so sánh 2 vector đại diện toàn câu; **BERTScore** so khớp contextual embeddings ở **cấp token** để tính Precision/Recall/F1; còn đánh giá **RAG** phải đo cả Retrieval (`Recall@k`, `MRR`, `nDCG`) lẫn Generation (**Faithfulness & Answer Relevance**). |
| **Độ tự tin nội tại của LLM khi đoán từ tiếp theo** | **Perplexity (PPL)** ($= e^{\text{Loss}}$) | Perplexity **càng thấp (Lower is better)** $\to$ Mô hình gán xác suất càng cao cho tập văn bản kiểm thử. |
| **Phân loại trên dữ liệu mất cân bằng (Imbalanced Data)** | **Recall, Precision, F1-Score, PR-AUC** (và **ROC-AUC** kèm lưu ý) | Không dùng **Accuracy** đơn lẻ! Sợ bắt nhầm (Spam/FP cao) $\to$ ưu tiên **Precision**; Sợ bỏ lọt (Ung thư/Gian lận/FN cao) $\to$ ưu tiên **Recall**; Cân bằng cả hai $\to$ **F1-Score / PR-AUC**. |
| **Hồi quy dự đoán số thực liên tục (Giá nhà, Doanh thu)** | **MSE, RMSE, MAE, $R^2$** | **MSE/RMSE** phạt nặng các điểm sai số lớn (Outliers); **MAE** bền vững với Outliers hơn. |
| **Đánh giá mô hình trong quá trình Fine-Tuning** | **Validation Set Metrics / Loss** | Đo trên dữ liệu kiểm định độc lập để phát hiện sớm **Overfitting (Học vẹt)**. |
| **Đánh giá tốc độ phục vụ LLM trên Production** | **TTFT**, **ITL / TPOT**, **Throughput** | **TTFT:** Thời gian ra chữ đầu tiên (Prefill); **TPOT:** Thời gian giữa 2 chữ liên tiếp (Decode). |

### Bảng 3: Chọn Phương pháp Tùy biến Mô hình theo Ràng buộc (Module 3 & 6)
| Tình huống & Ràng buộc của Doanh nghiệp | Giải pháp Tùy biến Tối ưu | Có thay đổi Weights không? |
| :--- | :--- | :--- |
| Cần định hướng đầu ra nhanh nhất, chi phí thấp, chỉ cung cấp câu lệnh hoặc vài ví dụ mẫu | **Prompt Engineering** (Zero/One/Few-shot, CoT, ReAct, System Prompt) | **Không** |
| Cần trả lời dựa trên **tài liệu nội bộ cập nhật liên tục**, giảm ảo giác, có **trích dẫn nguồn**, chi phí thấp | **RAG (Retrieval-Augmented Generation)** + Vector DB + Chunking Overlap + Reranker | **Không** |
| Cần dạy mô hình **thuật ngữ chuyên ngành sâu**, thay đổi hẳn văn phong/cấu trúc đầu ra trên dữ liệu gán nhãn với ít VRAM | **PEFT: LoRA** (Đóng băng mô hình gốc $W_0$, chỉ train ma trận hạng thấp $A \times B$) | **Có** (Chỉ train một phần nhỏ tham số, thường từ một phần nhỏ của $1\%$ đến vài $\%$ tùy `r` và `target_modules`) |
| Giống LoRA nhưng chỉ có 1 GPU nhỏ, cần **nén thêm mô hình gốc xuống chuẩn 4-bit (`NF4`)** | **QLoRA (Quantized LoRA)** | **Có** (Huấn luyện Adapter trên nền mô hình gốc 4-bit) |
| Cần căn chỉnh LLM theo sở thích con người (Chosen vs Rejected) **mà không cần huấn luyện Reward Model riêng** | **DPO (Direct Preference Optimization)** (Thay thế gọn nhẹ cho RLHF + PPO) | **Có** |
| Cần truyền dạy tri thức từ một LLM lớn sang một **SLM nhỏ gọn** để chạy nhanh trên điện thoại/Edge | **Knowledge Distillation** (Mô hình **Teacher $\to$ Student**) | **Có** (Huấn luyện Student) |

### Bảng 4: Ánh xạ Thư viện CPU sang GPU với NVIDIA RAPIDS (Module 8)
| Tác vụ Khoa học Dữ liệu | Thư viện CPU | Thư viện GPU NVIDIA RAPIDS |
| :--- | :--- | :--- |
| Xử lý bảng dữ liệu **DataFrame** (lọc, ghép nối, nhóm, Regex) | `Pandas` | **`cuDF`** |
| Tính toán mảng đa chiều & đại số tuyến tính | `NumPy` | **`cuPy`** |
| Đọc/Ghi file CSV, Parquet, JSON trực tiếp vào VRAM | `PyArrow` / `Pandas I/O` | **`cuIO`** |
| Thuật toán Machine Learning cổ điển (K-Means, Random Forest, PCA, Regression) | `Scikit-learn` | **`cuML`** |
| Phân tích đồ thị mạng lưới quy mô lớn (PageRank, đường đi ngắn nhất) | `NetworkX` | **`cuGraph`** |
| Tìm kiếm Vector tương đồng tốc độ cao cho Vector DB / RAG | `FAISS (CPU)` / `HNSWLib` | **`cuVS` / `RAFT`** |

### Bảng 5: Phân biệt Bộ Công cụ Phần mềm & Phần cứng trong Hệ sinh thái NVIDIA (Module 8 & 9)
| Công cụ NVIDIA | Vai trò cốt lõi cần nhớ | Từ khóa nhận diện trong câu hỏi |
| :--- | :--- | :--- |
| **CUDA** | Nền tảng lập trình tính toán song song trên GPU | Cho phép C/C++/Python điều khiển trực tiếp các nhân GPU (Thread/Warp/Block/Grid); hỗ trợ cả bộ nhớ pageable và pinned (page-locked) cho DMA tốc độ cao. |
| **`nvidia-smi`** | Tiện ích dòng lệnh (CLI) giám sát GPU | Xem GPU Utilization %, VRAM usage (chẩn đoán OOM), nhiệt độ, công suất điện, PID. |
| **NVIDIA MIG** | Chia 1 GPU vật lý thành tối đa **7 thực thể GPU độc lập** (trên các dòng GPU trung tâm dữ liệu được hỗ trợ như A100/H100/B200) | Cách ly phần cứng (VRAM, Cache, SM) cho nhiều tác vụ nhỏ chạy chung 1 GPU; số lượng và cấu hình phụ thuộc vào từng mã GPU. |
| **Grace CPU** | CPU máy chủ **72 nhân Arm** của NVIDIA | Kết nối với GPU Hopper/Blackwell qua **NVLink-C2C (900 GB/s)**, bộ nhớ hợp nhất. |
| **NVIDIA TensorRT / TensorRT-LLM** | SDK/Trình biên dịch & Tối ưu hóa **Suy luận (Inference Optimizer)** | Gộp tầng (**Layer Fusion**), tối ưu độ chính xác (**FP16/BF16/FP8/INT8/INT4**), **In-flight Batching**, **PagedAttention**. |
| **ONNX** | Định dạng chuẩn mở trung gian giữa các Framework | Hỗ trợ tính tương thích (**Interoperability**) khi các toán tử/opset được Runtime đích hỗ trợ; cần kiểm thử lại sai số và độ trễ sau khi xuất. |
| **NVIDIA NeMo** | Framework xây dựng, huấn luyện & tùy biến **LLM / GenAI** | **Curator** (làm sạch/dedupe data), **Megatron** (train phân tán), **Customizer** (LoRA/SFT/DPO), **Retriever** (RAG), **Evaluator**. |
| **NVIDIA Triton** | **Phần mềm Máy chủ Suy luận (Inference Server)** | Phục vụ mô hình qua **HTTP/gRPC**, hỗ trợ **đa framework**, chạy cả GPU & CPU, có **Dynamic Batching** & **Concurrent Execution**. |
| **NVIDIA NIM** | **Container Microservices suy luận đóng gói sẵn** | Đóng gói sẵn Model + Engine suy luận tối ưu (như TensorRT-LLM/Triton) + **REST API tương thích chuẩn OpenAI cho các endpoint hỗ trợ**. |
| **NVIDIA Base Command** | Nền tảng quản trị & điều phối cụm huấn luyện AI lớn | Lập lịch job (Slurm/K8s), phân bổ tài nguyên GPU, giám sát cụm DGX SuperPOD. |
| **NVIDIA NGC** | Kho lưu trữ **Docker Containers & Pre-trained Models** | Tải container đã đóng gói sẵn CUDA, Driver, Framework tối ưu hóa. |
| **GPU Operator** | Quản lý tự động GPU trên cụm **Kubernetes (K8s)** | Tự động cài Driver, Container Toolkit, Device Plugin cho các node K8s. |
| **Confidential Computing** | Bảo mật dữ liệu cấp độ **Phần cứng GPU (Hopper/Blackwell)** | Bảo vệ dữ liệu và mô hình đang xử lý (**Data in Use**) trong **Hardware-based TEE** theo mô hình mối đe dọa xác định (kết hợp xác thực từ xa và quản lý khóa). |
| **NeMo Guardrails** | Bộ lọc rào chắn **An toàn cho ứng dụng LLM (Safety)** | **5 loại Rails (Input/Dialog/Retrieval/Execution/Output)**, ngôn ngữ **Colang**, kết hợp bộ phân loại ngữ nghĩa/Embedding. |
| **NVIDIA Garak** | Công cụ quét lỗ hổng LLM tự động (**Red Teaming**) | Tự động bắn các câu lệnh tấn công (Prompt Injection, Jailbreak) để kiểm tra độ an toàn của LLM. |

### Bảng 6: Hạ tầng Mạng, Song song hóa & Lưu trữ trong AI Data Center (Module 1)
| Thành phần Hạ tầng | Giải pháp Chuẩn cho AI | Lý do chọn |
| :--- | :--- | :--- |
| **Kết nối GPU trong cùng 1 máy chủ (Intra-node)** | **NVLink & NVSwitch** | Băng thông cực đại (900 GB/s – 1.8 TB/s) nối trực tiếp giữa các GPU trong cùng 1 node (phù hợp cho **Tensor Parallelism**). |
| **Mạng liên kết giữa các máy chủ GPU (Inter-node)** | **InfiniBand (hoặc Spectrum-X) + GPUDirect RDMA** | GPU giữa các máy chủ đọc/ghi trực tiếp vào VRAM của nhau qua mạng, giảm trung gian qua CPU, độ trễ micro-giây. |
| **Lưu trữ dữ liệu đang Train tốc độ cao** | **Local NVMe SSD + GPUDirect Storage (GDS)** | Đường truyền DMA thẳng từ ổ cứng NVMe/Parallel FS vào VRAM GPU không qua CPU Bounce Buffer. |
| **Lưu trữ dữ liệu Train dùng chung cho cụm trăm Node** | **Parallel File System** (Lustre, GPFS, WEKA) | Cho phép hàng trăm máy chủ GPU đọc/ghi song song cùng lúc hạn chế nghẽn cổ chai. |
| **Lưu trữ Code, Scripts, Configs nhẹ** | **NFS (Network File System)** | Chia sẻ file cấu hình và mã nguồn đơn giản qua mạng. |
| **Lưu trữ Raw Data, Backups, Checkpoints cũ dài hạn** | **Object Storage** (AWS S3, GCS, Ceph) | Dung lượng mở rộng linh hoạt, chi phí lưu trữ Cold Data thấp. |

### Bảng 7: Phân biệt các Định dạng Số học (Numerical Precisions) trong AI (Module 1 & 7)
| Định dạng | Số Bit | Đặc điểm nhận diện cốt lõi trong đề thi |
| :--- | :---: | :--- |
| **`FP32`** | 32-bit | Độ chính xác đơn chuẩn truyền thống (4 bytes/param); tốn nhiều VRAM nhất. |
| **`TF32`** | 19-bit | Định dạng mặc định trên Tensor Cores (từ Ampere A100) giúp tăng tốc phép nhân ma trận FP32 tự động. |
| **`FP16`** | 16-bit | Giảm 50% VRAM so với FP32 nhưng chỉ có 5-bit số mũ nên dải giá trị hẹp, dễ bị tràn số dưới/trên (Underflow/Overflow), thường cần Loss Scaling. |
| **`BF16` (Bfloat16)** | 16-bit | **Rất phổ biến để huấn luyện LLM!** Có **8-bit số mũ giống `FP32`** nên dải động rộng hơn hẳn `FP16`, giảm đáng kể nguy cơ tràn số đạo hàm (dù độ chính xác phần định trị 7-bit thấp hơn `FP16` và các phép cộng tích lũy nhạy cảm vẫn thường giữ ở `FP32`). |
| **`FP8`** | 8-bit | Được tăng tốc bởi **Transformer Engine** trên GPU **Hopper (H100)** và **Blackwell (B200)**, tăng thông lượng tính toán so với 16-bit. |
| **`INT8` / `INT4` (`NF4`)** | 8 / 4-bit | Chuẩn **Lượng tử hóa (Quantization)** để giảm dung lượng bộ nhớ (khoảng $4\times$–$8\times$ so với `FP32` cho các trọng số được lượng tử hóa) hoặc dùng trong **QLoRA (`NF4`)**. |

### Bảng 8: Chẩn đoán & Khắc phục Lỗi Huấn luyện Mạng Nơ-ron (Module 2, 7 & 10)
| Triệu chứng gặp phải khi Train | Chẩn đoán Bệnh | Hướng xử lý chuẩn kỹ thuật |
| :--- | :--- | :--- |
| `Training Loss` rất thấp ($\approx 0$), nhưng `Validation Loss` tăng vọt cao | **Overfitting (Học vẹt / High Variance)** | Thêm dữ liệu, **Data Augmentation**, bật **Dropout**, thêm **L2 Weight Decay**, kích hoạt **Early Stopping**. |
| Cả `Training Loss` và `Validation Loss` đều rất cao, không giảm | **Underfitting (Học chưa tới / High Bias)** | Tăng dung lượng mô hình (thêm tầng/tham số), huấn luyện thêm **Epochs**, giảm bớt Regularization, bổ sung đặc trưng. |
| Hàm `Loss` dao động mạnh hoặc biến thành `NaN` ngay đầu buổi train | **Learning Rate quá cao** hoặc **Exploding Gradients** | **Giảm Learning Rate**, dùng **Learning Rate Warmup**, áp dụng **Gradient Clipping** và **Layer Normalization**. |
| Các tầng đầu tiên của mạng sâu không cập nhật được trọng số (đạo hàm $\approx 0$) | **Vanishing Gradients (Triệt tiêu đạo hàm)** | Đổi hàm kích hoạt bão hòa (Sigmoid) sang **ReLU / GELU / SwiGLU** và thêm **Skip / Residual Connections ($y = F(x) + x$)**. |
| Mô hình chạy tốt lúc mới deploy nhưng giảm dần độ chính xác sau 6 tháng | **Data Drift** (đầu vào đổi) hoặc **Concept Drift** (quy luật đổi) | Thiết lập **Continuous Monitoring** và huấn luyện lại định kỳ (**Retraining / Continuous Learning**) trên dữ liệu mới. |

### Bảng 9: Phân loại Thuật toán ML Cổ điển & Hàm Kích hoạt / Hàm Mất mát (Module 2 & 10)
| Thành phần / Thuật toán | Phân loại & Chức năng cần nhớ |
| :--- | :--- |
| **PCA (Principal Component Analysis)** | **Unsupervised Learning $\to$ Giảm chiều dữ liệu (Dimensionality Reduction):** Nén nhiều cột đặc trưng xuống các thành phần chính giữ nhiều phương sai nhất. |
| **K-Means & DBSCAN** | **Unsupervised Learning $\to$ Phân cụm (Clustering):** Chia dữ liệu không nhãn thành các nhóm tương đồng (DBSCAN nhận diện được cụm hình dạng bất kỳ và điểm nhiễu Outlier). |
| **Linear Regression + MSE Loss** | **Supervised Learning $\to$ Hồi quy (Regression):** Dự đoán con số thực liên tục (giá nhà, doanh thu). |
| **Logistic Regression + Sigmoid + Cross-Entropy** | **Supervised Learning $\to$ Phân loại nhị phân (Binary Classification):** Đầu ra xác suất thuộc lớp $(0, 1)$. |
| **Random Forest (Bagging)** | Huấn luyện nhiều cây quyết định **song song độc lập** $\to$ Giảm phương sai (**Reduce Variance / Giảm Overfitting**). |
| **XGBoost / Gradient Boosting (Boosting)** | Huấn luyện các cây quyết định **nối tiếp tuần tự** (cây sau sửa lỗi cây trước) $\to$ Giảm độ chệch (**Reduce Bias**). |
| **ReLU / GELU / SwiGLU** | Hàm kích hoạt đặt ở **Tầng ẩn (Hidden Layers)** giúp tính toán hiệu quả và giảm Vanishing Gradients. |
| **Softmax + Cross-Entropy Loss** | Đặt ở **Tầng đầu ra (Output Layer)** của phân loại đa lớp và dự đoán phân phối xác suất từ vựng trong **LLM**. |

### Bảng 10: Thiết kế Thực nghiệm, Trực quan hóa Dữ liệu & Chống Rò rỉ Dữ liệu (Module 11)
| Chủ đề / Tình huống trong đề thi | Nguyên tắc Kỹ thuật Cốt lõi | Bẫy thường gặp cần tránh |
| :--- | :--- | :--- |
| **Kiểm định giả thuyết & A/B Testing** | Đặt **$H_0$** (không có khác biệt), **$H_1$** (có cải thiện), giữ cố định các biến ngoại lai (**Confounding Variables**), chỉ thay đổi **1 biến độc lập** khi so với **Baseline / Control**. | Thay đổi cùng lúc cả Prompt, Retriever lẫn Model rồi kết luận do Model tốt hơn; hoặc chỉ nhìn $p < 0.05$ mà bỏ qua **Practical Significance** (độ trễ, chi phí). |
| **Ablation Study (Nghiên cứu loại bỏ)** | Gỡ bỏ từng thành phần một (VD: tắt Reranker, tắt Hybrid Search) để đo đóng góp thực tế của thành phần đó. | Thêm/bớt nhiều mô-đun cùng lúc khiến không biết thành phần nào tạo ra cải thiện. |
| **Thống kê mô tả khi dữ liệu lệch (Skewed) / có Outliers** | Dùng **Median (Trung vị)** và **IQR ($Q_3 - Q_1$)** cùng biểu đồ **Box Plot** (cận râu chuẩn: $[Q_1 - 1.5 \times \text{IQR}, Q_3 + 1.5 \times \text{IQR}]$). | Dùng **Mean (Trung bình cộng)** làm đại diện cho độ trễ API hoặc thu nhập khi có vài điểm cực đoan kéo lệch. |
| **Chọn biểu đồ trực quan hóa** | Phân phối 1 biến: **Histogram**; So sánh trung vị & Outliers nhiều nhóm: **Box Plot**; Quan hệ 2 biến số: **Scatter Plot**; Ma trận tương quan / Confusion Matrix / Attention: **Heatmap**. | Nhầm lẫn **Correlation (Tương quan)** trên Scatter Plot/Heatmap thành **Causation (Nhân quả)** hoặc bỏ qua **Simpson's Paradox**. |
| **Chống Data Leakage trong Tiền xử lý & Cross-Validation** | Luôn chia **Train / Val / Test TRƯỚC**, sau đó chỉ `.fit()` bộ `StandardScaler` / `Imputer` / `Tokenizer` trên **Train** (hoặc bọc trong `sklearn.pipeline.Pipeline`). | Gọi `scaler.fit_transform(X)` hoặc chạy **SMOTE** trên toàn bộ tập dữ liệu trước khi `train_test_split` / `cross_val_score`. |
| **Chia dữ liệu Thời gian & Theo nhóm thực thể** | Chuỗi thời gian $\to$ **Time-based Split** (`TimeSeriesSplit`); Nhiều mẫu cùng 1 bệnh nhân/user $\to$ **Group Split** (`GroupKFold`). | Dùng `random_state` chia ngẫu nhiên làm rò rỉ tương lai vào quá khứ hoặc cùng 1 bệnh nhân nằm ở cả Train và Test. |

---

## 3. Câu hỏi tham khảo bổ sung

Bộ câu hỏi cũ đã được tách riêng để phân biệt với các đề Practice:

- [30 câu hỏi tham khảo luyện nhanh](./references/nca-genl-reference-30.md).
- [50 câu hỏi tham khảo Blueprint và giải thích](./references/nca-genl-reference-50.md).

Ưu tiên [đề 06](./nca-genl-practice-06.md) và [đề 07](./nca-genl-practice-07.md) để thi thử 50 câu / 60 phút từ nguồn đề 01–04.

---

## 4. Mẫu Nhật Ký Lỗi Sai Khi Luyện Đề (Mistake Log Template)

> [!TIP]
> **Cách sử dụng hiệu quả nhất:** Mỗi khi bạn làm sai một câu trong đề Practice hoặc bộ câu hỏi tham khảo (hoặc chọn đúng nhưng còn phân vân giữa 2 phương án), hãy ghi lại vào bảng dưới đây. Việc viết rõ **"Giả định sai của bản thân (Wrong Assumption)"** và đối chiếu với **"Quy tắc kỹ thuật chuẩn (Correct Rule)"** giúp tránh lặp lại cùng một bẫy trong phòng thi thật. Các số bài ví dụ bên dưới thuộc [bộ 50 câu tham khảo](./references/nca-genl-reference-50.md).

| Câu số (`Question #`) | Miền kiến thức / Chủ đề (`Domain / Topic`) | Giả định sai của tôi khi làm bài (`My Wrong Assumption`) | Quy tắc kỹ thuật chuẩn cần nhớ (`Correct Technical Rule`) | Tài liệu / Module tham chiếu (`Primary Reference`) |
| :---: | :--- | :--- | :--- | :--- |
| *VD: Bài 41* | *Data Analysis — Imbalanced Data Metrics* | *Nghĩ rằng `ROC-AUC = 0.96` là đủ tốt cho dữ liệu gian lận $0.1\%$* | *Khi lớp dương tính cực hiếm, số lượng `TN` quá lớn làm `FPR` nhỏ giả tạo khiến `ROC-AUC` quá lạc quan; cần ưu tiên xem **`PR-AUC` (Precision-Recall Curve)** và chọn ngưỡng theo chi phí `FN` (Recall) vs. `FP` (Precision).* | *[Module 05](../modules/Module_05_Model_Selection.md) & [Module 11](../modules/Module_11_Experiment_Design_and_Data_Visualization.md)* |
| *VD: Bài 42* | *Experimentation / Data Analysis — Data Leakage* | *Chạy `StandardScaler` và `SMOTE` trên toàn bộ bảng `X` trước rồi mới gọi `cross_val_score`* | *Mọi bước học tham số thống kê (`Scaler`, `Imputer`, `PCA`, `Tokenizer`) và `SMOTE` chỉ được `.fit()` trên **Training Fold** (qua `Pipeline`). Tập Validation/Test phải giữ nguyên phân phối thực tế.* | *[Module 11](../modules/Module_11_Experiment_Design_and_Data_Visualization.md) — Mục 3* |
| *VD: Bài 4* | *Core ML & AI — Transformer Training vs. Inference* | *Nghĩ rằng Transformer luôn chạy song song ở cả bước sinh từng chữ lúc Inference* | *Transformer tính song song toàn bộ vị trí token **trong lúc Training** (và pha Prefill), nhưng pha **Autoregressive Decoding** vẫn sinh tuần tự từng token một và thường bị giới hạn bởi băng thông VRAM (KV Cache + Weights).* | *[Module 03](../modules/Module_03_Generative_AI_and_LLM.md) & [Module 04](../modules/Module_04_Transformer_Architecture.md)* |
| *VD: Bài 46* | *Trustworthy AI — RAG Security* | *Nghĩ rằng RAG tự động an toàn vì chỉ đọc tài liệu nội bộ và đặt `temperature=0`* | *RAG cần **Document-level ACLs** tại bước truy vấn Vector DB để chống lộ dữ liệu nhạy cảm giữa các cấp nhân sự, và cần **Retrieval/Execution Rails** để chống **Indirect Prompt Injection** cài trong tài liệu.* | *[Module 06](../modules/Module_06_Model_Customization.md) & [Module 09](../modules/Module_09_Ethical_AI.md)* |
| `...` | `...` | `...` | `...` | `...` |
