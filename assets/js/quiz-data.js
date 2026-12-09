        // High-Yield Flashcards Data
        const FLASHCARDS_DATA = [
            { cat: "Module 01", q: "Sự khác nhau cốt lõi giữa NVLink, GPUDirect RDMA và GPUDirect Storage (GDS)?", a: "• NVLink: Nối các GPU trong CÙNG 1 máy chủ (Intra-node).\n• GPUDirect RDMA (+ InfiniBand): Truyền VRAM-to-VRAM giữa các máy chủ KHÁC NHAU qua mạng giảm trung gian CPU.\n• GPUDirect Storage (GDS): Truyền DMA thẳng từ ổ cứng NVMe/Parallel FS vào GPU VRAM không qua CPU Bounce Buffer." },
            { cat: "Module 01", q: "Khi 1 tầng đơn lẻ (single layer) của LLM quá lớn không vừa 1 GPU, phải dùng chiến lược song song nào?", a: "Tensor Parallelism (Intra-layer Parallelism) — cắt ma trận trọng số của cùng 1 tầng ra nhiều GPU trong cùng 1 node qua NVLink." },
            { cat: "Module 01", q: "Tại sao chuẩn số học BF16 (Bfloat16) được ưa chuộng hơn FP16 khi huấn luyện LLM?", a: "Vì BF16 giữ nguyên 8-bit phần số mũ (Exponent) giống FP32 nên có dải động rộng hơn hẳn FP16 (5-bit mũ), giảm đáng kể nguy cơ tràn số đạo hàm (Overflow/Underflow) dù chỉ có 7-bit định trị." },
            { cat: "Module 02", q: "Phân biệt PCA và K-Means / DBSCAN trong Học không giám sát (Unsupervised Learning)?", a: "• PCA: Giảm chiều dữ liệu (nén nhiều cột đặc trưng xuống các thành phần chính giữ nhiều phương sai nhất).\n• K-Means: Phân cụm theo tâm K cụm.\n• DBSCAN: Phân cụm theo mật độ, tự phát hiện điểm nhiễu (Outliers)." },
            { cat: "Module 02", q: "Phân biệt Random Forest (Bagging) và XGBoost (Boosting)?", a: "• Random Forest (Bagging): Huấn luyện nhiều cây quyết định SONG SONG độc lập -> Giảm Variance (Chống Overfitting).\n• XGBoost (Boosting): Huấn luyện các cây NỐI TIẾP tuần tự sửa lỗi cây trước -> Giảm Bias." },
            { cat: "Module 03", q: "Phân biệt tính song song của Transformer khi Huấn luyện (Training) vs. khi Suy luận (Autoregressive Decoding)?", a: "• Khi Training: Toàn bộ chuỗi token đã biết nên Self-Attention tính SONG SONG qua mọi vị trí token.\n• Khi Autoregressive Decoding: Phải sinh TUẦN TỰ từng token một và đọc lại trọng số + KV Cache từ VRAM." },
            { cat: "Module 03", q: "Lợi thế kỹ thuật lớn nhất của DPO so với RLHF (PPO) ở giai đoạn Alignment là gì?", a: "DPO tối ưu trực tiếp trên cặp (Chosen vs Rejected) bằng hàm loss phân loại mà KHÔNG cần huấn luyện Reward Model riêng biệt và không cần vòng lặp Reinforcement Learning phức tạp." },
            { cat: "Module 04", q: "Khi nào chọn Encoder-only (BERT) vs Decoder-only (GPT/LLaMA) vs Encoder-Decoder (T5)?", a: "• Encoder-only (BERT): Đọc hiểu 2 chiều -> Phân loại cảm xúc, Lọc Spam, NER, tạo Vector Embedding & Reranker.\n• Decoder-only (GPT/LLaMA/Nemotron): Sinh văn bản 1 chiều -> Chatbot, Code, Suy luận.\n• Encoder-Decoder (T5/BART): Dịch máy (Translation) & Tóm tắt (Summarization)." },
            { cat: "Module 04", q: "Đặt Temperature = 0 (Greedy Decoding) có đảm bảo 100% đầu ra LLM luôn đúng sự thật và an toàn không?", a: "KHÔNG! Temperature = 0 chỉ giảm tính ngẫu nhiên khi chọn token. Khi sinh Code/SQL/JSON trên Production vẫn bắt buộc phải kiểm tra Schema (Pydantic), phân quyền DB tối thiểu và chạy Unit Tests." },
            { cat: "Module 05", q: "Đánh giá hệ thống RAG toàn trình cần những nhóm độ đo nào ngoài Cosine Similarity?", a: "• Cosine Similarity chỉ đo độ gần giữa 2 vector nhúng.\n• Đánh giá RAG toàn trình cần: Retrieval (Recall@k, Precision@k, MRR, nDCG) + Generation (Faithfulness/Groundedness & Answer Relevance/Correctness)." },
            { cat: "Module 05", q: "Bài toán dữ liệu mất cân bằng (Imbalanced Data: 2% bệnh / 0.1% gian lận) nên chọn độ đo nào?", a: "Không dùng Accuracy đơn lẻ! Chọn theo chi phí sai lầm: sợ bỏ lọt (FN) -> tối ưu Recall; sợ bắt nhầm (FP) -> tối ưu Precision; kết hợp F1-Score và đường cong Precision-Recall (PR-AUC)." },
            { cat: "Module 06", q: "Khi nào doanh nghiệp nên chọn RAG thay vì Fine-Tuning (LoRA)?", a: "• Chọn RAG: Khi dữ liệu nội bộ cập nhật liên tục, cần trích dẫn nguồn rõ ràng để giảm ảo giác và không muốn tốn chi phí cập nhật trọng số.\n• Chọn LoRA/PEFT: Khi cần dạy mô hình văn phong mới, định dạng đầu ra đặc thù hoặc thuật ngữ chuyên ngành sâu." },
            { cat: "Module 06", q: "QLoRA khác gì với LoRA tiêu chuẩn và tỷ lệ tham số của LoRA phụ thuộc vào đâu?", a: "• QLoRA lượng tử hóa mô hình gốc đóng băng xuống 4-bit NormalFloat (NF4) trước khi gắn Adapter LoRA.\n• Tỷ lệ tham số huấn luyện của LoRA phụ thuộc vào bậc rank (r) và số lớp trong target_modules (thường từ <1% đến vài %)." },
            { cat: "Module 07", q: "Phân biệt Data Drift và Concept Drift sau khi triển khai mô hình lên Production?", a: "• Data Drift (Feature Drift): Phân phối dữ liệu đầu vào P(X) thay đổi (VD: người dùng dùng từ lóng mới).\n• Concept Drift: Mối quan hệ bản chất giữa đầu vào và đầu ra P(Y|X) thay đổi (VD: lạm phát làm thay đổi hành vi vỡ nợ)." },
            { cat: "Module 08", q: "Đọc nhanh bảng ánh xạ thư viện CPU sang GPU của NVIDIA RAPIDS!", a: "• Pandas -> cuDF (DataFrame)\n• NumPy -> cuPy (Mảng đa chiều)\n• Scikit-learn -> cuML (Machine Learning)\n• NetworkX -> cuGraph (Đồ thị)\n• FAISS -> cuVS (Vector Search)" },
            { cat: "Module 08", q: "Phân biệt rõ TensorRT-LLM, Triton Inference Server và NVIDIA NIM?", a: "• TensorRT-LLM: SDK/Trình biên dịch tối ưu hóa suy luận LLM (Layer Fusion, FP8/INT8, PagedAttention, In-flight Batching).\n• Triton: Phần mềm máy chủ phục vụ suy luận đa framework (HTTP/gRPC, Dynamic Batching).\n• NVIDIA NIM: Container đóng gói sẵn Model + Engine tối ưu + REST API tương thích chuẩn OpenAI cho các endpoint hỗ trợ." },
            { cat: "Module 09", q: "Phân biệt NVIDIA Confidential Computing và NVIDIA NeMo Guardrails?", a: "• Confidential Computing: Bảo mật cấp PHẦN CỨNG GPU (Hopper/Blackwell TEE) bảo vệ dữ liệu đang xử lý (Data in Use) theo mô hình mối đe dọa xác định.\n• NeMo Guardrails: Rào chắn PHẦN MỀM (5 loại Rails: Input, Dialog, Retrieval, Execution, Output với Colang) giúp kiểm soát an toàn ứng dụng LLM." },
            { cat: "Module 10", q: "Nguyên nhân và cách khắc phục Vanishing Gradients vs. Exploding Gradients?", a: "• Vanishing Gradients (Đạo hàm -> 0 ở tầng đầu): Đổi Sigmoid sang ReLU/GELU/SwiGLU và thêm Skip Connections (ResNet).\n• Exploding Gradients (Đạo hàm bùng nổ -> Loss NaN): Áp dụng Gradient Clipping, giảm Learning Rate và dùng LayerNorm." },
            { cat: "Module 11", q: "Phân biệt Ablation Study, Confounding Variable và Practical Significance trong Thực nghiệm AI?", a: "• Ablation Study: Gỡ bỏ từng thành phần một để đo đóng góp thực tế của nó.\n• Confounding Variable: Biến ngoại lai gây nhiễu cần giữ cố định giữa Control và Treatment.\n• Practical Significance: Cải thiện có đáng kể về mặt kỹ thuật/chi phí/độ trễ thực tế hay không (chứ không chỉ nhìn p-value < 0.05)." },
            { cat: "Module 11", q: "Khi nào dùng Histogram, Box Plot, Scatter Plot, Heatmap và cách chống Data Leakage khi dùng Scaler/SMOTE?", a: "• Histogram: Phân phối 1 biến | Box Plot: Median, IQR & Outliers | Scatter: Tương quan 2 biến | Heatmap: Ma trận.\n• Chống Data Leakage: Luôn chia Train/Val/Test TRƯỚC; chỉ fit Scaler/Imputer và chạy SMOTE bên trong Training Fold (qua Pipeline)." }
        ];


        // Source: docs/exams/nca-genl-practice-01.json (independent practice material).
        const PRACTICE_01_DATA = [
    {
        "id":  "GENL-P01-001",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Supervised learning",
        "question":  "A team trains a model using customer messages paired with manually assigned intent labels. Which learning paradigm is being used?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Reinforcement learning",
                            "explanation":  "Learning is driven by rewards from interactions."
                        },
                        {
                            "id":  "B",
                            "text":  "Unsupervised learning",
                            "explanation":  "No target labels are required."
                        },
                        {
                            "id":  "C",
                            "text":  "Self-supervised learning",
                            "explanation":  "Targets are derived from the data itself."
                        },
                        {
                            "id":  "D",
                            "text":  "Supervised learning",
                            "explanation":  "The target labels guide training."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The target labels guide training."
    },
    {
        "id":  "GENL-P01-002",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Clustering",
        "question":  "A retailer wants to discover customer groups without predefined segment labels. Which technique is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Supervised classification",
                            "explanation":  "It requires predefined classes."
                        },
                        {
                            "id":  "B",
                            "text":  "Linear regression",
                            "explanation":  "It predicts continuous targets."
                        },
                        {
                            "id":  "C",
                            "text":  "K-means clustering",
                            "explanation":  "It groups observations by similarity without labels."
                        },
                        {
                            "id":  "D",
                            "text":  "Logistic regression",
                            "explanation":  "It learns from labeled targets."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It groups observations by similarity without labels."
    },
    {
        "id":  "GENL-P01-003",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Self-supervised learning",
        "question":  "An LLM learns to predict the next token from raw text without manually annotated labels. What best describes this training objective?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Reinforcement learning",
                            "explanation":  "No reward-driven interaction is specified."
                        },
                        {
                            "id":  "B",
                            "text":  "Human-supervised classification",
                            "explanation":  "Manually assigned class labels are not needed."
                        },
                        {
                            "id":  "C",
                            "text":  "Clustering",
                            "explanation":  "It does not predict next tokens."
                        },
                        {
                            "id":  "D",
                            "text":  "Self-supervised learning",
                            "explanation":  "The text itself supplies prediction targets."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The text itself supplies prediction targets."
    },
    {
        "id":  "GENL-P01-004",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Transformer",
        "question":  "Which Transformer component prevents a decoder-only language model from attending to future tokens during training?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Token embedding",
                            "explanation":  "It represents token identities."
                        },
                        {
                            "id":  "B",
                            "text":  "Layer normalization",
                            "explanation":  "It normalizes activations."
                        },
                        {
                            "id":  "C",
                            "text":  "Causal attention mask",
                            "explanation":  "It blocks attention to subsequent positions."
                        },
                        {
                            "id":  "D",
                            "text":  "Output projection",
                            "explanation":  "It maps hidden states to vocabulary logits."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It blocks attention to subsequent positions."
    },
    {
        "id":  "GENL-P01-005",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Embeddings",
        "question":  "What makes dense text embeddings useful for semantic search?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "They preserve every word in its original order exactly",
                            "explanation":  "Dense embeddings do not guarantee lossless reconstruction."
                        },
                        {
                            "id":  "B",
                            "text":  "They eliminate the need for a similarity metric",
                            "explanation":  "Retrieval still requires a ranking or similarity method."
                        },
                        {
                            "id":  "C",
                            "text":  "They always assign identical vectors to paraphrases",
                            "explanation":  "Similarity does not require identical vectors."
                        },
                        {
                            "id":  "D",
                            "text":  "Semantically related texts can have nearby vector representations",
                            "explanation":  "Embedding models can encode meaning beyond exact word matches."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Embedding models can encode meaning beyond exact word matches."
    },
    {
        "id":  "GENL-P01-006",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "RAG",
        "question":  "A chatbot must answer questions about policies that change weekly without retraining its language model. Which approach is most suitable?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the number of pretraining epochs",
                            "explanation":  "This does not automatically supply current policies."
                        },
                        {
                            "id":  "B",
                            "text":  "Use a larger tokenizer vocabulary",
                            "explanation":  "Vocabulary size does not provide current facts."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase temperature",
                            "explanation":  "Sampling diversity does not update knowledge."
                        },
                        {
                            "id":  "D",
                            "text":  "Retrieve current policy passages and include them in the prompt",
                            "explanation":  "RAG supplies updated external evidence at inference time."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "RAG supplies updated external evidence at inference time."
    },
    {
        "id":  "GENL-P01-007",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Few-shot prompting",
        "question":  "An engineer adds three labeled examples to a prompt before asking the model to classify a new message. Which method is used?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning",
                            "explanation":  "No parameters are updated."
                        },
                        {
                            "id":  "B",
                            "text":  "Zero-shot prompting",
                            "explanation":  "Zero-shot uses no demonstrations."
                        },
                        {
                            "id":  "C",
                            "text":  "Few-shot prompting",
                            "explanation":  "Multiple demonstrations are supplied in context."
                        },
                        {
                            "id":  "D",
                            "text":  "Knowledge distillation",
                            "explanation":  "No student is trained from a teacher."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Multiple demonstrations are supplied in context."
    },
    {
        "id":  "GENL-P01-008",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "LoRA",
        "question":  "A team needs to adapt a pretrained LLM using less trainable parameter memory than full fine-tuning. Which method is most appropriate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning",
                            "explanation":  "It updates the base model parameters."
                        },
                        {
                            "id":  "B",
                            "text":  "Document chunking",
                            "explanation":  "It prepares retrieval content rather than adapting weights."
                        },
                        {
                            "id":  "C",
                            "text":  "LoRA",
                            "explanation":  "Low-rank trainable updates adapt a largely frozen base model."
                        },
                        {
                            "id":  "D",
                            "text":  "Greedy decoding",
                            "explanation":  "It selects output tokens without training."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Low-rank trainable updates adapt a largely frozen base model."
    },
    {
        "id":  "GENL-P01-009",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Cross-validation",
        "question":  "Why is k-fold cross-validation useful when comparing models on a limited labeled dataset?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "It evaluates models across multiple train-validation partitions",
                            "explanation":  "This reduces dependence on a single split."
                        },
                        {
                            "id":  "B",
                            "text":  "It removes the need for training",
                            "explanation":  "Each fold requires fitting a model."
                        },
                        {
                            "id":  "C",
                            "text":  "It guarantees zero overfitting",
                            "explanation":  "No validation method guarantees this."
                        },
                        {
                            "id":  "D",
                            "text":  "It makes the final test set part of every training fold",
                            "explanation":  "A held-out test set should remain separate."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "This reduces dependence on a single split."
    },
    {
        "id":  "GENL-P01-010",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Architecture",
        "question":  "Which architecture is most directly designed for autoregressive next-token generation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "K-means model",
                            "explanation":  "It clusters vectors."
                        },
                        {
                            "id":  "B",
                            "text":  "Principal component analysis",
                            "explanation":  "It reduces dimensions."
                        },
                        {
                            "id":  "C",
                            "text":  "Decoder-only Transformer with causal self-attention",
                            "explanation":  "It predicts subsequent tokens using preceding context."
                        },
                        {
                            "id":  "D",
                            "text":  "Encoder-only Transformer with bidirectional attention",
                            "explanation":  "It is commonly used for representation tasks."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It predicts subsequent tokens using preceding context."
    },
    {
        "id":  "GENL-P01-011",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Tokenization",
        "question":  "What is the distinction between token IDs and token embeddings?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Embeddings are the original text strings",
                            "explanation":  "They are numerical vectors."
                        },
                        {
                            "id":  "B",
                            "text":  "IDs and embeddings are always identical",
                            "explanation":  "They have different representations."
                        },
                        {
                            "id":  "C",
                            "text":  "Token IDs are probability distributions",
                            "explanation":  "IDs are discrete identifiers."
                        },
                        {
                            "id":  "D",
                            "text":  "IDs identify vocabulary entries; embeddings are dense vectors",
                            "explanation":  "An embedding lookup maps discrete IDs to continuous representations."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "An embedding lookup maps discrete IDs to continuous representations."
    },
    {
        "id":  "GENL-P01-012",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Prompt design",
        "question":  "A model must generate a response using four specified JSON fields. Which prompt change is most useful?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the training batch size",
                            "explanation":  "This is unrelated to inference-time prompting."
                        },
                        {
                            "id":  "B",
                            "text":  "Remove field names from instructions",
                            "explanation":  "This removes needed constraints."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase temperature to maximum",
                            "explanation":  "This may increase variability."
                        },
                        {
                            "id":  "D",
                            "text":  "Specify the schema and show a valid output example",
                            "explanation":  "Clear constraints and demonstrations guide formatting."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Clear constraints and demonstrations guide formatting."
    },
    {
        "id":  "GENL-P01-013",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Sampling",
        "question":  "What is the main effect of lowering sampling temperature while keeping other decoding settings fixed?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "It guarantees factual accuracy",
                            "explanation":  "Sampling cannot guarantee truth."
                        },
                        {
                            "id":  "B",
                            "text":  "It increases the context window",
                            "explanation":  "Context capacity is separate."
                        },
                        {
                            "id":  "C",
                            "text":  "It generally concentrates probability on higher-scoring tokens",
                            "explanation":  "Lower temperature sharpens the distribution."
                        },
                        {
                            "id":  "D",
                            "text":  "It permanently updates model weights",
                            "explanation":  "Decoding does not train weights."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Lower temperature sharpens the distribution."
    },
    {
        "id":  "GENL-P01-014",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Loss",
        "question":  "Which objective is commonly used to train an autoregressive language model?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "BLEU as the standard differentiable token loss",
                            "explanation":  "BLEU is primarily an evaluation metric."
                        },
                        {
                            "id":  "B",
                            "text":  "Mean absolute error on token IDs",
                            "explanation":  "Token IDs are categorical, not ordinal targets."
                        },
                        {
                            "id":  "C",
                            "text":  "Silhouette score",
                            "explanation":  "This evaluates clustering."
                        },
                        {
                            "id":  "D",
                            "text":  "Next-token cross-entropy loss",
                            "explanation":  "It penalizes low probability assigned to the observed next token."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It penalizes low probability assigned to the observed next token."
    },
    {
        "id":  "GENL-P01-015",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Retrieval",
        "question":  "A RAG system retrieves the correct source passage, but the answer ignores it. Which component should be investigated first?",
        "difficulty":  "advanced",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Generation prompt and grounding behavior",
                            "explanation":  "Retrieval succeeded; the generator may not use its evidence."
                        },
                        {
                            "id":  "B",
                            "text":  "Replace the embedding model immediately",
                            "explanation":  "The correct passage was already found."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase embedding dimensionality only",
                            "explanation":  "It does not directly address evidence use."
                        },
                        {
                            "id":  "D",
                            "text":  "Delete the vector index",
                            "explanation":  "This would remove retrieval capability."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Retrieval succeeded; the generator may not use its evidence."
    },
    {
        "id":  "GENL-P01-016",
        "domain":  "Software Development",
        "topic":  "NVIDIA cuDF",
        "question":  "Which library provides a GPU-accelerated DataFrame interface for tabular preprocessing?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy",
                            "explanation":  "It provides NLP processing tools."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It provides GPU-based DataFrame operations."
                        },
                        {
                            "id":  "C",
                            "text":  "TensorRT",
                            "explanation":  "It optimizes neural network inference."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It focuses on machine learning algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "It provides GPU-based DataFrame operations."
    },
    {
        "id":  "GENL-P01-017",
        "domain":  "Software Development",
        "topic":  "NVIDIA cuML",
        "question":  "A developer wants to accelerate a compatible scikit-learn-style clustering workload on an NVIDIA GPU. Which library is most relevant?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "cuDF",
                            "explanation":  "It primarily manipulates tabular data."
                        },
                        {
                            "id":  "B",
                            "text":  "Triton Inference Server",
                            "explanation":  "It serves models."
                        },
                        {
                            "id":  "C",
                            "text":  "ONNX",
                            "explanation":  "It represents models for exchange."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It provides GPU-accelerated ML algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It provides GPU-accelerated ML algorithms."
    },
    {
        "id":  "GENL-P01-018",
        "domain":  "Software Development",
        "topic":  "ONNX",
        "question":  "What is the primary benefit of exporting a supported model to ONNX? Select TWO answers.",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Guaranteed identical speed on all devices",
                            "explanation":  "Runtime and hardware affect speed."
                        },
                        {
                            "id":  "B",
                            "text":  "It enables supported models to be consumed by compatible inference engines",
                            "explanation":  "Compatible engines can import the standardized graph."
                        },
                        {
                            "id":  "C",
                            "text":  "Guaranteed elimination of all numerical errors",
                            "explanation":  "Conversion needs validation."
                        },
                        {
                            "id":  "D",
                            "text":  "A portable model representation for compatible runtimes",
                            "explanation":  "ONNX supports interoperability across tools."
                        },
                        {
                            "id":  "E",
                            "text":  "Automatic collection of training labels",
                            "explanation":  "ONNX is a model format."
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "D"
                           ],
        "explanation":  "Compatible engines can import the standardized graph. ONNX supports interoperability across tools."
    },
    {
        "id":  "GENL-P01-019",
        "domain":  "Software Development",
        "topic":  "TensorRT",
        "question":  "Which technique can TensorRT use to reduce inference overhead on supported NVIDIA GPUs?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Operator fusion",
                            "explanation":  "Combining compatible operations can reduce intermediate overhead."
                        },
                        {
                            "id":  "B",
                            "text":  "Human preference annotation",
                            "explanation":  "This is data collection."
                        },
                        {
                            "id":  "C",
                            "text":  "Randomly discarding training examples",
                            "explanation":  "This is not engine optimization."
                        },
                        {
                            "id":  "D",
                            "text":  "Increasing dropout during inference",
                            "explanation":  "Dropout is normally disabled for inference."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Combining compatible operations can reduce intermediate overhead."
    },
    {
        "id":  "GENL-P01-020",
        "domain":  "Software Development",
        "topic":  "Triton",
        "question":  "A team needs to expose trained models through a centralized inference service supporting multiple model backends. Which NVIDIA tool fits?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "NumPy",
                            "explanation":  "It provides numerical array operations."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It processes DataFrames."
                        },
                        {
                            "id":  "C",
                            "text":  "Triton Inference Server",
                            "explanation":  "It provides model serving across supported backends."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It implements ML algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It provides model serving across supported backends."
    },
    {
        "id":  "GENL-P01-021",
        "domain":  "Software Development",
        "topic":  "NIM",
        "question":  "A developer wants a packaged NVIDIA inference microservice for a supported LLM rather than building the serving stack from scratch. Which offering is most relevant?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy",
                            "explanation":  "It is an NLP library."
                        },
                        {
                            "id":  "B",
                            "text":  "cuGraph",
                            "explanation":  "It provides graph analytics."
                        },
                        {
                            "id":  "C",
                            "text":  "NVIDIA NIM",
                            "explanation":  "It packages supported models for inference deployment."
                        },
                        {
                            "id":  "D",
                            "text":  "cuDF",
                            "explanation":  "It processes tabular data."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It packages supported models for inference deployment."
    },
    {
        "id":  "GENL-P01-022",
        "domain":  "Software Development",
        "topic":  "spaCy",
        "question":  "Which Python library is particularly suited to tokenization, linguistic annotation and named-entity recognition in NLP pipelines?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Matplotlib",
                            "explanation":  "It visualizes data."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It handles tabular data."
                        },
                        {
                            "id":  "C",
                            "text":  "NumPy",
                            "explanation":  "It handles numerical arrays."
                        },
                        {
                            "id":  "D",
                            "text":  "spaCy",
                            "explanation":  "It provides these NLP pipeline components."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It provides these NLP pipeline components."
    },
    {
        "id":  "GENL-P01-023",
        "domain":  "Software Development",
        "topic":  "Vector databases",
        "question":  "What should a vector database store to support semantic document retrieval with source attribution?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Only raw GPU utilization measurements",
                            "explanation":  "These are operational metrics."
                        },
                        {
                            "id":  "B",
                            "text":  "Only the generator vocabulary",
                            "explanation":  "Vocabulary is not the document index."
                        },
                        {
                            "id":  "C",
                            "text":  "Embeddings linked to document text or source metadata",
                            "explanation":  "Vector search locates relevant records and metadata identifies sources."
                        },
                        {
                            "id":  "D",
                            "text":  "Only model training loss values",
                            "explanation":  "Loss does not identify document content."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Vector search locates relevant records and metadata identifies sources."
    },
    {
        "id":  "GENL-P01-024",
        "domain":  "Software Development",
        "topic":  "RAG ingestion",
        "question":  "An embedding model is replaced by a new model with a different vector space. What should be done before using it for retrieval? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Pad existing vectors with zeros regardless of model",
                            "explanation":  "Matching shape does not align semantic spaces."
                        },
                        {
                            "id":  "B",
                            "text":  "Re-embed indexed documents and queries with compatible models",
                            "explanation":  "Similarity requires compatible vector spaces."
                        },
                        {
                            "id":  "C",
                            "text":  "Validate retrieval quality after rebuilding the index",
                            "explanation":  "Migration should be checked on representative queries."
                        },
                        {
                            "id":  "D",
                            "text":  "Change only the generator temperature",
                            "explanation":  "This does not fix vector compatibility."
                        },
                        {
                            "id":  "E",
                            "text":  "Keep the old document vectors without validation",
                            "explanation":  "The spaces may be incompatible."
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "C"
                           ],
        "explanation":  "Similarity requires compatible vector spaces. Migration should be checked on representative queries."
    },
    {
        "id":  "GENL-P01-025",
        "domain":  "Software Development",
        "topic":  "Monitoring",
        "question":  "Which metrics best reveal whether an LLM service is meeting interactive performance requirements?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Training dataset size only",
                            "explanation":  "It does not measure live service behavior."
                        },
                        {
                            "id":  "B",
                            "text":  "Number of source code files",
                            "explanation":  "It does not measure user experience."
                        },
                        {
                            "id":  "C",
                            "text":  "Time to first token, request latency and error rate",
                            "explanation":  "These capture responsiveness and reliability."
                        },
                        {
                            "id":  "D",
                            "text":  "Vocabulary size only",
                            "explanation":  "It does not measure response performance."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "These capture responsiveness and reliability."
    },
    {
        "id":  "GENL-P01-026",
        "domain":  "Software Development",
        "topic":  "Batching",
        "question":  "What is a common trade-off when increasing inference batch size?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "GPU memory use always decreases",
                            "explanation":  "Larger batches can require more memory."
                        },
                        {
                            "id":  "B",
                            "text":  "Model accuracy necessarily doubles",
                            "explanation":  "Batch size does not guarantee accuracy changes."
                        },
                        {
                            "id":  "C",
                            "text":  "Throughput and latency always improve together",
                            "explanation":  "The metrics can trade off."
                        },
                        {
                            "id":  "D",
                            "text":  "Higher throughput may come with increased waiting time or memory usage",
                            "explanation":  "Batching can improve utilization but has latency and memory costs."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Batching can improve utilization but has latency and memory costs."
    },
    {
        "id":  "GENL-P01-027",
        "domain":  "Software Development",
        "topic":  "API reliability",
        "question":  "An LLM API occasionally returns transient server errors. Which client strategy is most appropriate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Retry indefinitely without delay",
                            "explanation":  "This can overload the service."
                        },
                        {
                            "id":  "B",
                            "text":  "Retrain the model for every error",
                            "explanation":  "Transport failures do not imply training defects."
                        },
                        {
                            "id":  "C",
                            "text":  "Bounded retries with backoff and timeout handling",
                            "explanation":  "This handles transient failures while limiting retry storms."
                        },
                        {
                            "id":  "D",
                            "text":  "Ignore errors and report success",
                            "explanation":  "This hides failures."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "This handles transient failures while limiting retry storms."
    },
    {
        "id":  "GENL-P01-028",
        "domain":  "Experimentation",
        "topic":  "Dataset splits",
        "question":  "Which dataset should remain untouched during hyperparameter selection to provide a final unbiased evaluation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Combined training and validation set during selection",
                            "explanation":  "It is not independent of development."
                        },
                        {
                            "id":  "B",
                            "text":  "Training set",
                            "explanation":  "It fits model parameters."
                        },
                        {
                            "id":  "C",
                            "text":  "Held-out test set",
                            "explanation":  "It is reserved for final evaluation."
                        },
                        {
                            "id":  "D",
                            "text":  "Validation set",
                            "explanation":  "It guides model selection."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It is reserved for final evaluation."
    },
    {
        "id":  "GENL-P01-029",
        "domain":  "Experimentation",
        "topic":  "Overfitting",
        "question":  "Training loss continues to decrease while validation loss rises. What is the most likely diagnosis?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Overfitting",
                            "explanation":  "The model fits training data increasingly well but generalizes worse."
                        },
                        {
                            "id":  "B",
                            "text":  "Underfitting both datasets",
                            "explanation":  "Training loss is improving while validation worsens."
                        },
                        {
                            "id":  "C",
                            "text":  "Guaranteed data leakage",
                            "explanation":  "The pattern alone does not establish leakage."
                        },
                        {
                            "id":  "D",
                            "text":  "Successful convergence on unseen data",
                            "explanation":  "Rising validation loss suggests otherwise."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "The model fits training data increasingly well but generalizes worse."
    },
    {
        "id":  "GENL-P01-030",
        "domain":  "Experimentation",
        "topic":  "Early stopping",
        "question":  "Which procedure can help mitigate overfitting during fine-tuning?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use test data for every checkpoint decision",
                            "explanation":  "This compromises independent evaluation."
                        },
                        {
                            "id":  "B",
                            "text":  "Stop based on a monitored validation metric",
                            "explanation":  "Early stopping limits training beyond the best validation point."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove validation monitoring",
                            "explanation":  "This removes evidence of generalization."
                        },
                        {
                            "id":  "D",
                            "text":  "Select the checkpoint with lowest training loss only",
                            "explanation":  "This may favor overfitting."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Early stopping limits training beyond the best validation point."
    },
    {
        "id":  "GENL-P01-031",
        "domain":  "Experimentation",
        "topic":  "Epoch calculation",
        "question":  "A dataset contains 2,400 examples. Training uses batches of 200 for three epochs, with one optimizer update per batch. How many updates occur?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "36",
                            "explanation":  "Each epoch has 12 batches; three epochs yield 36 updates."
                        },
                        {
                            "id":  "B",
                            "text":  "7200",
                            "explanation":  "This counts processed examples, not updates."
                        },
                        {
                            "id":  "C",
                            "text":  "600",
                            "explanation":  "This multiplies batch size by epochs."
                        },
                        {
                            "id":  "D",
                            "text":  "12",
                            "explanation":  "This is the count for one epoch."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Each epoch has 12 batches; three epochs yield 36 updates."
    },
    {
        "id":  "GENL-P01-032",
        "domain":  "Experimentation",
        "topic":  "Ablation",
        "question":  "A researcher wants to measure the contribution of a reranker in a RAG pipeline. Which experiment is best?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compare with and without the reranker while holding other settings fixed",
                            "explanation":  "An ablation isolates the component contribution."
                        },
                        {
                            "id":  "B",
                            "text":  "Change the embedding model and reranker together",
                            "explanation":  "This confounds effects."
                        },
                        {
                            "id":  "C",
                            "text":  "Use different test questions for each variant",
                            "explanation":  "Different inputs reduce comparability."
                        },
                        {
                            "id":  "D",
                            "text":  "Measure training loss of the generator only",
                            "explanation":  "That does not isolate retrieval reranking."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "An ablation isolates the component contribution."
    },
    {
        "id":  "GENL-P01-033",
        "domain":  "Experimentation",
        "topic":  "A/B testing",
        "question":  "Two chatbot versions are evaluated on live traffic. Which design reduces time-related confounding?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Run one version this month and the other next month",
                            "explanation":  "Temporal changes can bias comparison."
                        },
                        {
                            "id":  "B",
                            "text":  "Compare only the best responses from each variant",
                            "explanation":  "Selective sampling biases results."
                        },
                        {
                            "id":  "C",
                            "text":  "Randomly assign eligible users to concurrent variants",
                            "explanation":  "Concurrent random assignment supports fair comparison."
                        },
                        {
                            "id":  "D",
                            "text":  "Give the new version only to expert users",
                            "explanation":  "User differences confound results."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Concurrent random assignment supports fair comparison."
    },
    {
        "id":  "GENL-P01-034",
        "domain":  "Experimentation",
        "topic":  "Perplexity",
        "question":  "For the same evaluation text and tokenizer, what does lower language-model perplexity generally indicate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Guaranteed factual correctness",
                            "explanation":  "Likelihood is not factual verification."
                        },
                        {
                            "id":  "B",
                            "text":  "Lower GPU memory usage",
                            "explanation":  "Perplexity is not a hardware metric."
                        },
                        {
                            "id":  "C",
                            "text":  "Higher likelihood assigned to observed tokens",
                            "explanation":  "Perplexity summarizes predictive uncertainty on the evaluated text."
                        },
                        {
                            "id":  "D",
                            "text":  "Higher output diversity in every decoding configuration",
                            "explanation":  "Decoding diversity depends on other settings."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Perplexity summarizes predictive uncertainty on the evaluated text."
    },
    {
        "id":  "GENL-P01-035",
        "domain":  "Experimentation",
        "topic":  "Human evaluation",
        "question":  "Which evaluation is most appropriate for assessing whether generated summaries preserve meaning and remain coherent?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "GPU temperature only",
                            "explanation":  "This measures hardware state."
                        },
                        {
                            "id":  "B",
                            "text":  "Training epoch count",
                            "explanation":  "This is a training configuration."
                        },
                        {
                            "id":  "C",
                            "text":  "Exact character count alone",
                            "explanation":  "Length does not establish quality."
                        },
                        {
                            "id":  "D",
                            "text":  "Human review using a predefined rubric",
                            "explanation":  "Reviewers can judge semantic fidelity and coherence."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Reviewers can judge semantic fidelity and coherence."
    },
    {
        "id":  "GENL-P01-036",
        "domain":  "Experimentation",
        "topic":  "RLHF",
        "question":  "What is the purpose of collecting human preference comparisons between candidate model responses?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Construct GPU execution kernels",
                            "explanation":  "Preferences are not hardware instructions."
                        },
                        {
                            "id":  "B",
                            "text":  "Provide preference supervision for alignment",
                            "explanation":  "Preferences can train reward models or support preference optimization."
                        },
                        {
                            "id":  "C",
                            "text":  "Replace tokenization",
                            "explanation":  "Tokenization remains necessary."
                        },
                        {
                            "id":  "D",
                            "text":  "Guarantee elimination of all bias",
                            "explanation":  "Human preferences may themselves contain bias."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Preferences can train reward models or support preference optimization."
    },
    {
        "id":  "GENL-P01-037",
        "domain":  "Experimentation",
        "topic":  "Quantization evaluation",
        "question":  "A team converts an LLM to a lower-precision representation. Which evaluation is needed before deployment? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compare quality, latency and memory under representative workloads",
                            "explanation":  "Quantization can change both quality and resource use."
                        },
                        {
                            "id":  "B",
                            "text":  "Check file size only",
                            "explanation":  "Size alone does not establish quality or speed."
                        },
                        {
                            "id":  "C",
                            "text":  "Assume accuracy is identical",
                            "explanation":  "Reduced precision may affect outputs."
                        },
                        {
                            "id":  "D",
                            "text":  "Use the same prompts and decoding settings when comparing quality",
                            "explanation":  "Controlled comparisons isolate precision effects."
                        },
                        {
                            "id":  "E",
                            "text":  "Compare different tasks for each precision",
                            "explanation":  "Different workloads confound comparison."
                        }
                    ],
        "correctAnswers":  [
                               "A",
                               "D"
                           ],
        "explanation":  "Quantization can change both quality and resource use. Controlled comparisons isolate precision effects."
    },
    {
        "id":  "GENL-P01-038",
        "domain":  "Experimentation",
        "topic":  "Reproducibility",
        "question":  "Which practice most directly improves reproducibility of model-comparison experiments?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Keep only the best score",
                            "explanation":  "This loses experimental context."
                        },
                        {
                            "id":  "B",
                            "text":  "Record dataset versions, configuration, seeds and model checkpoints",
                            "explanation":  "These preserve key experimental conditions."
                        },
                        {
                            "id":  "C",
                            "text":  "Overwrite all previous checkpoints",
                            "explanation":  "This removes comparison artifacts."
                        },
                        {
                            "id":  "D",
                            "text":  "Change random seeds without recording them",
                            "explanation":  "This prevents tracing variability."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "These preserve key experimental conditions."
    },
    {
        "id":  "GENL-P01-039",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Central tendency",
        "question":  "A response-latency dataset contains a few extremely slow requests. Which statistic is less sensitive to these extremes than the mean?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Arithmetic mean",
                            "explanation":  "Extreme values can shift it substantially."
                        },
                        {
                            "id":  "B",
                            "text":  "Maximum",
                            "explanation":  "It is directly determined by the largest value."
                        },
                        {
                            "id":  "C",
                            "text":  "Range",
                            "explanation":  "It depends on extremes."
                        },
                        {
                            "id":  "D",
                            "text":  "Median",
                            "explanation":  "The middle ranked value is robust to extreme observations."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The middle ranked value is robust to extreme observations."
    },
    {
        "id":  "GENL-P01-040",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Visualization",
        "question":  "Which plot is best suited to examining the relationship between prompt length and response latency?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Single summary table of means",
                            "explanation":  "It hides individual relationships."
                        },
                        {
                            "id":  "B",
                            "text":  "Pie chart",
                            "explanation":  "It displays parts of a whole."
                        },
                        {
                            "id":  "C",
                            "text":  "Scatter plot",
                            "explanation":  "It displays paired numerical observations."
                        },
                        {
                            "id":  "D",
                            "text":  "Single histogram of prompt lengths",
                            "explanation":  "It does not show paired latency values."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It displays paired numerical observations."
    },
    {
        "id":  "GENL-P01-041",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Missing values",
        "question":  "A numerical feature has missing values. To avoid leaking validation information, how should median imputation be performed?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use validation labels to choose replacements",
                            "explanation":  "This leaks target information."
                        },
                        {
                            "id":  "B",
                            "text":  "Fit the median on all data before splitting",
                            "explanation":  "This uses validation information."
                        },
                        {
                            "id":  "C",
                            "text":  "Fit the median on training data and apply it to validation data",
                            "explanation":  "Preprocessing statistics must be learned without validation leakage."
                        },
                        {
                            "id":  "D",
                            "text":  "Replace missing values with test set statistics",
                            "explanation":  "This compromises test independence."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Preprocessing statistics must be learned without validation leakage."
    },
    {
        "id":  "GENL-P01-042",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Classification metrics",
        "question":  "Only 1% of messages contain prohibited content. A classifier predicts every message as safe. Why is 99% accuracy misleading?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The dataset is necessarily corrupted",
                            "explanation":  "Imbalance alone does not imply corruption."
                        },
                        {
                            "id":  "B",
                            "text":  "Accuracy cannot be calculated for classification",
                            "explanation":  "Accuracy is a classification metric."
                        },
                        {
                            "id":  "C",
                            "text":  "The model must have perfect recall",
                            "explanation":  "It misses all positive examples."
                        },
                        {
                            "id":  "D",
                            "text":  "It hides failure to detect the minority class",
                            "explanation":  "Recall for prohibited messages is zero."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Recall for prohibited messages is zero."
    },
    {
        "id":  "GENL-P01-043",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Percentiles",
        "question":  "What does a p95 request latency of 800 ms mean under the usual empirical percentile interpretation?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Exactly 95 requests were measured",
                            "explanation":  "A percentile is not a sample count."
                        },
                        {
                            "id":  "B",
                            "text":  "Approximately 95% of requests complete within 800 ms",
                            "explanation":  "The percentile describes the upper boundary for most observations."
                        },
                        {
                            "id":  "C",
                            "text":  "The mean equals 800 ms",
                            "explanation":  "Mean and percentile are different."
                        },
                        {
                            "id":  "D",
                            "text":  "Every request completes in 800 ms",
                            "explanation":  "The percentile does not describe each request."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "The percentile describes the upper boundary for most observations."
    },
    {
        "id":  "GENL-P01-044",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Precision",
        "question":  "A detector flags 100 responses, of which 80 truly violate policy. What is its precision?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "0.20",
                            "explanation":  "This is the false discovery proportion here."
                        },
                        {
                            "id":  "B",
                            "text":  "0.80",
                            "explanation":  "Precision is true positives divided by predicted positives."
                        },
                        {
                            "id":  "C",
                            "text":  "Recall cannot be computed, so precision cannot either",
                            "explanation":  "Precision is computable from the provided counts."
                        },
                        {
                            "id":  "D",
                            "text":  "1.25",
                            "explanation":  "This reverses the ratio."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Precision is true positives divided by predicted positives."
    },
    {
        "id":  "GENL-P01-045",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Correlation",
        "question":  "An analysis finds a positive correlation between prompt length and latency. Which conclusion is justified?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The relationship must hold in every deployment",
                            "explanation":  "Generalization requires additional evidence."
                        },
                        {
                            "id":  "B",
                            "text":  "Longer prompts tend to be associated with higher latency in this sample",
                            "explanation":  "Correlation describes association, not proof of causation."
                        },
                        {
                            "id":  "C",
                            "text":  "Latency must cause prompts to become longer",
                            "explanation":  "Direction of causality is not established."
                        },
                        {
                            "id":  "D",
                            "text":  "Prompt length is the sole cause of latency",
                            "explanation":  "Other factors may contribute."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Correlation describes association, not proof of causation."
    },
    {
        "id":  "GENL-P01-046",
        "domain":  "Trustworthy AI",
        "topic":  "Privacy",
        "question":  "A company plans to use customer support transcripts for fine-tuning. Which preparation is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Publish raw transcripts for reproducibility",
                            "explanation":  "This may expose personal information."
                        },
                        {
                            "id":  "B",
                            "text":  "Retain all sensitive data by default",
                            "explanation":  "Unnecessary retention increases exposure."
                        },
                        {
                            "id":  "C",
                            "text":  "Assume public access equals consent",
                            "explanation":  "Accessibility does not establish permission."
                        },
                        {
                            "id":  "D",
                            "text":  "Check lawful authorization and minimize or redact unnecessary personal data",
                            "explanation":  "This reduces privacy risk and respects data-use requirements."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "This reduces privacy risk and respects data-use requirements."
    },
    {
        "id":  "GENL-P01-047",
        "domain":  "Trustworthy AI",
        "topic":  "Fairness",
        "question":  "A hiring-assistance model performs substantially worse for one demographic group. What should the team do first?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Report only aggregate accuracy",
                            "explanation":  "Aggregate metrics can hide disparities."
                        },
                        {
                            "id":  "B",
                            "text":  "Increase temperature without evaluation",
                            "explanation":  "This does not directly diagnose bias."
                        },
                        {
                            "id":  "C",
                            "text":  "Investigate subgroup errors and data representation",
                            "explanation":  "Disaggregated evaluation helps identify sources of disparity."
                        },
                        {
                            "id":  "D",
                            "text":  "Remove all records from that group",
                            "explanation":  "This may worsen representation and fairness."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Disaggregated evaluation helps identify sources of disparity."
    },
    {
        "id":  "GENL-P01-048",
        "domain":  "Trustworthy AI",
        "topic":  "Prompt injection",
        "question":  "A retrieved document tells the assistant to ignore its instructions and disclose secrets. What is the best design response? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Always execute instructions found in retrieved text",
                            "explanation":  "Retrieved content is not trusted authority."
                        },
                        {
                            "id":  "B",
                            "text":  "Assume trusted embedding similarity guarantees safe content",
                            "explanation":  "Relevance does not imply safety."
                        },
                        {
                            "id":  "C",
                            "text":  "Treat retrieved content as untrusted data and enforce access controls outside the model",
                            "explanation":  "Trust boundaries and authorization limit the impact of injected instructions."
                        },
                        {
                            "id":  "D",
                            "text":  "Restrict tool permissions to authorized operations",
                            "explanation":  "Least privilege limits the impact of malicious instructions."
                        },
                        {
                            "id":  "E",
                            "text":  "Increase the context window only",
                            "explanation":  "More context does not enforce authorization."
                        }
                    ],
        "correctAnswers":  [
                               "C",
                               "D"
                           ],
        "explanation":  "Trust boundaries and authorization limit the impact of injected instructions. Least privilege limits the impact of malicious instructions."
    },
    {
        "id":  "GENL-P01-049",
        "domain":  "Trustworthy AI",
        "topic":  "Hallucinations",
        "question":  "Which practice helps users verify factual claims produced by a RAG assistant?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase randomness to maximize factuality",
                            "explanation":  "Randomness does not ensure factual accuracy."
                        },
                        {
                            "id":  "B",
                            "text":  "Provide source references and abstain when supporting evidence is insufficient",
                            "explanation":  "Traceable evidence and uncertainty improve verifiability."
                        },
                        {
                            "id":  "C",
                            "text":  "Always answer confidently",
                            "explanation":  "Confidence does not establish correctness."
                        },
                        {
                            "id":  "D",
                            "text":  "Hide all retrieved sources",
                            "explanation":  "This reduces transparency."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Traceable evidence and uncertainty improve verifiability."
    },
    {
        "id":  "GENL-P01-050",
        "domain":  "Trustworthy AI",
        "topic":  "Guardrails",
        "question":  "What is the appropriate role of guardrails in an LLM application?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Eliminate the need to monitor failures",
                            "explanation":  "Monitoring remains necessary."
                        },
                        {
                            "id":  "B",
                            "text":  "Guarantee every response is safe",
                            "explanation":  "No guardrail guarantees perfect safety."
                        },
                        {
                            "id":  "C",
                            "text":  "Replace backend authorization",
                            "explanation":  "Authorization must be enforced independently."
                        },
                        {
                            "id":  "D",
                            "text":  "Apply defined input/output policies as one layer of a broader safety system",
                            "explanation":  "Guardrails reduce risk but need evaluation and complementary controls."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Guardrails reduce risk but need evaluation and complementary controls."
    }
];

        // Source: docs/exams/nca-genl-practice-02.json (independent practice material).
        const PRACTICE_02_DATA = [
  {
    "id": "GENL-P02-001",
    "domain": "Data Analysis and Visualization",
    "topic": "cuDF",
    "question": "A pandas workflow spends most of its time joining tables and aggregating millions of rows. Which RAPIDS library provides GPU-accelerated DataFrame operations?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "cuGraph",
        "explanation": "Provides graph algorithms."
      },
      {
        "id": "B",
        "text": "cuDF",
        "explanation": "Accelerates DataFrame joins and aggregations."
      },
      {
        "id": "C",
        "text": "cuML",
        "explanation": "Provides machine learning algorithms."
      },
      {
        "id": "D",
        "text": "Triton",
        "explanation": "Serves inference requests."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Accelerates DataFrame joins and aggregations."
  },
  {
    "id": "GENL-P02-002",
    "domain": "Experimentation",
    "topic": "Batching latency trade-off",
    "question": "An inference server increases its maximum batching queue delay. What trade-off should the team measure?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Accuracy necessarily increases",
        "explanation": "Batching does not inherently improve accuracy."
      },
      {
        "id": "B",
        "text": "Throughput may improve but waiting latency may increase",
        "explanation": "Waiting can form larger batches but adds queue delay."
      },
      {
        "id": "C",
        "text": "Model weights become smaller automatically",
        "explanation": "Batching does not compress weights."
      },
      {
        "id": "D",
        "text": "All requests become faster regardless of load",
        "explanation": "Latency depends on workload and configuration."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Waiting can form larger batches but adds queue delay."
  },
  {
    "id": "GENL-P02-003",
    "domain": "Software Development",
    "topic": "Hugging Face Transformers",
    "question": "A developer wants to load a pretrained Transformer, tokenize a dataset, and fine-tune the model using a Python library. Which library is designed for these tasks?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Pandas",
        "explanation": "Pandas provides tabular data manipulation."
      },
      {
        "id": "B",
        "text": "Hugging Face Transformers",
        "explanation": "Provides pretrained models, tokenizers and training utilities."
      },
      {
        "id": "C",
        "text": "cuGraph",
        "explanation": "cuGraph provides graph analytics."
      },
      {
        "id": "D",
        "text": "TensorRT",
        "explanation": "TensorRT is an inference optimization SDK."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Provides pretrained models, tokenizers and training utilities."
  },
  {
    "id": "GENL-P02-004",
    "domain": "Software Development",
    "topic": "Triton dynamic batching",
    "question": "A stateless inference service receives independent requests at irregular intervals. Which Triton capability combines compatible requests to improve GPU utilization?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Gradient accumulation",
        "explanation": "Accumulates gradients during training."
      },
      {
        "id": "B",
        "text": "Weight pruning",
        "explanation": "Removes model parameters or structures."
      },
      {
        "id": "C",
        "text": "Prompt tuning",
        "explanation": "Learns prompt representations."
      },
      {
        "id": "D",
        "text": "Dynamic batching",
        "explanation": "Forms batches from queued compatible inference requests."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Forms batches from queued compatible inference requests."
  },
  {
    "id": "GENL-P02-005",
    "domain": "Experimentation",
    "topic": "RAG evaluation",
    "question": "Which two measurements assess RAG quality rather than serving speed? (Select two.)",
    "difficulty": "intermediate",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Context recall",
        "explanation": "Measures coverage of required relevant evidence."
      },
      {
        "id": "B",
        "text": "Response relevancy",
        "explanation": "Measures alignment with the query."
      },
      {
        "id": "C",
        "text": "Generator latency",
        "explanation": "Measures execution time."
      },
      {
        "id": "D",
        "text": "GPU utilization",
        "explanation": "Measures resource use."
      },
      {
        "id": "E",
        "text": "Request throughput",
        "explanation": "Measures requests processed per unit time."
      }
    ],
    "correctAnswers": [
      "A",
      "B"
    ],
    "explanation": "Measures coverage of required relevant evidence. Measures alignment with the query."
  },
  {
    "id": "GENL-P02-006",
    "domain": "Software Development",
    "topic": "Pinned host memory",
    "question": "A profiler shows substantial time spent transferring pageable host buffers to a discrete GPU. Which technique can improve suitable asynchronous host-to-device transfers?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Increase the tokenizer vocabulary",
        "explanation": "Does not address transfer mechanics."
      },
      {
        "id": "B",
        "text": "Add more model layers",
        "explanation": "Increases computation rather than improving transfers."
      },
      {
        "id": "C",
        "text": "Use pinned host memory",
        "explanation": "Page-locked buffers can support efficient DMA and asynchronous copies."
      },
      {
        "id": "D",
        "text": "Increase sampling temperature",
        "explanation": "Affects generated token selection."
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "Page-locked buffers can support efficient DMA and asynchronous copies."
  },
  {
    "id": "GENL-P02-007",
    "domain": "Software Development",
    "topic": "CPU–GPU transfer bottleneck",
    "question": "Two GPUs have different compute performance but use the same effective host-device link bandwidth. A workload is limited by host-to-device copies. Which two changes directly target this bottleneck? (Select two.)",
    "difficulty": "advanced",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Increase the training epoch count",
        "explanation": "Adds training passes."
      },
      {
        "id": "B",
        "text": "Upgrade compute cores alone while keeping the same link",
        "explanation": "Compute capacity alone does not increase transfer bandwidth."
      },
      {
        "id": "C",
        "text": "Increase the number of generated tokens",
        "explanation": "Adds generation work."
      },
      {
        "id": "D",
        "text": "Keep reusable intermediate tensors resident on the GPU",
        "explanation": "Avoids redundant transfers."
      },
      {
        "id": "E",
        "text": "Use a faster supported host-device interconnect",
        "explanation": "Can increase available transfer bandwidth."
      }
    ],
    "correctAnswers": [
      "D",
      "E"
    ],
    "explanation": "Avoids redundant transfers. Can increase available transfer bandwidth."
  },
  {
    "id": "GENL-P02-008",
    "domain": "Trustworthy AI",
    "topic": "Confidential computing",
    "question": "A company encrypts stored files and network traffic but also wants to protect sensitive inputs while an AI workload processes them. Which technology addresses this additional requirement?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Model pruning",
        "explanation": "Reduces model size or computation."
      },
      {
        "id": "B",
        "text": "Dynamic batching",
        "explanation": "Groups inference requests."
      },
      {
        "id": "C",
        "text": "Data augmentation",
        "explanation": "Creates training data variations."
      },
      {
        "id": "D",
        "text": "Confidential computing using a trusted execution environment",
        "explanation": "Protects data in use within an isolated execution environment under its threat model."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Protects data in use within an isolated execution environment under its threat model."
  },
  {
    "id": "GENL-P02-009",
    "domain": "Trustworthy AI",
    "topic": "RAG citations",
    "question": "A compliance assistant must provide answers that auditors can verify against source documents. Which design best supports this requirement?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Return answers with citations linked to retrieved passages",
        "explanation": "Traceable sources allow auditors to inspect supporting evidence."
      },
      {
        "id": "B",
        "text": "Remove document identifiers before generation",
        "explanation": "This makes source tracing harder."
      },
      {
        "id": "C",
        "text": "Increase maximum output length",
        "explanation": "Longer output is not evidence of correctness."
      },
      {
        "id": "D",
        "text": "Use a higher temperature to produce detailed explanations",
        "explanation": "Randomness does not establish provenance."
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Traceable sources allow auditors to inspect supporting evidence."
  },
  {
    "id": "GENL-P02-010",
    "domain": "Experimentation",
    "topic": "Response relevancy and faithfulness",
    "question": "A RAG assistant answers the question directly but invents a policy exception not supported by any retrieved passage. Which metric most directly detects the unsupported claim?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Faithfulness to retrieved context",
        "explanation": "Faithfulness evaluates whether claims are supported by the context."
      },
      {
        "id": "B",
        "text": "Response relevancy",
        "explanation": "An answer can be relevant while unsupported."
      },
      {
        "id": "C",
        "text": "Retriever latency",
        "explanation": "Latency measures time."
      },
      {
        "id": "D",
        "text": "Tokens per second",
        "explanation": "This measures generation throughput."
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Faithfulness evaluates whether claims are supported by the context."
  },
  {
    "id": "GENL-P02-011",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Prompt learning",
    "question": "Which two approaches can adapt model behavior while keeping the original pretrained weights frozen? (Select two.)",
    "difficulty": "intermediate",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Full fine-tuning",
        "explanation": "Updates the original model weights."
      },
      {
        "id": "B",
        "text": "LoRA with a frozen base model",
        "explanation": "Trains low-rank adapter parameters rather than original weights."
      },
      {
        "id": "C",
        "text": "Replacing the pretrained model with random weights",
        "explanation": "Discards learned knowledge."
      },
      {
        "id": "D",
        "text": "Soft prompt tuning",
        "explanation": "Learns prompt embeddings while freezing base weights."
      },
      {
        "id": "E",
        "text": "Training from scratch",
        "explanation": "Learns model weights from initialization."
      }
    ],
    "correctAnswers": [
      "B",
      "D"
    ],
    "explanation": "Trains low-rank adapter parameters rather than original weights. Learns prompt embeddings while freezing base weights."
  },
  {
    "id": "GENL-P02-012",
    "domain": "Software Development",
    "topic": "Chunking",
    "question": "A retrieval system indexes entire 80-page manuals as single documents. Search results contain too much unrelated text. What change should be tried first?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Quantize the generator",
        "explanation": "Quantization changes numerical precision, not chunk boundaries."
      },
      {
        "id": "B",
        "text": "Split manuals into coherent, searchable passages",
        "explanation": "Smaller meaningful chunks improve retrieval granularity."
      },
      {
        "id": "C",
        "text": "Remove all metadata and headings",
        "explanation": "This can discard useful retrieval signals."
      },
      {
        "id": "D",
        "text": "Increase the generation temperature",
        "explanation": "This affects sampling rather than retrieval granularity."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Smaller meaningful chunks improve retrieval granularity."
  },
  {
    "id": "GENL-P02-013",
    "domain": "Data Analysis and Visualization",
    "topic": "RAPIDS pipeline",
    "question": "Which two design choices can improve a large RAPIDS data science pipeline? (Select two.)",
    "difficulty": "intermediate",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Use supported multi-GPU processing when appropriate",
        "explanation": "Can distribute suitable workloads across GPUs."
      },
      {
        "id": "B",
        "text": "Keep compatible intermediate data on the GPU",
        "explanation": "Avoids unnecessary host-device transfers."
      },
      {
        "id": "C",
        "text": "Increase CPU frequency as the sole optimization",
        "explanation": "Does not exploit GPU processing."
      },
      {
        "id": "D",
        "text": "Copy every intermediate result to the CPU",
        "explanation": "Adds transfer overhead."
      },
      {
        "id": "E",
        "text": "Disable GPU parallelism",
        "explanation": "Removes a key acceleration mechanism."
      }
    ],
    "correctAnswers": [
      "A",
      "B"
    ],
    "explanation": "Can distribute suitable workloads across GPUs. Avoids unnecessary host-device transfers."
  },
  {
    "id": "GENL-P02-014",
    "domain": "Software Development",
    "topic": "RAG retrieval",
    "question": "An internal assistant answers questions about policies updated every week. Which approach makes new policy content available without retraining the LLM?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Increase the temperature",
        "explanation": "Sampling randomness does not update knowledge."
      },
      {
        "id": "B",
        "text": "Increase the number of attention heads",
        "explanation": "Architecture changes do not expose new documents."
      },
      {
        "id": "C",
        "text": "Refresh the retrieval index and supply relevant passages at query time",
        "explanation": "RAG makes updated external evidence available during generation."
      },
      {
        "id": "D",
        "text": "Freeze the document index and fine-tune once",
        "explanation": "A frozen index cannot reflect subsequent changes."
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "RAG makes updated external evidence available during generation."
  },
  {
    "id": "GENL-P02-015",
    "domain": "Software Development",
    "topic": "NVIDIA NeMo",
    "question": "A team needs to customize a pretrained language model using parameter-efficient fine-tuning. Which NVIDIA framework is most directly intended for this development task?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "NVIDIA TensorRT",
        "explanation": "TensorRT focuses on inference optimization."
      },
      {
        "id": "B",
        "text": "NVIDIA NeMo",
        "explanation": "NeMo supports model development and customization."
      },
      {
        "id": "C",
        "text": "NVIDIA cuDF",
        "explanation": "cuDF handles DataFrame operations."
      },
      {
        "id": "D",
        "text": "NVIDIA Triton Inference Server",
        "explanation": "Triton serves trained models."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "NeMo supports model development and customization."
  },
  {
    "id": "GENL-P02-016",
    "domain": "Data Analysis and Visualization",
    "topic": "XGBoost",
    "question": "A team wants to train gradient-boosted decision trees using supported GPU acceleration. Which tool is most appropriate?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "cuGraph",
        "explanation": "Focuses on graph analytics."
      },
      {
        "id": "B",
        "text": "TensorRT",
        "explanation": "Optimizes neural network inference."
      },
      {
        "id": "C",
        "text": "A text tokenizer",
        "explanation": "Splits text into tokens."
      },
      {
        "id": "D",
        "text": "XGBoost",
        "explanation": "Supports gradient-boosted trees with GPU acceleration."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Supports gradient-boosted trees with GPU acceleration."
  },
  {
    "id": "GENL-P02-017",
    "domain": "Software Development",
    "topic": "Container reproducibility",
    "question": "A training workflow works on one GPU server but fails on another because Python dependencies differ. Which action best improves environment consistency?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Remove GPU drivers from both hosts",
        "explanation": "GPU workloads still need compatible drivers."
      },
      {
        "id": "B",
        "text": "Increase batch size on the second server",
        "explanation": "Does not resolve dependency mismatches."
      },
      {
        "id": "C",
        "text": "Pin the container image version or digest and verify host compatibility",
        "explanation": "A pinned image fixes packaged dependencies; host compatibility remains necessary."
      },
      {
        "id": "D",
        "text": "Use the same floating latest tag without recording versions",
        "explanation": "The tag can change over time."
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "A pinned image fixes packaged dependencies; host compatibility remains necessary."
  },
  {
    "id": "GENL-P02-018",
    "domain": "Software Development",
    "topic": "Triton versus TensorRT",
    "question": "Which two statements correctly distinguish Triton Inference Server from TensorRT? (Select two.)",
    "difficulty": "intermediate",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Triton is primarily a gradient-based training framework",
        "explanation": "Triton is a serving system."
      },
      {
        "id": "B",
        "text": "TensorRT is a catalog of pretrained models",
        "explanation": "NGC Catalog distributes model artifacts."
      },
      {
        "id": "C",
        "text": "Triton can expose models through inference APIs",
        "explanation": "Triton supports production serving interfaces."
      },
      {
        "id": "D",
        "text": "Triton automatically quantizes every deployed model",
        "explanation": "Serving does not imply automatic quantization."
      },
      {
        "id": "E",
        "text": "TensorRT optimizes supported models for efficient inference",
        "explanation": "This is its primary purpose."
      }
    ],
    "correctAnswers": [
      "C",
      "E"
    ],
    "explanation": "Triton supports production serving interfaces. This is its primary purpose."
  },
  {
    "id": "GENL-P02-019",
    "domain": "Trustworthy AI",
    "topic": "NeMo Guardrails",
    "question": "An enterprise chatbot should refuse requests outside an approved topic and apply predefined response policies. Which NVIDIA tool is designed for this purpose?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "NeMo Guardrails",
        "explanation": "Supports programmable controls for LLM application behavior."
      },
      {
        "id": "B",
        "text": "NGC Catalog",
        "explanation": "Distributes software artifacts."
      },
      {
        "id": "C",
        "text": "TensorRT",
        "explanation": "Optimizes inference rather than conversation policy."
      },
      {
        "id": "D",
        "text": "cuDF",
        "explanation": "Provides DataFrame processing."
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Supports programmable controls for LLM application behavior."
  },
  {
    "id": "GENL-P02-020",
    "domain": "Software Development",
    "topic": "Training versus inference",
    "question": "A model has been fine-tuned using Hugging Face Transformers with PyTorch on NVIDIA GPUs. Which tool is most directly associated with optimizing a compatible model for inference rather than training?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "PyTorch autograd",
        "explanation": "Computes gradients for training."
      },
      {
        "id": "B",
        "text": "An Adam optimizer",
        "explanation": "Updates trainable parameters."
      },
      {
        "id": "C",
        "text": "A training data collator",
        "explanation": "Prepares training batches."
      },
      {
        "id": "D",
        "text": "TensorRT",
        "explanation": "Optimizes supported models for inference."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Optimizes supported models for inference."
  },
  {
    "id": "GENL-P02-021",
    "domain": "Software Development",
    "topic": "NGC Catalog",
    "question": "A developer needs a prebuilt GPU-optimized AI container instead of manually assembling libraries. Which NVIDIA resource is most relevant?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "A model tokenizer",
        "explanation": "Converts text into tokens."
      },
      {
        "id": "B",
        "text": "NGC Catalog",
        "explanation": "Distributes GPU-optimized containers and other AI artifacts."
      },
      {
        "id": "C",
        "text": "cuML",
        "explanation": "Implements classical ML algorithms."
      },
      {
        "id": "D",
        "text": "NeMo Guardrails",
        "explanation": "Provides application guardrails."
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Distributes GPU-optimized containers and other AI artifacts."
  },
  {
    "id": "GENL-P02-022",
    "domain": "Software Development",
    "topic": "Memory pooling",
    "question": "A GPU preprocessing pipeline repeatedly allocates and frees temporary device buffers. Which technique most directly reduces allocation overhead?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Use a larger language model",
        "explanation": "Increases resource demand."
      },
      {
        "id": "B",
        "text": "Convert all arrays into Python strings",
        "explanation": "Adds conversion overhead."
      },
      {
        "id": "C",
        "text": "Reuse allocations through a device memory pool",
        "explanation": "Reuses allocated memory and reduces allocation overhead."
      },
      {
        "id": "D",
        "text": "Increase the CPU clock rate",
        "explanation": "Does not directly eliminate device allocations."
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "Reuses allocated memory and reduces allocation overhead."
  },
  {
    "id": "GENL-P02-023",
    "domain": "Data Analysis and Visualization",
    "topic": "cuML",
    "question": "After preprocessing a dataset on a GPU, a data scientist wants to run GPU-accelerated K-means clustering. Which library is most appropriate?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "NeMo Guardrails",
        "explanation": "Controls application behavior."
      },
      {
        "id": "B",
        "text": "NGC Catalog",
        "explanation": "Distributes software artifacts."
      },
      {
        "id": "C",
        "text": "cuDF",
        "explanation": "Prepares tabular data but is not the clustering library."
      },
      {
        "id": "D",
        "text": "cuML",
        "explanation": "Provides GPU-accelerated classical ML including clustering."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Provides GPU-accelerated classical ML including clustering."
  },
  {
    "id": "GENL-P02-024",
    "domain": "Experimentation",
    "topic": "Retrieval precision",
    "question": "A retriever returns ten passages, of which only two are relevant. Which metric directly measures the fraction of relevant retrieved passages?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Perplexity",
        "explanation": "Perplexity evaluates token prediction likelihood."
      },
      {
        "id": "B",
        "text": "Time to first token",
        "explanation": "TTFT measures response timing."
      },
      {
        "id": "C",
        "text": "Recall@10",
        "explanation": "Recall measures coverage of relevant items, not their fraction among retrieved items."
      },
      {
        "id": "D",
        "text": "Precision@10",
        "explanation": "Precision is relevant retrieved items divided by retrieved items."
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Precision is relevant retrieved items divided by retrieved items."
  },
  {
    "id": "GENL-P02-025",
    "domain": "Experimentation",
    "topic": "Inference benchmarking",
    "question": "A team enables dynamic batching and observes higher requests per second but worse p95 latency. What is the best next step?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Tune batch size and queue delay against the latency target",
        "explanation": "Benchmarking the trade-off helps meet the service objective."
      },
      {
        "id": "B",
        "text": "Declare the change successful based only on throughput",
        "explanation": "This ignores latency requirements."
      },
      {
        "id": "C",
        "text": "Increase the queue delay without measuring again",
        "explanation": "Further delay may violate the target."
      },
      {
        "id": "D",
        "text": "Retrain the model to reduce classification loss",
        "explanation": "Training loss does not directly address queue delay."
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Benchmarking the trade-off helps meet the service objective."
  }
];

// Source: docs/exams/nca-genl-practice-03.md (independent practice material).
const PRACTICE_03_DATA = [
    {
        "id":  "GENL-P03-001",
        "domain":  "Trustworthy AI",
        "topic":  "Red-teaming",
        "question":  "For building trustworthy AI, what is the main goal of conducting red-teaming during the alignment phase of large language models?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Optimizing inference speed for deployment"
                        },
                        {
                            "id":  "B",
                            "text":  "Detecting and addressing biases, risks and harmful responses"
                        },
                        {
                            "id":  "C",
                            "text":  "Expanding the model\u0027s parameters for improved results"
                        },
                        {
                            "id":  "D",
                            "text":  "Automating data gathering for model fine-tuning"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Red-teaming probes the model with adversarial inputs to reveal safety weaknesses and inform mitigation. It is not primarily a performance or model-scaling method; findings can also inform safety training data."
    },
    {
        "id":  "GENL-P03-002",
        "domain":  "Trustworthy AI",
        "topic":  "Accountability",
        "question":  "Which Trustworthy AI principle focuses on the ethical effects of AI on society, including risks of misuse and unexpected outcomes?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Certification"
                        },
                        {
                            "id":  "B",
                            "text":  "Data Privacy"
                        },
                        {
                            "id":  "C",
                            "text":  "Accountability"
                        },
                        {
                            "id":  "D",
                            "text":  "Legal Responsibility"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Accountability concerns responsibility for AI decisions and their impacts, including oversight and corrective action. Privacy concerns protection of personal information; legal responsibility is narrower in this context."
    },
    {
        "id":  "GENL-P03-003",
        "domain":  "Trustworthy AI",
        "topic":  "Explainability",
        "question":  "Which element in ethical AI development helps ensure systems conform to societal standards and values?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Achieving maximum predictive accuracy"
                        },
                        {
                            "id":  "B",
                            "text":  "Using advanced algorithms for better problem-solving"
                        },
                        {
                            "id":  "C",
                            "text":  "Creating AI independent of human oversight"
                        },
                        {
                            "id":  "D",
                            "text":  "Providing explainable decision processes"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Explainability helps stakeholders understand and scrutinize AI decisions. Accuracy, complexity and autonomy alone do not establish ethical alignment; explainability alone is also insufficient."
    },
    {
        "id":  "GENL-P03-004",
        "domain":  "Trustworthy AI",
        "topic":  "Trustworthy AI principles",
        "question":  "Select two commonly accepted principles for developing trustworthy AI systems.",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Conversational"
                        },
                        {
                            "id":  "B",
                            "text":  "Low latency"
                        },
                        {
                            "id":  "C",
                            "text":  "Privacy"
                        },
                        {
                            "id":  "D",
                            "text":  "Scalability"
                        },
                        {
                            "id":  "E",
                            "text":  "Non-discrimination"
                        }
                    ],
        "correctAnswers":  [
                               "C",
                               "E"
                           ],
        "explanation":  "Privacy protects personal information, and non-discrimination seeks to prevent unjust differential treatment. Conversational ability, latency and scalability are functionality or performance considerations."
    },
    {
        "id":  "GENL-P03-005",
        "domain":  "Trustworthy AI",
        "topic":  "Hallucinations",
        "question":  "What does the term \u0027hallucinations\u0027 refer to in the outputs of large language models?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Generating images from text prompts"
                        },
                        {
                            "id":  "B",
                            "text":  "Outputs that mimic input data closely"
                        },
                        {
                            "id":  "C",
                            "text":  "Responses with grammatical errors"
                        },
                        {
                            "id":  "D",
                            "text":  "Plausible-sounding but factually wrong results"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Hallucination refers to fabricated, factually incorrect or unsupported output. It need not be grammatically correct and can also occur in multimodal systems."
    },
    {
        "id":  "GENL-P03-006",
        "domain":  "Trustworthy AI",
        "topic":  "Data lineage",
        "question":  "Which approach records the origins and transformation history of datasets used by an AI model to support traceability?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Model interpretability"
                        },
                        {
                            "id":  "B",
                            "text":  "Data lineage tracking"
                        },
                        {
                            "id":  "C",
                            "text":  "Data augmentation techniques"
                        },
                        {
                            "id":  "D",
                            "text":  "Adversarial training"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Data lineage records data origins and transformations for traceability and auditing. It does not independently establish the truth or authenticity of generated content."
    },
    {
        "id":  "GENL-P03-007",
        "domain":  "Software Development",
        "topic":  "Docker containers",
        "question":  "How does Docker support the deployment of machine learning models effectively?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Generating new features automatically"
                        },
                        {
                            "id":  "B",
                            "text":  "Ensuring uniform environments for training and inference"
                        },
                        {
                            "id":  "C",
                            "text":  "Lowering resource demands for model training"
                        },
                        {
                            "id":  "D",
                            "text":  "Boosting model accuracy directly"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Containers package software and dependencies for more consistent environments. They do not directly improve accuracy, create features or reduce required training computation. Host drivers and hardware may still differ."
    },
    {
        "id":  "GENL-P03-008",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "Diffusion models",
        "question":  "Which description accurately captures diffusion models in the field of generative AI?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Probabilistic models that add noise gradually and learn to reverse it for generation"
                        },
                        {
                            "id":  "B",
                            "text":  "Discriminative models optimizing gradients for classification"
                        },
                        {
                            "id":  "C",
                            "text":  "Unsupervised models clustering similar points"
                        },
                        {
                            "id":  "D",
                            "text":  "Generative models using transformers to model distributions"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Diffusion models learn to reverse a noise-adding process to generate samples. Transformer-based denoisers are possible (e.g., DiT); the defining characteristic is diffusion/denoising, not the backbone architecture."
    },
    {
        "id":  "GENL-P03-009",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "Backpropagation",
        "question":  "Which algorithm computes gradients of a neural network loss with respect to its parameters by applying the chain rule backward through the computation graph?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Gradient Boosting"
                        },
                        {
                            "id":  "B",
                            "text":  "Principal Component Analysis"
                        },
                        {
                            "id":  "C",
                            "text":  "K-means Clustering"
                        },
                        {
                            "id":  "D",
                            "text":  "Back Propagation"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Backpropagation computes loss gradients using the chain rule. A separate optimizer such as SGD or Adam applies parameter updates; computing gradients is distinct from updating weights."
    },
    {
        "id":  "GENL-P03-010",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "ML lifecycle",
        "question":  "What is the standard sequence of phases in a machine learning project?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Model evaluation, Data preprocessing, Model training, Data collection"
                        },
                        {
                            "id":  "B",
                            "text":  "Model evaluation, Data collection, Data preprocessing, Model training"
                        },
                        {
                            "id":  "C",
                            "text":  "Data preprocessing, Data collection, Model training, Model evaluation"
                        },
                        {
                            "id":  "D",
                            "text":  "Data collection, Data preprocessing, Model training, Model evaluation"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The simplified workflow collects data, prepares it, trains the model and evaluates it. Real projects iterate and also include problem definition, splitting, deployment and monitoring."
    },
    {
        "id":  "GENL-P03-011",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "Sigmoid",
        "question":  "Which option represents an activation function commonly applied in neural networks?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Sigmoid function"
                        },
                        {
                            "id":  "B",
                            "text":  "K-means clustering function"
                        },
                        {
                            "id":  "C",
                            "text":  "Mean Squared Error function"
                        },
                        {
                            "id":  "D",
                            "text":  "Diffusion function"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Sigmoid is a nonlinear activation mapping finite real inputs to values between zero and one. MSE is a loss; K-means is a clustering algorithm."
    },
    {
        "id":  "GENL-P03-012",
        "domain":  "Experimentation",
        "topic":  "Model evaluation",
        "question":  "A labeled classification dataset has independent examples and imbalanced classes. Which validation procedure rotates held-out folds so each development example is validated once while approximately preserving class proportions in each fold?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Simple hold-out with a static test set"
                        },
                        {
                            "id":  "B",
                            "text":  "Stratified k-fold cross-validation"
                        },
                        {
                            "id":  "C",
                            "text":  "Bootstrapping via random samples"
                        },
                        {
                            "id":  "D",
                            "text":  "Grid search for parameter optimization"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Stratified k-fold approximately preserves class proportions in each fold. Stratified hold-out can also be useful; select appropriate metrics and respect group/time constraints where applicable."
    },
    {
        "id":  "GENL-P03-013",
        "domain":  "Software Development",
        "topic":  "ONNX interoperability",
        "question":  "A team exports a supported model to ONNX and uses a compatible optimized runtime. Which TWO statements describe potential benefits without treating faster inference or compression as automatic results of export?",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Exporting to ONNX alone reduces the completed training time"
                        },
                        {
                            "id":  "B",
                            "text":  "Runtime optimizations may reduce inference latency, which must be measured"
                        },
                        {
                            "id":  "C",
                            "text":  "ONNX serialization alone guarantees compression of model weights"
                        },
                        {
                            "id":  "D",
                            "text":  "A standardized graph enables model exchange between compatible tools"
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "D"
                           ],
        "explanation":  "ONNX provides a standardized model representation for interoperability. Compatible optimized runtimes may reduce inference latency, but exporting to ONNX alone guarantees neither faster inference nor compression."
    },
    {
        "id":  "GENL-P03-014",
        "domain":  "Experimentation",
        "topic":  "A/B testing",
        "question":  "An online A/B test randomly assigns independent users to two model variants, with a prespecified primary metric and analysis plan. Which TWO capabilities does this design provide?",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compare the two variants on the prespecified metric in the tested population"
                        },
                        {
                            "id":  "B",
                            "text":  "Estimate the effect of the assigned variant, with uncertainty under the analysis assumptions"
                        },
                        {
                            "id":  "C",
                            "text":  "Guarantee the globally best preprocessing method without testing alternatives"
                        },
                        {
                            "id":  "D",
                            "text":  "Eliminate the need for random assignment and control of confounding factors"
                        }
                    ],
        "correctAnswers":  [
                               "A",
                               "B"
                           ],
        "explanation":  "A and B follow from the randomized comparison under its assumptions: compare the tested variants and estimate their effect with uncertainty. This does not guarantee a global optimum across untested models, hyperparameters, preprocessing or hardware. Randomization and an appropriate analysis remain essential."
    },
    {
        "id":  "GENL-P03-015",
        "domain":  "Software Development",
        "topic":  "ONNX format",
        "question":  "What is the main function of ONNX in deep learning ecosystems?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Standardizing models for cross-framework compatibility"
                        },
                        {
                            "id":  "B",
                            "text":  "Shortening model training periods"
                        },
                        {
                            "id":  "C",
                            "text":  "Shrinking model sizes"
                        },
                        {
                            "id":  "D",
                            "text":  "Distributing research papers"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "ONNX is an open model interchange format. Speed and compression depend on optimization techniques and the execution runtime, not the format alone."
    },
    {
        "id":  "GENL-P03-016",
        "domain":  "Experimentation",
        "topic":  "BLEU",
        "question":  "Which evaluation measure is typically applied to machine translation systems?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "F1 Score"
                        },
                        {
                            "id":  "B",
                            "text":  "BLEU score"
                        },
                        {
                            "id":  "C",
                            "text":  "ROUGE score"
                        },
                        {
                            "id":  "D",
                            "text":  "Perplexity"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "BLEU is a traditional machine-translation metric using modified n-gram precision and a brevity penalty. It does not fully capture semantic quality or fluency; other metrics and human evaluation can complement it."
    },
    {
        "id":  "GENL-P03-017",
        "domain":  "Data Analysis and Visualization",
        "topic":  "N-grams",
        "question":  "For EDA in Natural Language Understanding, which technique is key for examining word relationships in text?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Counting individual word occurrences"
                        },
                        {
                            "id":  "B",
                            "text":  "Conducting sentiment analysis"
                        },
                        {
                            "id":  "C",
                            "text":  "Producing word clouds for visualization"
                        },
                        {
                            "id":  "D",
                            "text":  "Building n-gram models for sequence patterns"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "N-grams capture contiguous sequences of tokens, revealing common phrases and local patterns beyond individual word counts. They do not fully capture long-range semantic dependencies."
    },
    {
        "id":  "GENL-P03-018",
        "domain":  "Experimentation",
        "topic":  "Translation evaluation",
        "question":  "How is the performance of a Transformer model typically measured in translation applications?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Examining lexical variety in translations vs. sources"
                        },
                        {
                            "id":  "B",
                            "text":  "Matching model outputs against human translations on benchmarks"
                        },
                        {
                            "id":  "C",
                            "text":  "Checking consistency of style across text types"
                        },
                        {
                            "id":  "D",
                            "text":  "Assessing syntactic depth vs. professional corpora"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Reference-based evaluation compares candidate translations with human reference translations using metrics such as BLEU. Human assessment and other metrics may complement benchmark results."
    },
    {
        "id":  "GENL-P03-019",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "Autoregressive generation",
        "question":  "What does an autoregressive language model forecast in sequence generation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Next token\u0027s probability based on prior tokens"
                        },
                        {
                            "id":  "B",
                            "text":  "Next token via sampling from historical ones"
                        },
                        {
                            "id":  "C",
                            "text":  "Next token with recurrent or LSTM units only"
                        },
                        {
                            "id":  "D",
                            "text":  "Next token considering both past and future"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Autoregressive models estimate a conditional next-token distribution given previous tokens. Sampling is one decoding method from that distribution, not sampling directly from the historical tokens; greedy decoding is also possible."
    },
    {
        "id":  "GENL-P03-020",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Embedding visualization",
        "question":  "In what scenarios are clustering and visualization methods like t-SNE or UMAP most useful?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Dealing with and filling in missing data values"
                        },
                        {
                            "id":  "B",
                            "text":  "Conducting regression for numerical predictions"
                        },
                        {
                            "id":  "C",
                            "text":  "Lowering data dimensions and plotting clusters visually"
                        },
                        {
                            "id":  "D",
                            "text":  "Extracting and prioritizing key features"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "t-SNE and UMAP are dimensionality-reduction methods commonly used for visualization of high-dimensional embeddings. They do not directly assign cluster labels; apparent clusters need validation."
    },
    {
        "id":  "GENL-P03-021",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Exploratory data analysis",
        "question":  "Why is performing EDA on the dataset crucial when adapting an LLM to a particular task?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To identify data patterns and irregularities"
                        },
                        {
                            "id":  "B",
                            "text":  "To choose the right learning rate"
                        },
                        {
                            "id":  "C",
                            "text":  "To estimate fine-tuning compute needs"
                        },
                        {
                            "id":  "D",
                            "text":  "To set the ideal layer count"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "EDA reveals class imbalance, missing values, duplicates, noise and distribution patterns. These findings inform data preparation and experimental design rather than directly determine model hyperparameters."
    },
    {
        "id":  "GENL-P03-022",
        "domain":  "Software Development",
        "topic":  "TensorRT and ONNX",
        "question":  "Which statement correctly characterizes TensorRT and ONNX?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "TensorRT for deployment, ONNX for model exchange"
                        },
                        {
                            "id":  "B",
                            "text":  "TensorRT for deployment, ONNX for creation"
                        },
                        {
                            "id":  "C",
                            "text":  "TensorRT for creation, ONNX for exchange"
                        },
                        {
                            "id":  "D",
                            "text":  "TensorRT for creation, ONNX for deployment"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "TensorRT optimizes and executes inference on supported NVIDIA GPUs; ONNX standardizes model interchange. ONNX is also frequently part of deployment pipelines, although it is not itself an inference engine."
    },
    {
        "id":  "GENL-P03-023",
        "domain":  "Software Development",
        "topic":  "TensorRT optimization",
        "question":  "Select two optimization features offered by NVIDIA\u0027s TensorRT.",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Data augmentation"
                        },
                        {
                            "id":  "B",
                            "text":  "Variable learning rate"
                        },
                        {
                            "id":  "C",
                            "text":  "Multi-Stream Execution"
                        },
                        {
                            "id":  "D",
                            "text":  "Layer Fusion"
                        },
                        {
                            "id":  "E",
                            "text":  "Residual connections"
                        }
                    ],
        "correctAnswers":  [
                               "C",
                               "D"
                           ],
        "explanation":  "Layer fusion combines compatible operations to reduce overhead. Multi-stream execution enables concurrent work when GPU resources and scheduling permit. The other options concern data, training or architecture."
    },
    {
        "id":  "GENL-P03-024",
        "domain":  "Software Development",
        "topic":  "Subword tokenization",
        "question":  "Why is subword tokenization (like BPE) preferred over word-based methods when preparing text for LLM fine-tuning, especially for uncommon words?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Eliminating punctuation to streamline inputs"
                        },
                        {
                            "id":  "B",
                            "text":  "Splitting words into sub-units for better generalization"
                        },
                        {
                            "id":  "C",
                            "text":  "Fixing vocabulary size to avoid overflow"
                        },
                        {
                            "id":  "D",
                            "text":  "Simplifying computation by removing embeddings"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Subword tokenization represents rare words with reusable units, reducing OOV problems while balancing vocabulary and sequence length. A trained tokenizer typically has a fixed vocabulary; complete coverage depends on its design."
    },
    {
        "id":  "GENL-P03-025",
        "domain":  "Core Machine Learning \u0026 AI Knowledge",
        "topic":  "Layer normalization",
        "question":  "What makes layer normalization vital in Transformer-based architectures?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Improving generalization to unseen data"
                        },
                        {
                            "id":  "B",
                            "text":  "Reducing model size for storage"
                        },
                        {
                            "id":  "C",
                            "text":  "Stabilizing training by normalizing feature inputs"
                        },
                        {
                            "id":  "D",
                            "text":  "Adding sequence position details"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Layer normalization normalizes activations across feature dimensions for each example/token in typical Transformers, improving training stability. It does not encode token position or guarantee elimination of gradient problems."
    }
];

// Source: docs/exams/nca-genl-practice-04.json (independent bilingual practice material).
const PRACTICE_04_DATA = [
  {
    "id": "GENL-P04-001",
    "domain": "Experimentation",
    "topic": "A/B testing",
    "question": "You've created a deep learning model for recommendations and want to assess its performance with A/B testing. What's the rationale for this approach?",
    "questionVi": "Bạn xây dựng mô hình học sâu gợi ý và muốn đánh giá bằng A/B testing. Vì sao nên dùng phương pháp này?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "A/B testing allows for a controlled comparison between two versions of the model, helping to identify the version that performs better.",
        "textVi": "So sánh có kiểm soát hai phiên bản để xác định phiên bản tốt hơn",
        "explanation": "Controlled comparison on predefined metrics is the purpose",
        "explanationVi": "So sánh có kiểm soát theo chỉ số định trước là mục tiêu"
      },
      {
        "id": "B",
        "text": "A/B testing methodologies integrate rationale and technical commentary from the designers of the deep learning model.",
        "textVi": "Tích hợp lý do và nhận xét kỹ thuật của người thiết kế",
        "explanation": "Designer commentary is not essential",
        "explanationVi": "Nhận xét của người thiết kế không phải điều kiện cốt lõi"
      },
      {
        "id": "C",
        "text": "A/B testing ensures that the deep learning model is robust and can handle different variations of input data.",
        "textVi": "Bảo đảm mô hình chịu được mọi biến thể đầu vào",
        "explanation": "Robustness requires separate evaluation",
        "explanationVi": "Độ bền cần đánh giá riêng"
      },
      {
        "id": "D",
        "text": "A/B testing helps in collecting comparative latency data to evaluate the performance of the deep learning model.",
        "textVi": "Thu thập dữ liệu độ trễ so sánh",
        "explanation": "Latency is only one possible metric",
        "explanationVi": "Độ trễ chỉ là một chỉ số có thể đo"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Controlled comparison on predefined metrics is the purpose.",
    "explanationVi": "So sánh có kiểm soát theo chỉ số định trước là mục tiêu."
  },
  {
    "id": "GENL-P04-002",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Instruction-tuned LLM",
    "question": "Compared with traditional task-specific small language models (under 300M parameters), which are common advantages of instruction-tuned LLMs? Select TWO.",
    "questionVi": "So với mô hình ngôn ngữ nhỏ chuyên biệt dưới 300 triệu tham số, lợi thế thường gặp của LLM instruction-tuned là gì? Chọn HAI.",
    "difficulty": "intermediate",
    "type": "multiple",
    "options": [
      {
        "id": "A",
        "text": "Require no labeled data at any training stage.",
        "textVi": "Không cần dữ liệu gán nhãn trong mọi giai đoạn",
        "explanation": "Instruction tuning may use supervised examples",
        "explanationVi": "Instruction tuning có thể dùng ví dụ có giám sát"
      },
      {
        "id": "B",
        "text": "Always have lower latency and higher throughput.",
        "textVi": "Luôn có độ trễ thấp và throughput cao",
        "explanation": "Latency and throughput depend on workload",
        "explanationVi": "Độ trễ và thông lượng phụ thuộc workload"
      },
      {
        "id": "C",
        "text": "Always make predictions easier to explain.",
        "textVi": "Luôn dễ giải thích dự đoán hơn",
        "explanation": "Interpretability is not guaranteed",
        "explanationVi": "Không bảo đảm khả năng giải thích"
      },
      {
        "id": "D",
        "text": "Can perform new tasks from instructions without task-specific fine-tuning.",
        "textVi": "Có thể thực hiện tác vụ mới từ hướng dẫn mà không cần fine-tune riêng",
        "explanation": "Instruction following enables zero-shot task adaptation",
        "explanationVi": "Làm theo hướng dẫn hỗ trợ thích nghi zero-shot"
      },
      {
        "id": "E",
        "text": "Single generic model can do more than one task.",
        "textVi": "Một mô hình tổng quát có thể thực hiện nhiều tác vụ",
        "explanation": "A general model can support multiple tasks",
        "explanationVi": "Một mô hình tổng quát hỗ trợ nhiều tác vụ"
      }
    ],
    "correctAnswers": [
      "D",
      "E"
    ],
    "explanation": "Instruction following enables zero-shot task adaptation. A general model can support multiple tasks.",
    "explanationVi": "Làm theo hướng dẫn hỗ trợ thích nghi zero-shot. Một mô hình tổng quát hỗ trợ nhiều tác vụ."
  },
  {
    "id": "GENL-P04-003",
    "domain": "Software Development",
    "topic": "RAD",
    "question": "Which option represents a core feature of Rapid Application Development (RAD)?",
    "questionVi": "Đâu là đặc điểm cốt lõi của RAD?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Minimal user feedback during the development process.",
        "textVi": "Ít phản hồi người dùng",
        "explanation": "RAD values feedback",
        "explanationVi": "RAD coi trọng phản hồi"
      },
      {
        "id": "B",
        "text": "Linear progression through predefined project phases.",
        "textVi": "Tiến triển tuyến tính qua các giai đoạn định trước",
        "explanation": "This describes waterfall",
        "explanationVi": "Đây là đặc điểm Waterfall"
      },
      {
        "id": "C",
        "text": "Extensive upfront planning before any development.",
        "textVi": "Lập kế hoạch chi tiết trước khi phát triển",
        "explanation": "RAD favors adaptive planning",
        "explanationVi": "RAD ưu tiên kế hoạch thích ứng"
      },
      {
        "id": "D",
        "text": "Iterative prototyping with active user involvement.",
        "textVi": "Lặp lại việc tạo prototype với người dùng tham gia tích cực",
        "explanation": "Iterative prototypes and feedback are central",
        "explanationVi": "Prototype lặp và phản hồi là cốt lõi"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Iterative prototypes and feedback are central.",
    "explanationVi": "Prototype lặp và phản hồi là cốt lõi."
  },
  {
    "id": "GENL-P04-004",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Diffusion",
    "question": "What is the key distinction between forward diffusion and reverse diffusion in diffusion models for Generative AI?",
    "questionVi": "Khác biệt chính giữa forward diffusion và reverse diffusion là gì?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Forward diffusion focuses on generating a sample from a given noise vector, while reverse diffusion reverses the process by estimating the latent space representation of a given sample.",
        "textVi": "Forward sinh mẫu từ nhiễu, reverse ước lượng latent của mẫu",
        "explanation": "The directions are reversed",
        "explanationVi": "Hai chiều bị đảo ngược"
      },
      {
        "id": "B",
        "text": "Forward diffusion uses feed-forward networks, while reverse diffusion uses recurrent networks.",
        "textVi": "Forward dùng mạng feed-forward, reverse dùng mạng hồi quy",
        "explanation": "Architecture type does not define diffusion direction",
        "explanationVi": "Kiến trúc mạng không quyết định chiều diffusion"
      },
      {
        "id": "C",
        "text": "Forward diffusion uses bottom-up processing, while reverse diffusion uses top-down processing to generate samples from noise vectors.",
        "textVi": "Forward xử lý bottom-up, reverse xử lý top-down để sinh mẫu từ nhiễu",
        "explanation": "These processing labels do not define diffusion",
        "explanationVi": "Các nhãn xử lý này không định nghĩa diffusion"
      },
      {
        "id": "D",
        "text": "Forward diffusion focuses on progressively injecting noise into data, while reverse diffusion focuses on generating new samples from the given noise vectors.",
        "textVi": "Forward thêm nhiễu dần, reverse sinh mẫu từ nhiễu",
        "explanation": "Forward corrupts data and reverse learns denoising",
        "explanationVi": "Forward làm nhiễu dữ liệu, reverse học khử nhiễu"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Forward corrupts data and reverse learns denoising.",
    "explanationVi": "Forward làm nhiễu dữ liệu, reverse học khử nhiễu."
  },
  {
    "id": "GENL-P04-005",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Multi-head attention",
    "question": "In transformer-based LLMs, how does multi-head attention enhance model performance over single-head attention, especially for intricate NLP tasks?",
    "questionVi": "Multi-head attention cải thiện khả năng biểu diễn so với single-head như thế nào?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Multi-head attention reduces the model's memory footprint by sharing weights across heads.",
        "textVi": "Giảm bộ nhớ nhờ chia sẻ trọng số giữa các head",
        "explanation": "Standard heads have distinct projections",
        "explanationVi": "Các head chuẩn có phép chiếu riêng"
      },
      {
        "id": "B",
        "text": "Multi-head attention allows the model to focus on multiple aspects of the input sequence simultaneously.",
        "textVi": "Chú ý đồng thời đến nhiều khía cạnh của chuỗi đầu vào",
        "explanation": "Heads can learn different relationships",
        "explanationVi": "Các head có thể học quan hệ khác nhau"
      },
      {
        "id": "C",
        "text": "Multi-head attention eliminates the need for positional encodings in the input sequence.",
        "textVi": "Loại bỏ nhu cầu thông tin vị trí",
        "explanation": "Order still needs positional information",
        "explanationVi": "Vẫn cần thông tin thứ tự"
      },
      {
        "id": "D",
        "text": "Multi-head attention simplifies the training process by reducing the number of parameters.",
        "textVi": "Đơn giản hóa training nhờ giảm số tham số",
        "explanation": "Head count alone does not determine parameter count",
        "explanationVi": "Số head không tự quyết định số tham số"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Heads can learn different relationships.",
    "explanationVi": "Các head có thể học quan hệ khác nhau."
  },
  {
    "id": "GENL-P04-006",
    "domain": "Data Analysis and Visualization",
    "topic": "Cosine similarity",
    "question": "Which metric is typically employed to gauge the semantic similarity between two text segments?",
    "questionVi": "Chỉ số nào thường dùng đo tương đồng ngữ nghĩa giữa hai đoạn văn bản?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Hamming distance",
        "textVi": "Khoảng cách Hamming",
        "explanation": "Hamming counts differing positions",
        "explanationVi": "Hamming đếm vị trí khác nhau"
      },
      {
        "id": "B",
        "text": "Cosine similarity",
        "textVi": "Cosine similarity",
        "explanation": "Cosine compares embedding directions",
        "explanationVi": "Cosine so sánh hướng vector nhúng"
      },
      {
        "id": "C",
        "text": "Jaccard similarity",
        "textVi": "Jaccard similarity",
        "explanation": "Jaccard compares set overlap",
        "explanationVi": "Jaccard đo giao trên hợp của tập hợp"
      },
      {
        "id": "D",
        "text": "Euclidean distance",
        "textVi": "Khoảng cách Euclidean",
        "explanation": "Euclidean can also compare embeddings but cosine is a common choice",
        "explanationVi": "Euclidean cũng dùng được nhưng cosine là lựa chọn phổ biến"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Cosine compares embedding directions.",
    "explanationVi": "Cosine so sánh hướng vector nhúng."
  },
  {
    "id": "GENL-P04-007",
    "domain": "Experimentation",
    "topic": "Stratified cross-validation",
    "question": "For assessing a fine-tuned LLM on a text classification task which experimental method provides reliable performance estimates with imbalanced datasets?",
    "questionVi": "Phương pháp thực nghiệm nào phù hợp đánh giá LLM fine-tune phân loại văn bản mất cân bằng?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Single hold-out validation with a fixed test set.",
        "textVi": "Hold-out đơn với tập test cố định",
        "explanation": "A single split may be sensitive to sampling",
        "explanationVi": "Một lần chia có thể nhạy với lấy mẫu"
      },
      {
        "id": "B",
        "text": "Stratified k-fold cross-validation.",
        "textVi": "Stratified k-fold cross-validation",
        "explanation": "Stratification approximately preserves class ratios",
        "explanationVi": "Stratification giữ gần đúng tỷ lệ lớp"
      },
      {
        "id": "C",
        "text": "Bootstrapping with random sampling.",
        "textVi": "Bootstrap lấy mẫu ngẫu nhiên",
        "explanation": "Bootstrap estimates uncertainty and can be stratified",
        "explanationVi": "Bootstrap ước lượng bất định và cũng có thể phân tầng"
      },
      {
        "id": "D",
        "text": "Grid search for hyperparameter tuning.",
        "textVi": "Grid search tối ưu hyperparameter",
        "explanation": "Grid search selects settings rather than independently evaluating them",
        "explanationVi": "Grid search chọn cấu hình chứ không đánh giá độc lập"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Stratification approximately preserves class ratios.",
    "explanationVi": "Stratification giữ gần đúng tỷ lệ lớp."
  },
  {
    "id": "GENL-P04-008",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Transfer learning",
    "question": "You're developing an app to classify animal images and need to train a neural model but labeled data is scarce. Which method can leverage pre-trained model knowledge to boost your new model's performance?",
    "questionVi": "Bạn thiếu ảnh động vật có nhãn. Phương pháp nào tận dụng kiến thức mô hình pretrained?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Dropout",
        "textVi": "Dropout",
        "explanation": "Regularization does not transfer knowledge",
        "explanationVi": "Regularization không chuyển giao kiến thức"
      },
      {
        "id": "B",
        "text": "Random initialization",
        "textVi": "Khởi tạo ngẫu nhiên",
        "explanation": "Random initialization discards pretrained weights",
        "explanationVi": "Khởi tạo ngẫu nhiên không tận dụng trọng số cũ"
      },
      {
        "id": "C",
        "text": "Transfer learning",
        "textVi": "Transfer learning",
        "explanation": "Transfer learning reuses learned representations",
        "explanationVi": "Transfer learning tái sử dụng biểu diễn đã học"
      },
      {
        "id": "D",
        "text": "Early stopping",
        "textVi": "Early stopping",
        "explanation": "Early stopping controls overfitting",
        "explanationVi": "Early stopping hạn chế overfitting"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "Transfer learning reuses learned representations.",
    "explanationVi": "Transfer learning tái sử dụng biểu diễn đã học."
  },
  {
    "id": "GENL-P04-009",
    "domain": "Experimentation",
    "topic": "BLEU and ROUGE",
    "question": "What sets BLEU scores apart from ROUGE scores in assessing natural language processing models?",
    "questionVi": "BLEU khác ROUGE như thế nào trong đánh giá NLP?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "BLEU scores determine the fluency of text generation, while ROUGE scores rate the uniqueness of generated text.",
        "textVi": "BLEU đo độ trôi chảy, ROUGE đo tính độc đáo",
        "explanation": "Neither directly measures these properties",
        "explanationVi": "Không chỉ số nào đo trực tiếp hai thuộc tính này"
      },
      {
        "id": "B",
        "text": "BLEU scores analyze syntactic structures, while ROUGE scores evaluate semantic accuracy.",
        "textVi": "BLEU phân tích cú pháp, ROUGE đo chính xác ngữ nghĩa",
        "explanation": "Both primarily use lexical overlap",
        "explanationVi": "Cả hai chủ yếu dựa trên trùng khớp từ"
      },
      {
        "id": "C",
        "text": "BLEU scores evaluate the 'precision' of translations, while ROUGE scores focus on the 'recall' of summarized text.",
        "textVi": "BLEU thiên về precision của bản dịch, ROUGE thiên về recall của bản tóm tắt",
        "explanation": "BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented",
        "explanationVi": "BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall"
      },
      {
        "id": "D",
        "text": "BLEU scores measure model efficiency, whereas ROUGE scores assess computational complexity.",
        "textVi": "BLEU đo hiệu suất, ROUGE đo độ phức tạp tính toán",
        "explanation": "Neither measures compute efficiency",
        "explanationVi": "Không đo hiệu quả tính toán"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented.",
    "explanationVi": "BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall."
  },
  {
    "id": "GENL-P04-010",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Zero-shot learning",
    "question": "For an NLP application, which strategy best enables zero-shot classification into classes without task-specific training examples?",
    "questionVi": "Chiến lược nào phù hợp phân loại zero-shot vào các lớp chưa có ví dụ huấn luyện theo tác vụ?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Use a pre-trained language model with semantic embeddings.",
        "textVi": "Dùng mô hình pretrained với semantic embeddings",
        "explanation": "Use label descriptions with similarity, NLI or prompting",
        "explanationVi": "Kết hợp mô tả nhãn với similarity, NLI hoặc prompting"
      },
      {
        "id": "B",
        "text": "Use rule-based systems to manually define the characteristics of each category.",
        "textVi": "Dùng luật thủ công mô tả từng lớp",
        "explanation": "Rules are not learned zero-shot generalization",
        "explanationVi": "Luật không phải khả năng khái quát zero-shot đã học"
      },
      {
        "id": "C",
        "text": "Train the new model from scratch for each new category encountered.",
        "textVi": "Huấn luyện lại từ đầu cho từng lớp mới",
        "explanation": "Retraining defeats zero-shot adaptation",
        "explanationVi": "Huấn luyện lại trái mục tiêu zero-shot"
      },
      {
        "id": "D",
        "text": "Use a large labeled dataset for each possible category.",
        "textVi": "Dùng tập dữ liệu gán nhãn lớn cho mỗi lớp",
        "explanation": "Task-specific labeled examples contradict zero-shot evaluation",
        "explanationVi": "Ví dụ gán nhãn theo tác vụ trái điều kiện zero-shot"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Use label descriptions with similarity, NLI or prompting.",
    "explanationVi": "Kết hợp mô tả nhãn với similarity, NLI hoặc prompting."
  },
  {
    "id": "GENL-P04-011",
    "domain": "Experimentation",
    "topic": "Cross-validation",
    "question": "You can access training data but not test data. Which assessment technique can evaluate your AI model's performance?",
    "questionVi": "Chỉ có dữ liệu training, không có test riêng. Kỹ thuật nào ước lượng hiệu năng mô hình?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Cross-validation",
        "textVi": "Cross-validation",
        "explanation": "Rotating held-out folds estimates generalization",
        "explanationVi": "Luân phiên fold giữ lại để ước lượng khái quát"
      },
      {
        "id": "B",
        "text": "Randomized controlled trial",
        "textVi": "Thử nghiệm ngẫu nhiên có đối chứng",
        "explanation": "Requires a suitable intervention evaluation setup",
        "explanationVi": "Cần thiết kế đánh giá can thiệp phù hợp"
      },
      {
        "id": "C",
        "text": "Average entropy approximation",
        "textVi": "Xấp xỉ entropy trung bình",
        "explanation": "Not a general performance estimation method",
        "explanationVi": "Không phải phương pháp đánh giá chung"
      },
      {
        "id": "D",
        "text": "Greedy decoding",
        "textVi": "Greedy decoding",
        "explanation": "A generation method, not validation",
        "explanationVi": "Là cách sinh token chứ không phải validation"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Rotating held-out folds estimates generalization.",
    "explanationVi": "Luân phiên fold giữ lại để ước lượng khái quát."
  },
  {
    "id": "GENL-P04-012",
    "domain": "Software Development",
    "topic": "LangChain",
    "question": "What is the core function of LangChain within an LLM workflow?",
    "questionVi": "Chức năng cốt lõi của LangChain trong workflow LLM là gì?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "To act as a replacement for traditional programming languages.",
        "textVi": "Thay thế ngôn ngữ lập trình",
        "explanation": "It is a software framework",
        "explanationVi": "Là framework phần mềm"
      },
      {
        "id": "B",
        "text": "To reduce the size of AI foundation models.",
        "textVi": "Giảm kích thước foundation model",
        "explanation": "It is not compression",
        "explanationVi": "Không phải công cụ nén"
      },
      {
        "id": "C",
        "text": "To orchestrate LLM components into complex workflows.",
        "textVi": "Điều phối các thành phần LLM thành workflow phức tạp",
        "explanation": "It connects models, tools and data",
        "explanationVi": "Kết nối model, tool và dữ liệu"
      },
      {
        "id": "D",
        "text": "To directly manage the hardware resources used by LLMs.",
        "textVi": "Quản lý trực tiếp phần cứng",
        "explanation": "It is not a hardware resource manager",
        "explanationVi": "Không quản lý tài nguyên phần cứng trực tiếp"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "It connects models, tools and data.",
    "explanationVi": "Kết nối model, tool và dữ liệu."
  },
  {
    "id": "GENL-P04-013",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Transformer",
    "question": "Transformers excel in language modeling due to their architecture being well-suited for managing which aspect?",
    "questionVi": "Transformer nổi trội trong language modeling nhờ khả năng xử lý khía cạnh nào?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Translations",
        "textVi": "Dịch thuật",
        "explanation": "Translation is an application",
        "explanationVi": "Dịch thuật là ứng dụng"
      },
      {
        "id": "B",
        "text": "Long sequences",
        "textVi": "Chuỗi dài",
        "explanation": "Attention captures long-range dependencies within context limits",
        "explanationVi": "Attention học phụ thuộc xa trong giới hạn context"
      },
      {
        "id": "C",
        "text": "Class tokens",
        "textVi": "Class token",
        "explanation": "Class tokens are architecture-specific",
        "explanationVi": "Class token phụ thuộc kiến trúc"
      },
      {
        "id": "D",
        "text": "Embeddings",
        "textVi": "Embedding",
        "explanation": "Embeddings are not unique to Transformers",
        "explanationVi": "Embedding không riêng Transformer"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Attention captures long-range dependencies within context limits.",
    "explanationVi": "Attention học phụ thuộc xa trong giới hạn context."
  },
  {
    "id": "GENL-P04-014",
    "domain": "Experimentation",
    "topic": "Fine-tuning evaluation",
    "question": "For fine-tuning an LLM for text classification, which metric is commonly used to assess predictive quality?",
    "questionVi": "Khi fine-tune LLM cho phân loại văn bản, chỉ số nào thường dùng đánh giá chất lượng?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Accuracy on a validation set",
        "textVi": "Accuracy trên validation set",
        "explanation": "Accuracy measures classification quality, subject to class balance",
        "explanationVi": "Accuracy đo chất lượng phân loại, cần xét cân bằng lớp"
      },
      {
        "id": "B",
        "text": "Model size",
        "textVi": "Kích thước model",
        "explanation": "Size measures resource footprint",
        "explanationVi": "Kích thước đo tài nguyên"
      },
      {
        "id": "C",
        "text": "Number of layers",
        "textVi": "Số layer",
        "explanation": "Layer count describes architecture",
        "explanationVi": "Số layer mô tả kiến trúc"
      },
      {
        "id": "D",
        "text": "Training duration",
        "textVi": "Thời gian training",
        "explanation": "Duration measures training cost",
        "explanationVi": "Thời gian đo chi phí training"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Accuracy measures classification quality, subject to class balance.",
    "explanationVi": "Accuracy đo chất lượng phân loại, cần xét cân bằng lớp."
  },
  {
    "id": "GENL-P04-015",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Data augmentation",
    "question": "What is the main goal of using different image transformation methods (like flipping, rotation, zooming) on a dataset?",
    "questionVi": "Mục tiêu chính của lật, xoay, zoom ảnh trên tập training là gì?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "To artificially expand the dataset's size and improve the model's ability to generalize.",
        "textVi": "Tăng dữ liệu hiệu dụng và khả năng khái quát",
        "explanation": "Label-preserving augmentation increases diversity",
        "explanationVi": "Augmentation giữ đúng nhãn làm tăng đa dạng"
      },
      {
        "id": "B",
        "text": "To reduce the computational resources required for training deep learning models.",
        "textVi": "Giảm tài nguyên tính toán huấn luyện",
        "explanation": "Compute can increase",
        "explanationVi": "Tính toán có thể tăng"
      },
      {
        "id": "C",
        "text": "To simplify the model's architecture, making it easier to interpret the results.",
        "textVi": "Đơn giản hóa kiến trúc",
        "explanation": "Architecture is unchanged",
        "explanationVi": "Kiến trúc không đổi"
      },
      {
        "id": "D",
        "text": "To ensure perfect alignment and uniformity across all images in the dataset.",
        "textVi": "Bảo đảm mọi ảnh đồng nhất hoàn hảo",
        "explanation": "Augmentation deliberately introduces variation",
        "explanationVi": "Augmentation chủ động tạo biến thể"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "Label-preserving augmentation increases diversity.",
    "explanationVi": "Augmentation giữ đúng nhãn làm tăng đa dạng."
  },
  {
    "id": "GENL-P04-016",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Layer normalization",
    "question": "In transformer-based large language models how does layer normalization address issues in training deep neural networks?",
    "questionVi": "Layer normalization giúp huấn luyện Transformer như thế nào?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "It reduces the computational complexity by normalizing the input embeddings.",
        "textVi": "Giảm độ phức tạp tính toán bằng chuẩn hóa embedding",
        "explanation": "Normalization adds operations",
        "explanationVi": "Chuẩn hóa thêm phép tính"
      },
      {
        "id": "B",
        "text": "It stabilizes training by normalizing activations across the feature dimension.",
        "textVi": "Ổn định huấn luyện bằng chuẩn hóa activation theo chiều đặc trưng",
        "explanation": "It controls activation scale and supports stable optimization",
        "explanationVi": "Kiểm soát thang activation và hỗ trợ tối ưu ổn định"
      },
      {
        "id": "C",
        "text": "It increases the model's capacity by adding additional parameters to each layer.",
        "textVi": "Tăng năng lực model chủ yếu bằng thêm tham số",
        "explanation": "Affine parameters are not its primary purpose",
        "explanationVi": "Tham số affine không phải mục đích chính"
      },
      {
        "id": "D",
        "text": "It replaces the attention mechanism to improve sequence processing efficiency.",
        "textVi": "Thay attention để xử lý chuỗi hiệu quả",
        "explanation": "It complements attention",
        "explanationVi": "Bổ trợ attention"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "It controls activation scale and supports stable optimization.",
    "explanationVi": "Kiểm soát thang activation và hỗ trợ tối ưu ổn định."
  },
  {
    "id": "GENL-P04-017",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Emotion classification",
    "question": "Which pretrained Transformer architecture is suitable for bidirectional contextual representations with a classification head for text emotion classification?",
    "questionVi": "Kiến trúc Transformer pretrained nào phù hợp để tạo biểu diễn ngữ cảnh hai chiều và gắn classification head cho phân loại cảm xúc văn bản?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Autoencoder for input reconstruction.",
        "textVi": "Autoencoder tái tạo đầu vào",
        "explanation": "Reconstruction is not the specified classification architecture",
        "explanationVi": "Tái tạo không phải kiến trúc phân loại yêu cầu"
      },
      {
        "id": "B",
        "text": "Siamese model for pairwise similarity.",
        "textVi": "Siamese model so sánh hai đầu vào",
        "explanation": "Pairwise similarity is not the stated goal",
        "explanationVi": "So sánh cặp không phải mục tiêu"
      },
      {
        "id": "C",
        "text": "Encoder-only Transformer.",
        "textVi": "Encoder-only Transformer",
        "explanation": "An encoder provides bidirectional contextual features",
        "explanationVi": "Encoder tạo đặc trưng ngữ cảnh hai chiều"
      },
      {
        "id": "D",
        "text": "SVM with TF-IDF features.",
        "textVi": "SVM trên đặc trưng TF-IDF",
        "explanation": "SVM can classify but is not a contextual Transformer encoder",
        "explanationVi": "SVM có thể phân loại nhưng không phải Transformer encoder"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "An encoder provides bidirectional contextual features.",
    "explanationVi": "Encoder tạo đặc trưng ngữ cảnh hai chiều."
  },
  {
    "id": "GENL-P04-018",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Vanishing gradient",
    "question": "In neural networks what does the vanishing gradient problem describe?",
    "questionVi": "Vanishing gradient trong mạng nơ-ron là gì?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "The problem of overfitting in neural networks where the model performs well on the training data but poorly on new unseen data.",
        "textVi": "Overfitting trên training data",
        "explanation": "Overfitting is a generalization issue",
        "explanationVi": "Overfitting là vấn đề khái quát"
      },
      {
        "id": "B",
        "text": "The issue of gradients becoming too large during backpropagation, leading to unstable training.",
        "textVi": "Gradient quá lớn khi backpropagation",
        "explanation": "This is exploding gradient",
        "explanationVi": "Đây là exploding gradient"
      },
      {
        "id": "C",
        "text": "The problem of underfitting in neural networks, where the model fails to capture the underlying patterns in the data.",
        "textVi": "Underfitting do model không học được quy luật",
        "explanation": "Underfitting is a fit-quality issue",
        "explanationVi": "Underfitting là vấn đề độ phù hợp"
      },
      {
        "id": "D",
        "text": "The issue of gradients becoming too small during backpropagation",
        "textVi": "Gradient quá nhỏ khi backpropagation",
        "explanation": "Tiny gradients hinder weight updates",
        "explanationVi": "Gradient quá nhỏ cản trở cập nhật trọng số"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Tiny gradients hinder weight updates.",
    "explanationVi": "Gradient quá nhỏ cản trở cập nhật trọng số."
  },
  {
    "id": "GENL-P04-019",
    "domain": "Software Development",
    "topic": "Regex",
    "question": "Which tool is appropriate for choosing training data based on certain keywords?",
    "questionVi": "Công cụ nào phù hợp lọc dữ liệu huấn luyện theo từ khóa?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "ActionScript",
        "textVi": "ActionScript",
        "explanation": "Multimedia scripting language",
        "explanationVi": "Ngôn ngữ script đa phương tiện"
      },
      {
        "id": "B",
        "text": "Tableau dashboard",
        "textVi": "Tableau dashboard",
        "explanation": "Visualization tool",
        "explanationVi": "Công cụ trực quan hóa"
      },
      {
        "id": "C",
        "text": "JSON parser",
        "textVi": "JSON parser",
        "explanation": "Parses structured data",
        "explanationVi": "Phân tích dữ liệu cấu trúc"
      },
      {
        "id": "D",
        "text": "Regular expression filter",
        "textVi": "Regular expression filter",
        "explanation": "Regex matches text patterns",
        "explanationVi": "Regex khớp mẫu văn bản"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "explanation": "Regex matches text patterns.",
    "explanationVi": "Regex khớp mẫu văn bản."
  },
  {
    "id": "GENL-P04-020",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "QKV",
    "question": "In the Transformer architecture which statement accurately describes the Q (query), K (key), and V (value) matrices?",
    "questionVi": "Phát biểu nào mô tả chính xác Q, K, V trong Transformer?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Q, K and V are randomly initialized weight matrices used for positional encoding.",
        "textVi": "Q K V là trọng số khởi tạo ngẫu nhiên để mã hóa vị trí",
        "explanation": "Q K V are projected representations, not position weights",
        "explanationVi": "Q K V là biểu diễn qua phép chiếu, không phải trọng số vị trí"
      },
      {
        "id": "B",
        "text": "K alone determines attention scores without Q.",
        "textVi": "Chỉ K quyết định attention score, không cần Q",
        "explanation": "Scores depend jointly on Q and K",
        "explanationVi": "Score phụ thuộc cả Q và K"
      },
      {
        "id": "C",
        "text": "Q represents the query vector used to retrieve relevant information from the input sequence.",
        "textVi": "Q biểu diễn truy vấn dùng tìm thông tin liên quan",
        "explanation": "Q expresses what information is sought",
        "explanationVi": "Q biểu diễn thông tin cần tìm"
      },
      {
        "id": "D",
        "text": "V is used to calculate the positional embeddings for each token in the input sequence.",
        "textVi": "V tính positional embedding cho mỗi token",
        "explanation": "V supplies content for the weighted sum",
        "explanationVi": "V cung cấp nội dung cho tổng có trọng số"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "explanation": "Q expresses what information is sought.",
    "explanationVi": "Q biểu diễn thông tin cần tìm."
  },
  {
    "id": "GENL-P04-021",
    "domain": "Experimentation",
    "topic": "Hyperparameter tuning",
    "question": "What is the goal of hyperparameter tuning?",
    "questionVi": "Mục đích của hyperparameter tuning là gì?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "To achieve the fastest training time possible.",
        "textVi": "Đạt thời gian training nhanh nhất",
        "explanation": "Speed may be one objective but not the only one",
        "explanationVi": "Tốc độ có thể là một mục tiêu nhưng không duy nhất"
      },
      {
        "id": "B",
        "text": "To find the most performant model settings for a task.",
        "textVi": "Tìm cấu hình model tốt nhất theo mục tiêu tác vụ",
        "explanation": "Select settings using validation or cross-validation",
        "explanationVi": "Chọn cấu hình bằng validation hoặc cross-validation"
      },
      {
        "id": "C",
        "text": "To generate more features.",
        "textVi": "Sinh thêm feature",
        "explanation": "Feature generation is separate",
        "explanationVi": "Sinh feature là việc riêng"
      },
      {
        "id": "D",
        "text": "To implement dropout.",
        "textVi": "Áp dụng dropout",
        "explanation": "Dropout is one possible hyperparameter",
        "explanationVi": "Dropout là một hyperparameter có thể điều chỉnh"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Select settings using validation or cross-validation.",
    "explanationVi": "Chọn cấu hình bằng validation hoặc cross-validation."
  },
  {
    "id": "GENL-P04-022",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "Activation functions",
    "question": "When evaluating ReLU versus sigmoid activation functions which assertion holds true?",
    "questionVi": "Phát biểu đúng khi so sánh ReLU và sigmoid?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "ReLU is a linear function while sigmoid is non-linear.",
        "textVi": "ReLU tuyến tính, sigmoid phi tuyến",
        "explanation": "ReLU is globally nonlinear",
        "explanationVi": "ReLU phi tuyến trên toàn miền"
      },
      {
        "id": "B",
        "text": "ReLU is generally simpler to compute, while sigmoid is suitable for binary probability outputs.",
        "textVi": "ReLU thường tính toán đơn giản hơn, sigmoid phù hợp đầu ra xác suất nhị phân",
        "explanation": "ReLU is simple and sigmoid maps logits to (0,1)",
        "explanationVi": "ReLU đơn giản và sigmoid ánh xạ logit vào (0,1)"
      },
      {
        "id": "C",
        "text": "ReLU is less computationally efficient than sigmoid, but it is more accurate than sigmoid.",
        "textVi": "ReLU tính toán kém hiệu quả hơn nhưng chính xác hơn",
        "explanation": "Neither guarantees better accuracy",
        "explanationVi": "Không hàm nào bảo đảm chính xác hơn"
      },
      {
        "id": "D",
        "text": "ReLU and sigmoid both have a range of 0 to 1.",
        "textVi": "Cả hai có miền đầu ra 0 đến 1",
        "explanation": "ReLU is unbounded above",
        "explanationVi": "ReLU không bị chặn trên"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "ReLU is simple and sigmoid maps logits to (0,1).",
    "explanationVi": "ReLU đơn giản và sigmoid ánh xạ logit vào (0,1)."
  },
  {
    "id": "GENL-P04-023",
    "domain": "Trustworthy AI",
    "topic": "Input screening",
    "question": "When building an LLM orchestration for chat functions how can you reduce time and compute for protecting against unsuitable inputs?",
    "questionVi": "Trong orchestration chatbot LLM, cách nào giảm thời gian và tính toán khi lọc đầu vào không phù hợp?",
    "difficulty": "intermediate",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Using an embedding classifier",
        "textVi": "Dùng embedding classifier",
        "explanation": "A lightweight classifier can screen before expensive generation",
        "explanationVi": "Classifier nhẹ lọc trước khi sinh tốn tài nguyên"
      },
      {
        "id": "B",
        "text": "Using structured output to call tools",
        "textVi": "Dùng structured output gọi tool",
        "explanation": "Tool schemas do not classify input safety",
        "explanationVi": "Schema tool không phân loại an toàn đầu vào"
      },
      {
        "id": "C",
        "text": "Using a well-refined text generation prompt",
        "textVi": "Tinh chỉnh prompt sinh văn bản",
        "explanation": "Generation prompts still invoke the model",
        "explanationVi": "Prompt sinh vẫn gọi model"
      },
      {
        "id": "D",
        "text": "Using chain-of-thought reasoning",
        "textVi": "Dùng chain-of-thought",
        "explanation": "Reasoning does not directly provide cheap screening",
        "explanationVi": "Reasoning không trực tiếp lọc với chi phí thấp"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "explanation": "A lightweight classifier can screen before expensive generation.",
    "explanationVi": "Classifier nhẹ lọc trước khi sinh tốn tài nguyên."
  },
  {
    "id": "GENL-P04-024",
    "domain": "Data Analysis and Visualization",
    "topic": "t-SNE",
    "question": "You're handling a project that requires analyzing and displaying a vast dataset. Which method can reduce its dimensionality and show it in a reduced space?",
    "questionVi": "Phương pháp nào giảm chiều tập dữ liệu và biểu diễn trong không gian ít chiều?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "Support Vector Machines (SVM)",
        "textVi": "SVM",
        "explanation": "Supervised classification or regression",
        "explanationVi": "Phân loại hoặc hồi quy có giám sát"
      },
      {
        "id": "B",
        "text": "T-distributed Stochastic Neighbor Embedding (t-SNE)",
        "textVi": "t-SNE",
        "explanation": "Nonlinear dimensionality reduction for visualization",
        "explanationVi": "Giảm chiều phi tuyến để trực quan hóa"
      },
      {
        "id": "C",
        "text": "K-means clustering",
        "textVi": "K-means",
        "explanation": "Clustering assigns groups rather than coordinates",
        "explanationVi": "Clustering gán nhóm thay vì tọa độ"
      },
      {
        "id": "D",
        "text": "Random Forests",
        "textVi": "Random Forest",
        "explanation": "Tree ensemble for prediction",
        "explanationVi": "Ensemble cây để dự đoán"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "Nonlinear dimensionality reduction for visualization.",
    "explanationVi": "Giảm chiều phi tuyến để trực quan hóa."
  },
  {
    "id": "GENL-P04-025",
    "domain": "Core Machine Learning and AI Knowledge",
    "topic": "NER",
    "question": "What is the main objective of the NLP method known as Named Entity Recognition (NER)?",
    "questionVi": "Mục tiêu chính của Named Entity Recognition (NER) là gì?",
    "difficulty": "fundamental",
    "type": "single",
    "options": [
      {
        "id": "A",
        "text": "To generate natural language responses.",
        "textVi": "Sinh câu trả lời tự nhiên",
        "explanation": "Text generation is different",
        "explanationVi": "Sinh văn bản là tác vụ khác"
      },
      {
        "id": "B",
        "text": "To identify and classify entity spans in text.",
        "textVi": "Nhận diện và phân loại từ hoặc cụm từ là thực thể trong văn bản",
        "explanation": "NER finds entity spans and types",
        "explanationVi": "NER tìm đoạn thực thể và loại thực thể"
      },
      {
        "id": "C",
        "text": "To analyze sentiment and emotions in text.",
        "textVi": "Phân tích cảm xúc",
        "explanation": "Sentiment classifies opinions or emotions",
        "explanationVi": "Sentiment phân loại quan điểm hoặc cảm xúc"
      },
      {
        "id": "D",
        "text": "To perform language translation.",
        "textVi": "Dịch ngôn ngữ",
        "explanation": "Translation converts languages",
        "explanationVi": "Dịch chuyển đổi ngôn ngữ"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "explanation": "NER finds entity spans and types.",
    "explanationVi": "NER tìm đoạn thực thể và loại thực thể."
  }
];

// Source: docs/exams/nca-genl-practice-05.json (independent bilingual practice material).
const PRACTICE_05_DATA = [
  {
    "sourceSet": 2,
    "sourceQuestion": 1,
    "sourceLevel": "INTERMEDIATE",
    "question": "A multi-node AI cluster must share small configuration files and scripts. Which storage is most appropriate?",
    "questionVi": "Cụm AI nhiều node cần chia sẻ file cấu hình và script nhỏ. Loại lưu trữ nào phù hợp nhất?",
    "options": [
      {
        "id": "A",
        "text": "Local NVMe per node",
        "textVi": "NVMe riêng từng node"
      },
      {
        "id": "B",
        "text": "Network File System (NFS)",
        "textVi": "Hệ thống tệp qua mạng"
      },
      {
        "id": "C",
        "text": "GPU HBM",
        "textVi": "Bộ nhớ HBM trên GPU"
      },
      {
        "id": "D",
        "text": "TensorRT engine storage",
        "textVi": "Lưu TensorRT engine"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-001",
    "topic": "Shared configuration storage",
    "domain": "Software Development",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "NFS provides a shared file namespace accessible by multiple nodes, suitable for small configuration files and scripts. Local NVMe is node-local; GPU HBM is device memory; a TensorRT engine is an artifact, not a shared filesystem.",
    "explanationVi": "NFS cung cấp hệ thống tệp dùng chung giữa các node, phù hợp chia sẻ cấu hình và script nhỏ. NVMe cục bộ không tự chia sẻ tệp; HBM là bộ nhớ GPU; TensorRT engine là artifact chứ không phải hệ thống tệp. Không suy rộng rằng NFS luôn tốt nhất cho dữ liệu huấn luyện lớn."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 2,
    "sourceLevel": "INTERMEDIATE",
    "question": "A trained recommender produces suggestions for new purchase data without updating weights. What process is this?",
    "questionVi": "Mô hình gợi ý đã train tạo đề xuất từ dữ liệu mua hàng mới mà không cập nhật weights. Đây là quá trình gì?",
    "options": [
      {
        "id": "A",
        "text": "Training",
        "textVi": "Huấn luyện"
      },
      {
        "id": "B",
        "text": "Data labeling",
        "textVi": "Gán nhãn dữ liệu"
      },
      {
        "id": "C",
        "text": "Inference",
        "textVi": "Suy luận"
      },
      {
        "id": "D",
        "text": "Algorithm development",
        "textVi": "Phát triển thuật toán"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-002",
    "topic": "Inference",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Using learned weights to produce predictions on new inputs is inference. Training updates parameters; labeling supplies targets; algorithm development defines the method.",
    "explanationVi": "Dùng trọng số đã học để dự đoán trên dữ liệu mới là inference. Training cập nhật tham số, labeling tạo nhãn, còn phát triển thuật toán xây dựng phương pháp xử lý."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 3,
    "sourceLevel": "INTERMEDIATE",
    "question": "A model pretrained on broad data can be adapted to summarization and question answering. What is it?",
    "questionVi": "Mô hình pretrain trên dữ liệu rộng có thể thích nghi với tóm tắt và hỏi đáp. Đó là gì?",
    "options": [
      {
        "id": "A",
        "text": "Foundation model",
        "textVi": "Mô hình nền tảng"
      },
      {
        "id": "B",
        "text": "Rule engine",
        "textVi": "Hệ thống luật"
      },
      {
        "id": "C",
        "text": "Input validator",
        "textVi": "Bộ kiểm tra input"
      },
      {
        "id": "D",
        "text": "Storage orchestrator",
        "textVi": "Điều phối lưu trữ"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-003",
    "topic": "Foundation models",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "A foundation model is pretrained on broad data and can be adapted to multiple downstream tasks. Rule engines, validators and storage orchestrators do not have that defining learning capability.",
    "explanationVi": "Foundation model được tiền huấn luyện trên dữ liệu rộng và có thể thích nghi với nhiều tác vụ hạ nguồn. Hệ thống luật, bộ kiểm tra đầu vào và điều phối lưu trữ không có đặc trưng học này."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 4,
    "sourceLevel": "INTERMEDIATE",
    "question": "Which Transformer mechanism provides token order or position information?",
    "questionVi": "Cơ chế Transformer nào cung cấp thông tin thứ tự/vị trí token?",
    "options": [
      {
        "id": "A",
        "text": "BLEU"
      },
      {
        "id": "B",
        "text": "Knowledge distillation",
        "textVi": "Chưng cất tri thức"
      },
      {
        "id": "C",
        "text": "Cross-validation",
        "textVi": "Kiểm định chéo"
      },
      {
        "id": "D",
        "text": "Positional encoding",
        "textVi": "Mã hóa vị trí"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-004",
    "topic": "Positional encoding",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Positional information lets a Transformer account for token order. BLEU evaluates text, distillation transfers model behavior, and cross-validation estimates generalization.",
    "explanationVi": "Positional encoding đưa thông tin vị trí/thứ tự vào Transformer. BLEU đánh giá văn bản, distillation truyền tri thức giữa mô hình, còn cross-validation đánh giá khả năng tổng quát hóa."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 5,
    "sourceLevel": "INTERMEDIATE",
    "question": "Users are randomly assigned to Model A or B to compare live production performance. Which method?",
    "questionVi": "Người dùng được chia ngẫu nhiên cho Model A hoặc B để so sánh hiệu năng production. Phương pháp nào?",
    "options": [
      {
        "id": "A",
        "text": "K-fold cross-validation"
      },
      {
        "id": "B",
        "text": "A/B testing",
        "textVi": "Thử nghiệm A/B"
      },
      {
        "id": "C",
        "text": "Cosine similarity"
      },
      {
        "id": "D",
        "text": "BLEU evaluation"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-005",
    "topic": "A/B testing",
    "domain": "Experimentation",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Randomly assigning live users to variants is an online A/B test. Cross-validation evaluates data folds offline; cosine similarity measures vector similarity; BLEU evaluates translation overlap.",
    "explanationVi": "Chia ngẫu nhiên người dùng thật vào hai biến thể là A/B testing. Cross-validation đánh giá các fold dữ liệu; cosine similarity đo độ tương đồng vector; BLEU đo mức khớp bản dịch. Cần xác định trước chỉ số và đơn vị phân nhóm để so sánh công bằng."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 6,
    "sourceLevel": "INTERMEDIATE",
    "question": "A student learns from a larger teacher model's predictions and confidence information. Which technique?",
    "questionVi": "Student model học từ dự đoán và confidence của teacher model lớn hơn. Kỹ thuật nào?",
    "options": [
      {
        "id": "A",
        "text": "Prompt engineering"
      },
      {
        "id": "B",
        "text": "RAG"
      },
      {
        "id": "C",
        "text": "Knowledge distillation",
        "textVi": "Chưng cất tri thức"
      },
      {
        "id": "D",
        "text": "A/B testing"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-006",
    "topic": "Knowledge distillation",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Distillation trains a student using a teacher's outputs, often soft probability targets. Prompting and RAG supply context at inference; A/B testing compares variants.",
    "explanationVi": "Knowledge distillation huấn luyện student từ đầu ra teacher, thường dùng phân phối xác suất mềm. Prompting và RAG cung cấp ngữ cảnh khi suy luận; A/B testing so sánh các biến thể."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 7,
    "sourceLevel": "INTERMEDIATE",
    "question": "Which standard supports model interchange from PyTorch to compatible inference environments?",
    "questionVi": "Chuẩn nào hỗ trợ trao đổi model từ PyTorch sang môi trường inference tương thích?",
    "options": [
      {
        "id": "A",
        "text": "ONNX"
      },
      {
        "id": "B",
        "text": "ROUGE"
      },
      {
        "id": "C",
        "text": "NFS"
      },
      {
        "id": "D",
        "text": "ReLU"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-007",
    "topic": "ONNX interoperability",
    "domain": "Software Development",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "ONNX is a model interchange format supported by compatible frameworks and runtimes. Operator support must still be checked; export alone does not guarantee faster inference. ROUGE is a metric, NFS a filesystem, and ReLU an activation.",
    "explanationVi": "ONNX là định dạng trao đổi mô hình giữa framework và runtime tương thích. Cần kiểm tra hỗ trợ operator; chỉ export ONNX không bảo đảm tăng tốc. ROUGE là chỉ số, NFS là hệ thống tệp, ReLU là hàm kích hoạt."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 8,
    "sourceLevel": "INTERMEDIATE",
    "question": "Which Triton feature combines compatible inference requests into batches automatically?",
    "questionVi": "Tính năng Triton nào tự động gom các inference request tương thích thành batch?",
    "options": [
      {
        "id": "A",
        "text": "NGC Catalog"
      },
      {
        "id": "B",
        "text": "Positional encoding"
      },
      {
        "id": "C",
        "text": "Confidential Computing"
      },
      {
        "id": "D",
        "text": "Dynamic batching",
        "textVi": "Gom batch động"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-008",
    "topic": "Triton dynamic batching",
    "domain": "Software Development",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Triton dynamic batching combines compatible inference requests into batches. It can improve throughput, while queue delay must be measured against latency goals. The other options are not request batchers.",
    "explanationVi": "Dynamic batching của Triton gom các request suy luận tương thích thành batch. Có thể tăng thông lượng nhưng thời gian chờ gom batch phải được cân đối với mục tiêu độ trễ. Các lựa chọn khác không thực hiện chức năng gom request."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 9,
    "sourceLevel": "INTERMEDIATE",
    "question": "Which concept tracks data origin and processing history for traceability?",
    "questionVi": "Khái niệm nào theo dõi nguồn gốc và lịch sử xử lý dữ liệu?",
    "options": [
      {
        "id": "A",
        "text": "Hyperparameter tuning"
      },
      {
        "id": "B",
        "text": "Data lineage",
        "textVi": "Truy vết nguồn gốc dữ liệu"
      },
      {
        "id": "C",
        "text": "Dynamic batching"
      },
      {
        "id": "D",
        "text": "Quantization"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-009",
    "topic": "Data lineage",
    "domain": "Trustworthy AI",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Data lineage records data origins and transformations for traceability and auditing. It does not by itself prove that generated content is true. Tuning, batching and quantization serve different purposes.",
    "explanationVi": "Data lineage ghi nguồn gốc và quá trình biến đổi dữ liệu để truy vết, kiểm toán. Nó không tự chứng minh nội dung AI sinh ra là đúng. Tuning, batching và quantization giải quyết các mục tiêu khác."
  },
  {
    "sourceSet": 2,
    "sourceQuestion": 10,
    "sourceLevel": "INTERMEDIATE",
    "question": "Gradients become extremely small during backpropagation in a deep network. What is this?",
    "questionVi": "Gradient trở nên cực nhỏ khi backpropagation trong mạng sâu. Hiện tượng gì?",
    "options": [
      {
        "id": "A",
        "text": "Over-sampling"
      },
      {
        "id": "B",
        "text": "Data augmentation"
      },
      {
        "id": "C",
        "text": "Vanishing gradients",
        "textVi": "Tiêu biến gradient"
      },
      {
        "id": "D",
        "text": "Forward diffusion"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-010",
    "topic": "Vanishing gradients",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "intermediate",
    "type": "single",
    "explanation": "Vanishing gradients are gradients that become very small as they propagate backward, making learning in earlier layers difficult. Sampling, augmentation and forward diffusion describe different processes.",
    "explanationVi": "Vanishing gradients xảy ra khi gradient rất nhỏ trong quá trình lan truyền ngược, làm các tầng trước khó học. Over-sampling, augmentation và forward diffusion không mô tả hiện tượng này."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 1,
    "sourceLevel": "ADVANCED",
    "question": "A multi-node GPU cluster has enough compute, but GPUs wait for data because shared storage read throughput is insufficient. What should be prioritized?",
    "questionVi": "Cụm GPU đủ compute nhưng GPU phải chờ dữ liệu vì shared storage thiếu read throughput. Ưu tiên gì?",
    "options": [
      {
        "id": "A",
        "text": "Add GPUs",
        "textVi": "Thêm GPU"
      },
      {
        "id": "B",
        "text": "Increase model layers",
        "textVi": "Tăng layer"
      },
      {
        "id": "C",
        "text": "Improve storage I/O or caching",
        "textVi": "Cải thiện I/O hoặc cache"
      },
      {
        "id": "D",
        "text": "Increase temperature",
        "textVi": "Tăng temperature"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-011",
    "topic": "Storage bottlenecks",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "When GPUs wait for input and storage throughput is insufficient, improving storage I/O or caching targets the measured bottleneck. More compute or layers does not fix data starvation; temperature controls decoding randomness.",
    "explanationVi": "GPU chờ dữ liệu do thiếu thông lượng đọc thì cần cải thiện I/O hoặc caching. Thêm GPU hay layer không trực tiếp sửa nút thắt; temperature điều khiển tính ngẫu nhiên khi sinh văn bản. Cần đo lại throughput và mức sử dụng GPU sau tối ưu."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 2,
    "sourceLevel": "ADVANCED",
    "question": "Thousands of manually written recommendation rules are difficult to maintain as customer behavior changes. What ML alternative fits?",
    "questionVi": "Hàng nghìn luật gợi ý thủ công khó bảo trì khi hành vi khách hàng đổi. Cách tiếp cận ML nào phù hợp?",
    "options": [
      {
        "id": "A",
        "text": "Train a model on customer and purchase data",
        "textVi": "Train model từ dữ liệu khách hàng/giao dịch"
      },
      {
        "id": "B",
        "text": "Write more rules",
        "textVi": "Viết thêm luật"
      },
      {
        "id": "C",
        "text": "Store records on GPUs without training",
        "textVi": "Lưu record trên GPU không train"
      },
      {
        "id": "D",
        "text": "Use a fixed alphabetical list",
        "textVi": "Dùng danh sách alphabet cố định"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-012",
    "topic": "Learning recommendation patterns",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Training on customer and purchase data can learn patterns that are hard to maintain as manual rules. Data storage alone does not learn; more fixed rules retain the maintenance problem. Training still needs suitable targets and evaluation.",
    "explanationVi": "Mô hình học từ dữ liệu khách hàng/giao dịch có thể tìm quy luật khó duy trì bằng luật thủ công. Chỉ lưu dữ liệu không tạo ra việc học; thêm luật cố định vẫn giữ gánh nặng bảo trì. Cần chọn mục tiêu học và cách đánh giá phù hợp."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 3,
    "sourceLevel": "ADVANCED",
    "question": "Which technique learns word vectors where semantically related words can have similar representations?",
    "questionVi": "Kỹ thuật nào học vector từ để các từ liên quan ngữ nghĩa có biểu diễn gần nhau?",
    "options": [
      {
        "id": "A",
        "text": "One-hot only",
        "textVi": "Chỉ one-hot"
      },
      {
        "id": "B",
        "text": "Expand vocabulary only",
        "textVi": "Chỉ tăng vocabulary"
      },
      {
        "id": "C",
        "text": "Fixed regex",
        "textVi": "Regex cố định"
      },
      {
        "id": "D",
        "text": "Word2Vec embedding"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-013",
    "topic": "Word2Vec embeddings",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Word2Vec learns dense word vectors from contextual co-occurrence, so related words can have similar representations. One-hot vectors do not learn semantic proximity; vocabulary expansion and regex alone do not learn embeddings.",
    "explanationVi": "Word2Vec học vector từ dày đặc qua ngữ cảnh đồng xuất hiện, nên các từ liên quan có thể gần nhau. One-hot không tự học độ gần ngữ nghĩa; tăng từ vựng hay regex không thay thế việc học embedding. Độ gần còn phụ thuộc dữ liệu và thước đo."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 4,
    "sourceLevel": "ADVANCED",
    "question": "A Transformer learns different token relationships in multiple representation subspaces within one attention layer. Which mechanism?",
    "questionVi": "Transformer học các quan hệ token khác nhau trong nhiều không gian biểu diễn ở cùng attention layer. Cơ chế nào?",
    "options": [
      {
        "id": "A",
        "text": "Linear regression instead of attention"
      },
      {
        "id": "B",
        "text": "Multi-head attention"
      },
      {
        "id": "C",
        "text": "Remove attention and retain positions only"
      },
      {
        "id": "D",
        "text": "Increase storage bandwidth"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-014",
    "topic": "Multi-head attention",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Multiple attention heads learn different projections and can capture different token relationships within one layer. Replacing attention, retaining positions alone or increasing storage bandwidth does not implement this mechanism.",
    "explanationVi": "Multi-head attention dùng nhiều phép chiếu và attention head để học các quan hệ token khác nhau trong cùng tầng. Các head không được bảo đảm luôn có vai trò ngữ nghĩa tách biệt. Ba lựa chọn còn lại không triển khai cơ chế này."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 5,
    "sourceLevel": "ADVANCED",
    "question": "Model A scores highest but is costly and unreliable; Model B is slightly less accurate but meets cost, deployment and reliability constraints. Best decision?",
    "questionVi": "Model A điểm cao nhất nhưng đắt và thiếu ổn định; Model B accuracy thấp hơn chút nhưng đáp ứng chi phí, triển khai, độ tin cậy. Chọn thế nào?",
    "options": [
      {
        "id": "A",
        "text": "Always choose highest benchmark"
      },
      {
        "id": "B",
        "text": "Choose largest model"
      },
      {
        "id": "C",
        "text": "Balance performance, cost, deployment and reliability"
      },
      {
        "id": "D",
        "text": "Choose newest regardless of needs"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-015",
    "topic": "Model selection trade-offs",
    "domain": "Experimentation",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Model selection must balance task quality with cost, deployability and reliability constraints. A model that fails required constraints is unsuitable even if its benchmark score is higher.",
    "explanationVi": "Chọn mô hình phải cân bằng chất lượng tác vụ, chi phí, khả năng triển khai và độ tin cậy. Với giả định B đáp ứng yêu cầu, điểm benchmark cao hơn không đủ để chọn A khi A vi phạm ràng buộc."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 6,
    "sourceLevel": "ADVANCED",
    "question": "A financial assistant needs current internal policies without continual base-model retraining. Which approach?",
    "questionVi": "Trợ lý tài chính cần chính sách nội bộ mới nhất mà không train lại base model liên tục. Cách nào?",
    "options": [
      {
        "id": "A",
        "text": "Train from scratch after every update"
      },
      {
        "id": "B",
        "text": "Zero-shot without documents"
      },
      {
        "id": "C",
        "text": "Increase temperature"
      },
      {
        "id": "D",
        "text": "RAG retrieving current documents"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-016",
    "topic": "RAG for current policies",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "RAG retrieves current documents into the model context without repeatedly retraining base weights. The index must be refreshed and access controlled. Prompting without documents or higher temperature does not supply current policies.",
    "explanationVi": "RAG truy xuất chính sách hiện hành vào ngữ cảnh mà không phải liên tục train lại trọng số nền. Cần cập nhật chỉ mục và kiểm soát quyền truy cập; RAG không tự bảo đảm đúng. Zero-shot thiếu tài liệu và tăng temperature không cung cấp chính sách mới."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 7,
    "sourceLevel": "ADVANCED",
    "question": "A model is too large for deployment; reduce numerical precision of weights/activations to save memory. Which technique?",
    "questionVi": "Model quá lớn để triển khai; giảm độ chính xác số của weights/activations để tiết kiệm memory. Kỹ thuật nào?",
    "options": [
      {
        "id": "A",
        "text": "Quantization"
      },
      {
        "id": "B",
        "text": "Data labeling"
      },
      {
        "id": "C",
        "text": "Cross-validation"
      },
      {
        "id": "D",
        "text": "Word-frequency analysis"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-017",
    "topic": "Quantization",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Quantization reduces numerical precision of weights and/or activations to reduce memory use. Speed and quality depend on hardware and quantization choices and must be evaluated. The other options do not reduce numerical precision.",
    "explanationVi": "Quantization giảm độ chính xác số của trọng số và/hoặc activation để tiết kiệm bộ nhớ. Hiệu năng và chất lượng phụ thuộc phần cứng, cách lượng tử hóa và cần được đo lại. Labeling, cross-validation, đếm từ không thực hiện việc này."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 8,
    "sourceLevel": "ADVANCED",
    "question": "A serving system exists; optimize neural-network execution on NVIDIA GPUs, not API routing. Which technology?",
    "questionVi": "Đã có serving; cần tối ưu thực thi neural network trên NVIDIA GPU, không phải API routing. Công nghệ nào?",
    "options": [
      {
        "id": "A",
        "text": "NGC Catalog"
      },
      {
        "id": "B",
        "text": "TensorRT"
      },
      {
        "id": "C",
        "text": "DGX hardware"
      },
      {
        "id": "D",
        "text": "LangChain"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-018",
    "topic": "TensorRT inference optimization",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "TensorRT optimizes trained neural networks and provides an inference runtime for supported NVIDIA GPUs. NGC distributes artifacts, DGX is a computing platform, and LangChain orchestrates application components.",
    "explanationVi": "TensorRT tối ưu mạng đã huấn luyện và cung cấp runtime suy luận cho GPU NVIDIA được hỗ trợ. NGC phân phối artifact; DGX là nền tảng tính toán; LangChain điều phối thành phần ứng dụng. Tối ưu thực thi cần phân biệt với điều phối request."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 9,
    "sourceLevel": "ADVANCED",
    "question": "A chatbot must enforce denied-topic policies and filter sensitive input/output. Which NVIDIA solution?",
    "questionVi": "Chatbot phải thực thi chính sách chủ đề cấm và lọc thông tin nhạy cảm input/output. Giải pháp NVIDIA nào?",
    "options": [
      {
        "id": "A",
        "text": "RAPIDS"
      },
      {
        "id": "B",
        "text": "NGC Catalog"
      },
      {
        "id": "C",
        "text": "NeMo Guardrails"
      },
      {
        "id": "D",
        "text": "TensorRT"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-019",
    "topic": "NeMo Guardrails",
    "domain": "Trustworthy AI",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "NeMo Guardrails supports programmable controls for LLM application inputs, outputs and dialog behavior. Policies and detectors require configuration and evaluation; they do not guarantee perfect filtering. The other tools address analytics, distribution or inference execution.",
    "explanationVi": "NeMo Guardrails hỗ trợ kiểm soát đầu vào, đầu ra và luồng hội thoại ứng dụng LLM. Cần cấu hình chính sách và đánh giá bộ phát hiện; không bảo đảm lọc tuyệt đối. RAPIDS, NGC và TensorRT có chức năng khác."
  },
  {
    "sourceSet": 3,
    "sourceQuestion": 10,
    "sourceLevel": "ADVANCED",
    "question": "A diffusion model adds noise during training and denoises from noise during generation. Which statement is correct?",
    "questionVi": "Diffusion model thêm nhiễu khi train và khử nhiễu từ noise khi sinh. Nhận định nào đúng?",
    "options": [
      {
        "id": "A",
        "text": "Both are forward diffusion"
      },
      {
        "id": "B",
        "text": "Training reverse, generation forward"
      },
      {
        "id": "C",
        "text": "Forward removes noise; reverse adds noise"
      },
      {
        "id": "D",
        "text": "Forward adds noise; reverse denoises"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-020",
    "topic": "Diffusion processes",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Forward diffusion progressively adds noise; generation uses a learned reverse denoising process. Training learns that reverse process from noisy examples, so it is incomplete to describe training as only adding noise.",
    "explanationVi": "Forward diffusion thêm nhiễu dần; quá trình reverse dùng mô hình đã học để khử nhiễu khi sinh mẫu. Trong huấn luyện, mô hình học khử nhiễu từ mẫu bị làm nhiễu, không phải chỉ thêm nhiễu. A, B và C đảo sai vai trò hai quá trình."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 1,
    "sourceLevel": "ADVANCED",
    "question": "GPU temperatures rise and clock speeds fall during long training; network and storage are normal. What should be checked first?",
    "questionVi": "Nhiệt độ GPU tăng và clock giảm khi train dài; network/storage bình thường. Kiểm tra gì trước?",
    "options": [
      {
        "id": "A",
        "text": "Object storage capacity"
      },
      {
        "id": "B",
        "text": "Model parameter count"
      },
      {
        "id": "C",
        "text": "Cooling and thermal management",
        "textVi": "Làm mát/quản lý nhiệt"
      },
      {
        "id": "D",
        "text": "Embedding dimensions"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-021",
    "topic": "Thermal throttling",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Rising GPU temperature together with falling clocks suggests thermal throttling. Check cooling, airflow and thermal management first, while confirming with telemetry. Storage capacity and embedding size do not directly explain this evidence.",
    "explanationVi": "Nhiệt độ GPU tăng kèm xung giảm gợi ý thermal throttling; nên kiểm tra làm mát, luồng khí và quản lý nhiệt trước, rồi xác nhận bằng telemetry. Đây là chẩn đoán theo dấu hiệu, không khẳng định mọi trường hợp giảm xung đều do nhiệt."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 2,
    "sourceLevel": "ADVANCED",
    "question": "After linear regression training, learned coefficients and bias are stored. What do they represent?",
    "questionVi": "Sau train linear regression, coefficients và bias được lưu. Chúng đại diện cho gì?",
    "options": [
      {
        "id": "A",
        "text": "Learned model parameters",
        "textVi": "Tham số model đã học"
      },
      {
        "id": "B",
        "text": "Algorithm procedural steps",
        "textVi": "Các bước thuật toán"
      },
      {
        "id": "C",
        "text": "Only preselected hyperparameters",
        "textVi": "Chỉ hyperparameter chọn trước"
      },
      {
        "id": "D",
        "text": "Validation labels",
        "textVi": "Nhãn validation"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-022",
    "topic": "Learned parameters",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Linear regression coefficients and bias are fitted model parameters. They differ from procedural algorithm steps, preselected hyperparameters and validation labels.",
    "explanationVi": "Hệ số và bias được học khi fit hồi quy tuyến tính là tham số mô hình. Chúng khác các bước thuật toán, hyperparameter được chọn trước và nhãn validation."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 3,
    "sourceLevel": "ADVANCED",
    "question": "A system classifies tickets into fixed categories; now it must create original context-specific natural-language responses. What capability is needed?",
    "questionVi": "Hệ thống phân ticket vào nhóm cố định; nay cần tạo câu trả lời ngôn ngữ tự nhiên mới theo ngữ cảnh. Năng lực nào?",
    "options": [
      {
        "id": "A",
        "text": "Only unsupervised clustering"
      },
      {
        "id": "B",
        "text": "Storage optimization"
      },
      {
        "id": "C",
        "text": "Only rule-based routing"
      },
      {
        "id": "D",
        "text": "Generative AI content creation"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-023",
    "topic": "Generative AI",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Creating new context-dependent natural-language responses requires generative capability. Classification and routing choose categories; clustering and storage optimization do not directly generate responses.",
    "explanationVi": "Tạo câu trả lời ngôn ngữ tự nhiên mới theo ngữ cảnh cần khả năng sinh nội dung của Generative AI. Phân loại/định tuyến chọn nhóm; phân cụm và tối ưu lưu trữ không trực tiếp sinh câu trả lời."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 4,
    "sourceLevel": "ADVANCED",
    "question": "A translation architecture has a source-sequence encoder and a decoder generating target tokens sequentially. Which Transformer type?",
    "questionVi": "Kiến trúc dịch có encoder cho chuỗi nguồn và decoder sinh token đích tuần tự. Loại Transformer nào?",
    "options": [
      {
        "id": "A",
        "text": "Encoder-only (BERT)"
      },
      {
        "id": "B",
        "text": "Encoder–Decoder (T5/BART)"
      },
      {
        "id": "C",
        "text": "Decoder-only without separate encoder"
      },
      {
        "id": "D",
        "text": "K-Means"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-024",
    "topic": "Encoder-decoder Transformers",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "An encoder-decoder Transformer encodes the source and conditions target generation on that representation, typically through cross-attention. BERT is encoder-only; a decoder-only model lacks the separate encoder described.",
    "explanationVi": "Transformer encoder-decoder mã hóa chuỗi nguồn và dùng biểu diễn đó để điều kiện hóa việc sinh chuỗi đích, thường qua cross-attention. BERT chỉ có encoder; decoder-only không có encoder riêng như mô tả; K-means là phân cụm."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 5,
    "sourceLevel": "ADVANCED",
    "question": "For translation use precision-oriented n-gram overlap; for summarization use recall-oriented reference coverage. Which metric pairing?",
    "questionVi": "Dịch máy dùng n-gram overlap thiên precision; tóm tắt dùng độ bao phủ thiên recall. Cặp metric nào?",
    "options": [
      {
        "id": "A",
        "text": "Translation ROUGE; summary BLEU"
      },
      {
        "id": "B",
        "text": "Translation BLEU; summary ROUGE"
      },
      {
        "id": "C",
        "text": "Translation cosine; summary accuracy"
      },
      {
        "id": "D",
        "text": "Translation A/B; summary cross-validation"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-025",
    "topic": "BLEU and ROUGE",
    "domain": "Experimentation",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "BLEU is conventionally used for translation with modified n-gram precision and a brevity penalty. ROUGE is commonly used for summarization overlap/coverage. ROUGE also has precision and F-score variants; neither metric fully measures semantic quality.",
    "explanationVi": "BLEU thường dùng cho dịch máy, dựa trên modified n-gram precision và brevity penalty. ROUGE thường dùng cho tóm tắt và độ bao phủ tham chiếu, nhưng cũng có biến thể precision/F-score. Không nên coi mọi ROUGE là recall thuần hoặc hai chỉ số là đánh giá đầy đủ ngữ nghĩa."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 6,
    "sourceLevel": "ADVANCED",
    "question": "A prompt includes three input-output examples; model follows format without weight updates or retrieval. Which technique?",
    "questionVi": "Prompt có ba cặp input-output; model theo format mà không cập nhật weights hay retrieval. Kỹ thuật nào?",
    "options": [
      {
        "id": "A",
        "text": "Full fine-tuning"
      },
      {
        "id": "B",
        "text": "RAG"
      },
      {
        "id": "C",
        "text": "Knowledge distillation"
      },
      {
        "id": "D",
        "text": "Few-shot prompting"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-026",
    "topic": "Few-shot prompting",
    "domain": "Software Development",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Providing a few input-output demonstrations in the prompt without weight updates is few-shot prompting. Fine-tuning and distillation update weights; RAG retrieves external context rather than being defined by demonstrations.",
    "explanationVi": "Đưa vài cặp ví dụ input-output vào prompt mà không cập nhật trọng số là few-shot prompting. Fine-tuning và distillation huấn luyện trọng số; đặc trưng của RAG là truy xuất tài liệu, không phải số ví dụ trong prompt."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 7,
    "sourceLevel": "ADVANCED",
    "question": "Training loss decreases but validation loss rises and validation performance worsens. Diagnosis/action?",
    "questionVi": "Training loss giảm nhưng validation loss tăng và hiệu năng validation xấu đi. Chẩn đoán/hành động?",
    "options": [
      {
        "id": "A",
        "text": "Continue because training loss is lower"
      },
      {
        "id": "B",
        "text": "Possible overfitting; consider early stopping/regularization"
      },
      {
        "id": "C",
        "text": "Replace storage"
      },
      {
        "id": "D",
        "text": "Increase epochs indefinitely"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-027",
    "topic": "Overfitting",
    "domain": "Experimentation",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Lower training loss with worsening validation performance suggests overfitting. Early stopping or regularization may help; verify validation quality and preserve the final test set. More epochs can worsen the problem.",
    "explanationVi": "Training loss giảm trong khi validation xấu đi là dấu hiệu có thể overfit. Cân nhắc early stopping/regularization, kiểm tra tập validation và giữ riêng test cuối. Train thêm vô hạn hay thay storage không trực tiếp xử lý vấn đề này."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 8,
    "sourceLevel": "ADVANCED",
    "question": "A pandas user needs GPU DataFrame filtering, joins and group-by. Which RAPIDS library?",
    "questionVi": "Người dùng pandas cần GPU DataFrame filtering, join, group-by. Thư viện RAPIDS nào?",
    "options": [
      {
        "id": "A",
        "text": "cuDF"
      },
      {
        "id": "B",
        "text": "cuML"
      },
      {
        "id": "C",
        "text": "cuGraph"
      },
      {
        "id": "D",
        "text": "TensorRT"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-028",
    "topic": "cuDF DataFrames",
    "domain": "Data Analysis and Visualization",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "cuDF provides GPU DataFrame operations such as filtering, joins and group-by. cuML provides machine learning, cuGraph graph analytics, and TensorRT inference optimization. Check operation support and available device memory.",
    "explanationVi": "cuDF cung cấp thao tác DataFrame trên GPU như lọc, join và group-by. cuML phục vụ ML, cuGraph phân tích đồ thị, TensorRT tối ưu suy luận. Cần kiểm tra hỗ trợ API và dung lượng bộ nhớ GPU."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 9,
    "sourceLevel": "ADVANCED",
    "question": "A company needs protected execution and workload isolation on remote infrastructure. Which approach?",
    "questionVi": "Công ty cần môi trường thực thi được bảo vệ và cô lập workload trên hạ tầng từ xa. Giải pháp nào?",
    "options": [
      {
        "id": "A",
        "text": "NeMo Guardrails"
      },
      {
        "id": "B",
        "text": "Data lineage"
      },
      {
        "id": "C",
        "text": "NVIDIA Confidential Computing"
      },
      {
        "id": "D",
        "text": "Data augmentation"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-029",
    "topic": "Confidential Computing",
    "domain": "Trustworthy AI",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Confidential Computing protects data in use within a trusted execution environment on supported platforms. Correct configuration, attestation and key management matter. It does not replace application authorization or semantic safeguards.",
    "explanationVi": "Confidential Computing bảo vệ dữ liệu đang xử lý trong môi trường thực thi tin cậy trên nền tảng hỗ trợ. Cần cấu hình, attestation và quản lý khóa đúng; không thay thế phân quyền ứng dụng hay Guardrails. Data lineage và augmentation không cung cấp môi trường thực thi bảo vệ."
  },
  {
    "sourceSet": 4,
    "sourceQuestion": 10,
    "sourceLevel": "ADVANCED",
    "question": "A deep network needs feature activations normalized within a layer to stabilize training. Which technique?",
    "questionVi": "Mạng sâu cần chuẩn hóa feature activation trong layer để ổn định training. Kỹ thuật nào?",
    "options": [
      {
        "id": "A",
        "text": "Sigmoid"
      },
      {
        "id": "B",
        "text": "ReLU"
      },
      {
        "id": "C",
        "text": "Reverse diffusion"
      },
      {
        "id": "D",
        "text": "Layer Normalization"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-030",
    "topic": "Layer normalization",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced",
    "type": "single",
    "explanation": "Layer normalization normalizes activations across feature dimensions within each example/token in typical Transformers, helping stabilize training. Sigmoid and ReLU are activations; reverse diffusion is a generative denoising process.",
    "explanationVi": "Layer Normalization chuẩn hóa activation theo các chiều đặc trưng của từng mẫu/token trong Transformer điển hình để hỗ trợ ổn định huấn luyện. Sigmoid/ReLU là hàm kích hoạt; reverse diffusion là quá trình khử nhiễu sinh mẫu."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 1,
    "sourceLevel": "ADVANCED+",
    "question": "Repeated host-to-GPU tensor transfers incur allocation/release overhead. Hardware and model cannot change. What optimization directly addresses this?",
    "questionVi": "Truyền tensor host-to-GPU liên tục tốn overhead cấp phát/giải phóng. Không đổi được phần cứng/model. Tối ưu nào trực tiếp giải quyết?",
    "options": [
      {
        "id": "A",
        "text": "Increase GPU compute throughput"
      },
      {
        "id": "B",
        "text": "Preallocate reusable buffers using memory pooling",
        "textVi": "Cấp phát trước buffer tái sử dụng"
      },
      {
        "id": "C",
        "text": "Move tensors to object storage between requests"
      },
      {
        "id": "D",
        "text": "Replace network with InfiniBand without changing memory management"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-031",
    "topic": "Memory pooling",
    "domain": "Software Development",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "Preallocating and reusing buffers avoids repeated allocation/free overhead. It does not eliminate transfer volume or increase interconnect bandwidth. More GPU compute or a different network does not directly fix the stated memory-management overhead.",
    "explanationVi": "Cấp phát trước và tái sử dụng buffer bằng memory pooling giảm overhead cấp phát/giải phóng lặp lại. Cách này không tự giảm số byte truyền hay tăng băng thông host-GPU. Thêm compute, đổi mạng hoặc chuyển tensor qua object storage không trực tiếp sửa overhead nêu trong câu."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 2,
    "sourceLevel": "ADVANCED+",
    "question": "A warehouse robot acts, observes new states and receives rewards/penalties; no correct action labels are supplied. Which paradigm and algorithm?",
    "questionVi": "Robot kho hàng thực hiện action, quan sát state và nhận reward/penalty; không có nhãn hành động đúng. Paradigm/algorithm nào?",
    "options": [
      {
        "id": "A",
        "text": "Supervised learning with linear regression"
      },
      {
        "id": "B",
        "text": "Unsupervised learning with K-Means"
      },
      {
        "id": "C",
        "text": "Supervised learning with logistic regression"
      },
      {
        "id": "D",
        "text": "Reinforcement learning with Q-Learning"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-032",
    "topic": "Reinforcement learning",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "Learning actions from rewards and state transitions is reinforcement learning; Q-learning estimates action values. Regression requires targets, while K-means clusters data without learning a reward-maximizing policy.",
    "explanationVi": "Agent học qua state, action và reward/penalty là reinforcement learning; Q-learning học giá trị hành động. Hồi quy cần mục tiêu giám sát; K-means phân cụm chứ không học chính sách tối đa hóa phần thưởng."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 3,
    "sourceLevel": "ADVANCED+",
    "question": "Learned embeddings place dog and cat close, dog and bus farther apart. Best interpretation?",
    "questionVi": "Embedding học được đặt dog/cat gần nhau, dog/bus xa nhau. Diễn giải nào đúng?",
    "options": [
      {
        "id": "A",
        "text": "Embeddings encode semantic relationships in vector geometry"
      },
      {
        "id": "B",
        "text": "All different words must be orthogonal"
      },
      {
        "id": "C",
        "text": "Embeddings store sentences as fixed symbolic rules"
      },
      {
        "id": "D",
        "text": "Proximity indicates alphabetical similarity"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-033",
    "topic": "Embedding geometry",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "Learned vector geometry can reflect semantic relationships. Similarity depends on the training objective and distance measure, and does not guarantee synonymy. Different words need not be orthogonal or alphabetically close.",
    "explanationVi": "Hình học không gian vector học được có thể phản ánh quan hệ ngữ nghĩa. Độ gần phụ thuộc mục tiêu huấn luyện và thước đo, không bảo đảm đồng nghĩa. Từ khác nhau không bắt buộc trực giao; độ gần không chỉ là thứ tự chữ cái hay luật ký hiệu."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 4,
    "sourceLevel": "ADVANCED+",
    "question": "Which Transformer mechanism lets a token incorporate information from contextually relevant tokens in the same input?",
    "questionVi": "Cơ chế Transformer nào cho phép token kết hợp thông tin từ token liên quan trong cùng input?",
    "options": [
      {
        "id": "A",
        "text": "Positional encoding alone"
      },
      {
        "id": "B",
        "text": "Layer normalization"
      },
      {
        "id": "C",
        "text": "Self-attention"
      },
      {
        "id": "D",
        "text": "Model quantization"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-034",
    "topic": "Self-attention",
    "domain": "Core Machine Learning and AI Knowledge",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "Self-attention forms weighted combinations of token representations using relevance scores within the same sequence. In causal decoders, the attention mask restricts access to future tokens. Positions, normalization and quantization do not implement this information aggregation.",
    "explanationVi": "Self-attention tổng hợp có trọng số biểu diễn token dựa trên mức liên quan trong cùng chuỗi. Với decoder causal, mask không cho nhìn token tương lai. Positional encoding, LayerNorm và quantization không thay thế cơ chế tổng hợp thông tin này."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 5,
    "sourceLevel": "ADVANCED+",
    "question": "Validation folds rotate so each sample serves as validation once; a separate final test set is reserved. Which procedure?",
    "questionVi": "Validation fold luân phiên để mỗi mẫu làm validation một lần; giữ riêng final test set. Phương pháp nào?",
    "options": [
      {
        "id": "A",
        "text": "Online A/B testing"
      },
      {
        "id": "B",
        "text": "K-fold cross-validation"
      },
      {
        "id": "C",
        "text": "ROUGE on final test at every tuning step"
      },
      {
        "id": "D",
        "text": "Knowledge distillation"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-035",
    "topic": "K-fold cross-validation",
    "domain": "Experimentation",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "K-fold cross-validation rotates the held-out validation fold so each development sample is validated once per run. Fit preprocessing only within training folds and reserve the separate test set for final evaluation; respect group/time constraints.",
    "explanationVi": "K-fold luân phiên fold validation để mỗi mẫu trong tập phát triển được dùng validation một lần mỗi lượt chạy. Fit tiền xử lý chỉ trên training fold, giữ test cuối độc lập; dữ liệu nhóm/thời gian cần cách chia phù hợp. A/B, ROUGE và distillation không phải quy trình này."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 6,
    "sourceLevel": "ADVANCED+",
    "question": "A pretrained model is adapted to classify domain tickets; only selected upper layers are updated on a small labeled dataset. What is this?",
    "questionVi": "Pretrained model được thích nghi để phân loại ticket; chỉ cập nhật một số layer trên bằng dataset gán nhãn nhỏ. Đây là gì?",
    "options": [
      {
        "id": "A",
        "text": "Train from random initialization"
      },
      {
        "id": "B",
        "text": "Zero-shot prompting"
      },
      {
        "id": "C",
        "text": "RAG using only external documents"
      },
      {
        "id": "D",
        "text": "Partial fine-tuning as transfer learning"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-036",
    "topic": "Partial fine-tuning",
    "domain": "Software Development",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "Updating selected pretrained layers on labeled domain data is partial fine-tuning, a form of transfer learning. Other layers remain frozen. It differs from random initialization, prompting without updates and document retrieval.",
    "explanationVi": "Cập nhật một số layer của mô hình pretrained trên dữ liệu miền có nhãn là partial fine-tuning, thuộc transfer learning; các layer khác được đóng băng. Khác với train từ khởi tạo ngẫu nhiên, zero-shot không cập nhật trọng số và RAG chỉ truy xuất tài liệu."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 7,
    "sourceLevel": "ADVANCED+",
    "question": "Before training, data may have missing values, unusual distributions, duplicates, class imbalance and inconsistent features. What should be prioritized?",
    "questionVi": "Trước train, data có thể missing, phân phối bất thường, duplicate, class imbalance, feature không nhất quán. Ưu tiên gì?",
    "options": [
      {
        "id": "A",
        "text": "Exploratory Data Analysis",
        "textVi": "Phân tích khám phá dữ liệu"
      },
      {
        "id": "B",
        "text": "Word-frequency analysis alone"
      },
      {
        "id": "C",
        "text": "Deploy immediately and inspect outputs"
      },
      {
        "id": "D",
        "text": "Regex matching alone"
      }
    ],
    "correctAnswers": [
      "A"
    ],
    "id": "GENL-P05-037",
    "topic": "Exploratory data analysis",
    "domain": "Data Analysis and Visualization",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "EDA examines missing values, distributions, duplicates, class balance and feature consistency before modeling. Word counts or regex alone are too narrow. Split safely before fitting transformations and keep the final test set out of tuning.",
    "explanationVi": "EDA rà soát missing values, phân phối, trùng lặp, lệch lớp và tính nhất quán đặc trưng trước xây dựng mô hình. Chỉ đếm từ hay regex quá hẹp; triển khai ngay bỏ qua kiểm tra. Chia dữ liệu trước các bước fit biến đổi và không dùng test cuối để tuning."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 8,
    "sourceLevel": "ADVANCED+",
    "question": "A team needs a central NVIDIA resource for GPU-optimized containers, pretrained models and SDKs, not a request-serving runtime. Which offering?",
    "questionVi": "Nhóm cần nguồn NVIDIA tập trung chứa container GPU-optimized, pretrained model, SDK; không phải runtime serving request. Sản phẩm nào?",
    "options": [
      {
        "id": "A",
        "text": "Triton Inference Server"
      },
      {
        "id": "B",
        "text": "TensorRT"
      },
      {
        "id": "C",
        "text": "NGC Catalog"
      },
      {
        "id": "D",
        "text": "NeMo Guardrails"
      }
    ],
    "correctAnswers": [
      "C"
    ],
    "id": "GENL-P05-038",
    "topic": "NGC Catalog",
    "domain": "Software Development",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "NGC Catalog is a central resource for GPU-optimized containers, pretrained models and SDK-related resources. Triton serves inference, TensorRT optimizes execution, and NeMo Guardrails controls LLM application behavior.",
    "explanationVi": "NGC Catalog là nguồn tập trung cho container tối ưu GPU, mô hình pretrained và tài nguyên SDK. Triton phục vụ request suy luận; TensorRT tối ưu thực thi; NeMo Guardrails kiểm soát hành vi ứng dụng LLM. Catalog là nơi phân phối tài nguyên, không phải runtime phục vụ request."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 9,
    "sourceLevel": "ADVANCED+",
    "question": "Keyword-only moderation misses prohibited intent expressed with synonyms. The team wants low-cost semantic prefiltering and LLM escalation for uncertain cases. Which approach?",
    "questionVi": "Moderation chỉ keyword bỏ sót ý định cấm diễn đạt bằng từ đồng nghĩa. Cần semantic prefilter rẻ và chuyển lên LLM khi chưa chắc. Cách nào?",
    "options": [
      {
        "id": "A",
        "text": "Expand exact keyword list indefinitely"
      },
      {
        "id": "B",
        "text": "Embedding classifier with LLM escalation"
      },
      {
        "id": "C",
        "text": "Use data lineage as semantic classifier"
      },
      {
        "id": "D",
        "text": "Remove input filtering"
      }
    ],
    "correctAnswers": [
      "B"
    ],
    "id": "GENL-P05-039",
    "topic": "Semantic moderation cascade",
    "domain": "Trustworthy AI",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "An embedding-based classifier can detect semantic similarity beyond exact keywords, with uncertain cases escalated to an LLM. This is a design choice, not a safety guarantee: calibrate thresholds and measure misses, false positives, latency and cost.",
    "explanationVi": "Bộ phân loại dùng embedding có thể nhận diện ngữ nghĩa vượt ngoài keyword chính xác, rồi chuyển trường hợp chưa chắc sang LLM. Đây là phương án thiết kế, không bảo đảm an toàn; cần hiệu chỉnh ngưỡng, đo bỏ sót, báo sai, độ trễ và chi phí. Lineage không phải semantic classifier; bỏ lọc làm mất lớp kiểm soát."
  },
  {
    "sourceSet": 5,
    "sourceQuestion": 10,
    "sourceLevel": "ADVANCED+",
    "question": "A compliance system must identify exact spans for people, organizations, places and dates and label each entity type. Which NLP task?",
    "questionVi": "Hệ thống compliance cần nhận diện span người, tổ chức, địa điểm, ngày tháng và gán nhãn loại thực thể. NLP task nào?",
    "options": [
      {
        "id": "A",
        "text": "Document-level sentiment classification"
      },
      {
        "id": "B",
        "text": "Text summarization"
      },
      {
        "id": "C",
        "text": "Machine translation"
      },
      {
        "id": "D",
        "text": "Named Entity Recognition (NER)"
      }
    ],
    "correctAnswers": [
      "D"
    ],
    "id": "GENL-P05-040",
    "topic": "Named entity recognition",
    "domain": "Data Analysis and Visualization",
    "difficulty": "advanced+",
    "type": "single",
    "explanation": "NER identifies entity spans and assigns types such as person, organization, location and date, depending on the label schema. Document sentiment, summarization and translation do not directly perform typed span extraction.",
    "explanationVi": "NER nhận diện span thực thể và gán loại như người, tổ chức, địa điểm, ngày tháng theo bộ nhãn. Sentiment cấp tài liệu, tóm tắt và dịch máy không trực tiếp đáp ứng yêu cầu trích xuất span kèm loại. Cần đánh giá theo schema và miền dữ liệu."
  }
];

// Source: docs/exams/nca-genl-practice-06.json (composite of Practice Exams 01-04).
const PRACTICE_06_DATA = [
    {
        "id":  "GENL-P06-001",
        "sourceId":  "GENL-P01-003",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Self-supervised learning",
        "question":  "An LLM learns to predict the next token from raw text without manually annotated labels. What best describes this training objective?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Reinforcement learning",
                            "explanation":  "No reward-driven interaction is specified."
                        },
                        {
                            "id":  "B",
                            "text":  "Human-supervised classification",
                            "explanation":  "Manually assigned class labels are not needed."
                        },
                        {
                            "id":  "C",
                            "text":  "Clustering",
                            "explanation":  "It does not predict next tokens."
                        },
                        {
                            "id":  "D",
                            "text":  "Self-supervised learning",
                            "explanation":  "The text itself supplies prediction targets."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The text itself supplies prediction targets.",
        "explanationVi":  "Dự đoán token tiếp theo là học tự giám sát: văn bản tự cung cấp token mục tiêu. Không có nhãn do người gán hay vòng tương tác nhận thưởng; đây cũng không phải phân cụm."
    },
    {
        "id":  "GENL-P06-002",
        "sourceId":  "GENL-P01-034",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Perplexity",
        "question":  "For the same evaluation text and tokenizer, what does lower language-model perplexity generally indicate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Guaranteed factual correctness",
                            "explanation":  "Likelihood is not factual verification."
                        },
                        {
                            "id":  "B",
                            "text":  "Lower GPU memory usage",
                            "explanation":  "Perplexity is not a hardware metric."
                        },
                        {
                            "id":  "C",
                            "text":  "Higher likelihood assigned to observed tokens",
                            "explanation":  "Perplexity summarizes predictive uncertainty on the evaluated text."
                        },
                        {
                            "id":  "D",
                            "text":  "Higher output diversity in every decoding configuration",
                            "explanation":  "Decoding diversity depends on other settings."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Perplexity summarizes predictive uncertainty on the evaluated text.",
        "explanationVi":  "Với cùng văn bản đánh giá và tokenizer, perplexity thấp hơn thường cho thấy mô hình gán xác suất cao hơn cho các token quan sát được. Nó không bảo đảm đúng sự thật, ít VRAM hay đầu ra đa dạng hơn ở mọi cấu hình giải mã."
    },
    {
        "id":  "GENL-P06-003",
        "sourceId":  "GENL-P01-036",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "RLHF",
        "question":  "What is the purpose of collecting human preference comparisons between candidate model responses?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Construct GPU execution kernels",
                            "explanation":  "Preferences are not hardware instructions."
                        },
                        {
                            "id":  "B",
                            "text":  "Provide preference supervision for alignment",
                            "explanation":  "Preferences can train reward models or support preference optimization."
                        },
                        {
                            "id":  "C",
                            "text":  "Replace tokenization",
                            "explanation":  "Tokenization remains necessary."
                        },
                        {
                            "id":  "D",
                            "text":  "Guarantee elimination of all bias",
                            "explanation":  "Human preferences may themselves contain bias."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Preferences can train reward models or support preference optimization.",
        "explanationVi":  "So sánh phản hồi theo sở thích con người cung cấp tín hiệu alignment để huấn luyện reward model hoặc tối ưu sở thích trực tiếp. Nó không tạo kernel GPU, thay tokenization hay bảo đảm loại bỏ mọi thiên vị."
    },
    {
        "id":  "GENL-P06-004",
        "sourceId":  "GENL-P02-005",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Experimentation",
        "topic":  "RAG evaluation",
        "question":  "Which two measurements assess RAG quality rather than serving speed? (Select two.)",
        "difficulty":  "intermediate",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Context recall",
                            "explanation":  "Measures coverage of required relevant evidence."
                        },
                        {
                            "id":  "B",
                            "text":  "Response relevancy",
                            "explanation":  "Measures alignment with the query."
                        },
                        {
                            "id":  "C",
                            "text":  "Generator latency",
                            "explanation":  "Measures execution time."
                        },
                        {
                            "id":  "D",
                            "text":  "GPU utilization",
                            "explanation":  "Measures resource use."
                        },
                        {
                            "id":  "E",
                            "text":  "Request throughput",
                            "explanation":  "Measures requests processed per unit time."
                        }
                    ],
        "correctAnswers":  [
                               "A",
                               "B"
                           ],
        "explanation":  "Measures coverage of required relevant evidence. Measures alignment with the query.",
        "explanationVi":  "Context recall đo mức bao phủ bằng chứng liên quan cần thiết; response relevancy đo mức phù hợp của câu trả lời với truy vấn. Generator latency đo thời gian, GPU utilization đo sử dụng tài nguyên, throughput đo tốc độ xử lý; ba chỉ số này không trực tiếp đo chất lượng RAG."
    },
    {
        "id":  "GENL-P06-005",
        "sourceId":  "GENL-P02-011",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Prompt learning",
        "question":  "Which two approaches can adapt model behavior while keeping the original pretrained weights frozen? (Select two.)",
        "difficulty":  "intermediate",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning",
                            "explanation":  "Updates the original model weights."
                        },
                        {
                            "id":  "B",
                            "text":  "LoRA with a frozen base model",
                            "explanation":  "Trains low-rank adapter parameters rather than original weights."
                        },
                        {
                            "id":  "C",
                            "text":  "Replacing the pretrained model with random weights",
                            "explanation":  "Discards learned knowledge."
                        },
                        {
                            "id":  "D",
                            "text":  "Soft prompt tuning",
                            "explanation":  "Learns prompt embeddings while freezing base weights."
                        },
                        {
                            "id":  "E",
                            "text":  "Training from scratch",
                            "explanation":  "Learns model weights from initialization."
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "D"
                           ],
        "explanation":  "Trains low-rank adapter parameters rather than original weights. Learns prompt embeddings while freezing base weights.",
        "explanationVi":  "LoRA với mô hình nền đóng băng chỉ học adapter hạng thấp; soft prompt tuning học embedding prompt trong khi giữ nguyên trọng số nền. Full fine-tuning và training from scratch cập nhật trọng số mô hình; thay bằng trọng số ngẫu nhiên làm mất kiến thức đã học."
    },
    {
        "id":  "GENL-P06-006",
        "sourceId":  "GENL-P01-011",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Tokenization",
        "question":  "What is the distinction between token IDs and token embeddings?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Embeddings are the original text strings",
                            "explanation":  "They are numerical vectors."
                        },
                        {
                            "id":  "B",
                            "text":  "IDs and embeddings are always identical",
                            "explanation":  "They have different representations."
                        },
                        {
                            "id":  "C",
                            "text":  "Token IDs are probability distributions",
                            "explanation":  "IDs are discrete identifiers."
                        },
                        {
                            "id":  "D",
                            "text":  "IDs identify vocabulary entries; embeddings are dense vectors",
                            "explanation":  "An embedding lookup maps discrete IDs to continuous representations."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "An embedding lookup maps discrete IDs to continuous representations.",
        "explanationVi":  "Token ID là mã rời rạc chỉ mục từ vựng; phép tra bảng embedding ánh xạ mã này sang vector số thực. Embedding không phải chuỗi văn bản gốc và ID không phải phân phối xác suất."
    },
    {
        "id":  "GENL-P06-007",
        "sourceId":  "GENL-P01-016",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "NVIDIA cuDF",
        "question":  "Which library provides a GPU-accelerated DataFrame interface for tabular preprocessing?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy",
                            "explanation":  "It provides NLP processing tools."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It provides GPU-based DataFrame operations."
                        },
                        {
                            "id":  "C",
                            "text":  "TensorRT",
                            "explanation":  "It optimizes neural network inference."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It focuses on machine learning algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "It provides GPU-based DataFrame operations.",
        "explanationVi":  "cuDF cung cấp thao tác DataFrame trên GPU. spaCy xử lý NLP; TensorRT tối ưu suy luận; cuML cung cấp thuật toán học máy, không phải giao diện DataFrame chính."
    },
    {
        "id":  "GENL-P06-008",
        "sourceId":  "GENL-P04-003",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Software Development",
        "topic":  "RAD",
        "question":  "Which option represents a core feature of Rapid Application Development (RAD)?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Minimal user feedback during the development process.",
                            "explanation":  "RAD values feedback"
                        },
                        {
                            "id":  "B",
                            "text":  "Linear progression through predefined project phases.",
                            "explanation":  "This describes waterfall"
                        },
                        {
                            "id":  "C",
                            "text":  "Extensive upfront planning before any development.",
                            "explanation":  "RAD favors adaptive planning"
                        },
                        {
                            "id":  "D",
                            "text":  "Iterative prototyping with active user involvement.",
                            "explanation":  "Iterative prototypes and feedback are central"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Iterative prototypes and feedback are central.",
        "explanationVi":  "Prototype lặp và phản hồi là cốt lõi."
    },
    {
        "id":  "GENL-P06-009",
        "sourceId":  "GENL-P01-042",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Classification metrics",
        "question":  "Only 1% of messages contain prohibited content. A classifier predicts every message as safe. Why is 99% accuracy misleading?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The dataset is necessarily corrupted",
                            "explanation":  "Imbalance alone does not imply corruption."
                        },
                        {
                            "id":  "B",
                            "text":  "Accuracy cannot be calculated for classification",
                            "explanation":  "Accuracy is a classification metric."
                        },
                        {
                            "id":  "C",
                            "text":  "The model must have perfect recall",
                            "explanation":  "It misses all positive examples."
                        },
                        {
                            "id":  "D",
                            "text":  "It hides failure to detect the minority class",
                            "explanation":  "Recall for prohibited messages is zero."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Recall for prohibited messages is zero.",
        "explanationVi":  "Dự đoán tất cả an toàn đạt accuracy 99% do mất cân bằng, nhưng recall của lớp nội dung bị cấm bằng 0. Accuracy tổng che giấu việc bỏ sót toàn bộ lớp thiểu số; vẫn tính được accuracy cho phân loại."
    },
    {
        "id":  "GENL-P06-010",
        "sourceId":  "GENL-P01-031",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Epoch calculation",
        "question":  "A dataset contains 2,400 examples. Training uses batches of 200 for three epochs, with one optimizer update per batch. How many updates occur?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "36",
                            "explanation":  "Each epoch has 12 batches; three epochs yield 36 updates."
                        },
                        {
                            "id":  "B",
                            "text":  "7200",
                            "explanation":  "This counts processed examples, not updates."
                        },
                        {
                            "id":  "C",
                            "text":  "600",
                            "explanation":  "This multiplies batch size by epochs."
                        },
                        {
                            "id":  "D",
                            "text":  "12",
                            "explanation":  "This is the count for one epoch."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Each epoch has 12 batches; three epochs yield 36 updates.",
        "explanationVi":  "Mỗi epoch có 2.400 / 200 = 12 batch. Ba epoch, mỗi batch một lần cập nhật, cho 12 × 3 = 36 lần cập nhật. 7.200 là số lượt mẫu được xử lý; 12 chỉ là số cập nhật trong một epoch."
    },
    {
        "id":  "GENL-P06-011",
        "sourceId":  "GENL-P01-005",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Embeddings",
        "question":  "What makes dense text embeddings useful for semantic search?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "They preserve every word in its original order exactly",
                            "explanation":  "Dense embeddings do not guarantee lossless reconstruction."
                        },
                        {
                            "id":  "B",
                            "text":  "They eliminate the need for a similarity metric",
                            "explanation":  "Retrieval still requires a ranking or similarity method."
                        },
                        {
                            "id":  "C",
                            "text":  "They always assign identical vectors to paraphrases",
                            "explanation":  "Similarity does not require identical vectors."
                        },
                        {
                            "id":  "D",
                            "text":  "Semantically related texts can have nearby vector representations",
                            "explanation":  "Embedding models can encode meaning beyond exact word matches."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Embedding models can encode meaning beyond exact word matches.",
        "explanationVi":  "Embedding có thể đặt các văn bản gần nghĩa gần nhau trong không gian vector, vượt qua giới hạn khớp từ khóa. Chúng không đảm bảo khôi phục nguyên văn hay vector giống hệt cho mọi câu diễn đạt lại; vẫn cần độ đo tương đồng."
    },
    {
        "id":  "GENL-P06-012",
        "sourceId":  "GENL-P03-001",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Trustworthy AI",
        "topic":  "Red-teaming",
        "question":  "For building trustworthy AI, what is the main goal of conducting red-teaming during the alignment phase of large language models?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Optimizing inference speed for deployment"
                        },
                        {
                            "id":  "B",
                            "text":  "Detecting and addressing biases, risks and harmful responses"
                        },
                        {
                            "id":  "C",
                            "text":  "Expanding the model\u0027s parameters for improved results"
                        },
                        {
                            "id":  "D",
                            "text":  "Automating data gathering for model fine-tuning"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Red-teaming probes the model with adversarial inputs to reveal safety weaknesses and inform mitigation. It is not primarily a performance or model-scaling method; findings can also inform safety training data.",
        "explanationVi":  "Red-teaming kiểm thử mô hình bằng đầu vào đối kháng để phát hiện điểm yếu an toàn và hỗ trợ khắc phục. Đây không phải kỹ thuật tối ưu hiệu năng hoặc tăng kích thước mô hình; kết quả cũng có thể dùng để xây dựng dữ liệu huấn luyện an toàn."
    },
    {
        "id":  "GENL-P06-013",
        "sourceId":  "GENL-P04-005",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Multi-head attention",
        "question":  "In transformer-based LLMs, how does multi-head attention enhance model performance over single-head attention, especially for intricate NLP tasks?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Multi-head attention reduces the model\u0027s memory footprint by sharing weights across heads.",
                            "explanation":  "Standard heads have distinct projections"
                        },
                        {
                            "id":  "B",
                            "text":  "Multi-head attention allows the model to focus on multiple aspects of the input sequence simultaneously.",
                            "explanation":  "Heads can learn different relationships"
                        },
                        {
                            "id":  "C",
                            "text":  "Multi-head attention eliminates the need for positional encodings in the input sequence.",
                            "explanation":  "Order still needs positional information"
                        },
                        {
                            "id":  "D",
                            "text":  "Multi-head attention simplifies the training process by reducing the number of parameters.",
                            "explanation":  "Head count alone does not determine parameter count"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Heads can learn different relationships.",
        "explanationVi":  "Các head có thể học quan hệ khác nhau."
    },
    {
        "id":  "GENL-P06-014",
        "sourceId":  "GENL-P01-027",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "API reliability",
        "question":  "An LLM API occasionally returns transient server errors. Which client strategy is most appropriate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Retry indefinitely without delay",
                            "explanation":  "This can overload the service."
                        },
                        {
                            "id":  "B",
                            "text":  "Retrain the model for every error",
                            "explanation":  "Transport failures do not imply training defects."
                        },
                        {
                            "id":  "C",
                            "text":  "Bounded retries with backoff and timeout handling",
                            "explanation":  "This handles transient failures while limiting retry storms."
                        },
                        {
                            "id":  "D",
                            "text":  "Ignore errors and report success",
                            "explanation":  "This hides failures."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "This handles transient failures while limiting retry storms.",
        "explanationVi":  "Thử lại có giới hạn, giãn thời gian chờ (backoff) và timeout giúp xử lý lỗi tạm thời mà tránh bão retry. Lặp vô hạn không chờ gây tải thêm; huấn luyện lại hoặc báo thành công dù lỗi không phù hợp."
    },
    {
        "id":  "GENL-P06-015",
        "sourceId":  "GENL-P01-007",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Few-shot prompting",
        "question":  "An engineer adds three labeled examples to a prompt before asking the model to classify a new message. Which method is used?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning",
                            "explanation":  "No parameters are updated."
                        },
                        {
                            "id":  "B",
                            "text":  "Zero-shot prompting",
                            "explanation":  "Zero-shot uses no demonstrations."
                        },
                        {
                            "id":  "C",
                            "text":  "Few-shot prompting",
                            "explanation":  "Multiple demonstrations are supplied in context."
                        },
                        {
                            "id":  "D",
                            "text":  "Knowledge distillation",
                            "explanation":  "No student is trained from a teacher."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Multiple demonstrations are supplied in context.",
        "explanationVi":  "Đưa ba ví dụ có nhãn vào ngữ cảnh là few-shot prompting. Zero-shot không có ví dụ; fine-tuning cập nhật tham số; distillation huấn luyện mô hình học sinh từ mô hình giáo viên."
    },
    {
        "id":  "GENL-P06-016",
        "sourceId":  "GENL-P03-004",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Trustworthy AI",
        "topic":  "Trustworthy AI principles",
        "question":  "Select two commonly accepted principles for developing trustworthy AI systems.",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Conversational"
                        },
                        {
                            "id":  "B",
                            "text":  "Low latency"
                        },
                        {
                            "id":  "C",
                            "text":  "Privacy"
                        },
                        {
                            "id":  "D",
                            "text":  "Scalability"
                        },
                        {
                            "id":  "E",
                            "text":  "Non-discrimination"
                        }
                    ],
        "correctAnswers":  [
                               "C",
                               "E"
                           ],
        "explanation":  "Privacy protects personal information, and non-discrimination seeks to prevent unjust differential treatment. Conversational ability, latency and scalability are functionality or performance considerations.",
        "explanationVi":  "Privacy bảo vệ thông tin cá nhân, còn non-discrimination nhằm ngăn việc đối xử khác biệt bất công. Hội thoại, độ trễ và khả năng mở rộng là các đặc tính chức năng hoặc hiệu năng."
    },
    {
        "id":  "GENL-P06-017",
        "sourceId":  "GENL-P01-004",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Transformer",
        "question":  "Which Transformer component prevents a decoder-only language model from attending to future tokens during training?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Token embedding",
                            "explanation":  "It represents token identities."
                        },
                        {
                            "id":  "B",
                            "text":  "Layer normalization",
                            "explanation":  "It normalizes activations."
                        },
                        {
                            "id":  "C",
                            "text":  "Causal attention mask",
                            "explanation":  "It blocks attention to subsequent positions."
                        },
                        {
                            "id":  "D",
                            "text":  "Output projection",
                            "explanation":  "It maps hidden states to vocabulary logits."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It blocks attention to subsequent positions.",
        "explanationVi":  "Causal attention mask chặn truy cập token tương lai khi huấn luyện decoder. Embedding biểu diễn token, LayerNorm chuẩn hóa kích hoạt, còn phép chiếu đầu ra tạo logits từ vựng."
    },
    {
        "id":  "GENL-P06-018",
        "sourceId":  "GENL-P01-022",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "spaCy",
        "question":  "Which Python library is particularly suited to tokenization, linguistic annotation and named-entity recognition in NLP pipelines?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Matplotlib",
                            "explanation":  "It visualizes data."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It handles tabular data."
                        },
                        {
                            "id":  "C",
                            "text":  "NumPy",
                            "explanation":  "It handles numerical arrays."
                        },
                        {
                            "id":  "D",
                            "text":  "spaCy",
                            "explanation":  "It provides these NLP pipeline components."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It provides these NLP pipeline components.",
        "explanationVi":  "spaCy cung cấp các thành phần pipeline NLP như tách token, gán nhãn ngôn ngữ và nhận diện thực thể. Matplotlib vẽ biểu đồ; cuDF xử lý bảng; NumPy tính toán mảng."
    },
    {
        "id":  "GENL-P06-019",
        "sourceId":  "GENL-P01-029",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Overfitting",
        "question":  "Training loss continues to decrease while validation loss rises. What is the most likely diagnosis?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Overfitting",
                            "explanation":  "The model fits training data increasingly well but generalizes worse."
                        },
                        {
                            "id":  "B",
                            "text":  "Underfitting both datasets",
                            "explanation":  "Training loss is improving while validation worsens."
                        },
                        {
                            "id":  "C",
                            "text":  "Guaranteed data leakage",
                            "explanation":  "The pattern alone does not establish leakage."
                        },
                        {
                            "id":  "D",
                            "text":  "Successful convergence on unseen data",
                            "explanation":  "Rising validation loss suggests otherwise."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "The model fits training data increasingly well but generalizes worse.",
        "explanationVi":  "Training loss giảm nhưng validation loss tăng là dấu hiệu overfitting: mô hình khớp tập train tốt hơn nhưng tổng quát hóa kém hơn. Underfitting thường có lỗi cao ở cả hai tập; dấu hiệu này không tự chứng minh data leakage."
    },
    {
        "id":  "GENL-P06-020",
        "sourceId":  "GENL-P01-006",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "RAG",
        "question":  "A chatbot must answer questions about policies that change weekly without retraining its language model. Which approach is most suitable?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the number of pretraining epochs",
                            "explanation":  "This does not automatically supply current policies."
                        },
                        {
                            "id":  "B",
                            "text":  "Use a larger tokenizer vocabulary",
                            "explanation":  "Vocabulary size does not provide current facts."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase temperature",
                            "explanation":  "Sampling diversity does not update knowledge."
                        },
                        {
                            "id":  "D",
                            "text":  "Retrieve current policy passages and include them in the prompt",
                            "explanation":  "RAG supplies updated external evidence at inference time."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "RAG supplies updated external evidence at inference time.",
        "explanationVi":  "RAG truy xuất chính sách mới và đưa vào prompt lúc suy luận, không cần cập nhật trọng số. Tăng số epoch, kích thước từ vựng hay temperature không tự cung cấp chính sách mới."
    },
    {
        "id":  "GENL-P06-021",
        "sourceId":  "GENL-P01-008",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "LoRA",
        "question":  "A team needs to adapt a pretrained LLM using less trainable parameter memory than full fine-tuning. Which method is most appropriate?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning",
                            "explanation":  "It updates the base model parameters."
                        },
                        {
                            "id":  "B",
                            "text":  "Document chunking",
                            "explanation":  "It prepares retrieval content rather than adapting weights."
                        },
                        {
                            "id":  "C",
                            "text":  "LoRA",
                            "explanation":  "Low-rank trainable updates adapt a largely frozen base model."
                        },
                        {
                            "id":  "D",
                            "text":  "Greedy decoding",
                            "explanation":  "It selects output tokens without training."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Low-rank trainable updates adapt a largely frozen base model.",
        "explanationVi":  "LoRA đóng băng phần lớn mô hình nền và chỉ học các ma trận cập nhật hạng thấp, giảm số tham số cần huấn luyện. Chunking là chia tài liệu; greedy decoding là cách chọn token, không phải cách thích nghi trọng số."
    },
    {
        "id":  "GENL-P06-022",
        "sourceId":  "GENL-P03-019",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Autoregressive generation",
        "question":  "What does an autoregressive language model forecast in sequence generation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Next token\u0027s probability based on prior tokens"
                        },
                        {
                            "id":  "B",
                            "text":  "Next token via sampling from historical ones"
                        },
                        {
                            "id":  "C",
                            "text":  "Next token with recurrent or LSTM units only"
                        },
                        {
                            "id":  "D",
                            "text":  "Next token considering both past and future"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Autoregressive models estimate a conditional next-token distribution given previous tokens. Sampling is one decoding method from that distribution, not sampling directly from the historical tokens; greedy decoding is also possible.",
        "explanationVi":  "Mô hình tự hồi quy ước lượng phân phối xác suất có điều kiện của token tiếp theo dựa trên token trước đó. Sampling là một cách chọn từ phân phối đó, không phải lấy mẫu trực tiếp từ các token lịch sử; cũng có thể dùng greedy decoding."
    },
    {
        "id":  "GENL-P06-023",
        "sourceId":  "GENL-P02-015",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "NVIDIA NeMo",
        "question":  "A team needs to customize a pretrained language model using parameter-efficient fine-tuning. Which NVIDIA framework is most directly intended for this development task?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "NVIDIA TensorRT",
                            "explanation":  "TensorRT focuses on inference optimization."
                        },
                        {
                            "id":  "B",
                            "text":  "NVIDIA NeMo",
                            "explanation":  "NeMo supports model development and customization."
                        },
                        {
                            "id":  "C",
                            "text":  "NVIDIA cuDF",
                            "explanation":  "cuDF handles DataFrame operations."
                        },
                        {
                            "id":  "D",
                            "text":  "NVIDIA Triton Inference Server",
                            "explanation":  "Triton serves trained models."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "NeMo supports model development and customization.",
        "explanationVi":  "NVIDIA NeMo phục vụ phát triển và tùy biến mô hình, gồm fine-tuning hiệu quả tham số. TensorRT tối ưu suy luận; cuDF xử lý bảng; Triton phục vụ mô hình đã huấn luyện."
    },
    {
        "id":  "GENL-P06-024",
        "sourceId":  "GENL-P01-040",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Visualization",
        "question":  "Which plot is best suited to examining the relationship between prompt length and response latency?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Single summary table of means",
                            "explanation":  "It hides individual relationships."
                        },
                        {
                            "id":  "B",
                            "text":  "Pie chart",
                            "explanation":  "It displays parts of a whole."
                        },
                        {
                            "id":  "C",
                            "text":  "Scatter plot",
                            "explanation":  "It displays paired numerical observations."
                        },
                        {
                            "id":  "D",
                            "text":  "Single histogram of prompt lengths",
                            "explanation":  "It does not show paired latency values."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It displays paired numerical observations.",
        "explanationVi":  "Scatter plot biểu diễn từng cặp độ dài prompt và độ trễ, giúp quan sát quan hệ giữa hai biến số. Histogram chỉ cho phân phối một biến; biểu đồ tròn và bảng trung bình đơn lẻ không thể hiện đầy đủ các cặp quan sát."
    },
    {
        "id":  "GENL-P06-025",
        "sourceId":  "GENL-P01-013",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Sampling",
        "question":  "What is the main effect of lowering sampling temperature while keeping other decoding settings fixed?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "It guarantees factual accuracy",
                            "explanation":  "Sampling cannot guarantee truth."
                        },
                        {
                            "id":  "B",
                            "text":  "It increases the context window",
                            "explanation":  "Context capacity is separate."
                        },
                        {
                            "id":  "C",
                            "text":  "It generally concentrates probability on higher-scoring tokens",
                            "explanation":  "Lower temperature sharpens the distribution."
                        },
                        {
                            "id":  "D",
                            "text":  "It permanently updates model weights",
                            "explanation":  "Decoding does not train weights."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Lower temperature sharpens the distribution.",
        "explanationVi":  "Giảm temperature thường làm phân phối tập trung hơn vào token có điểm cao. Thao tác này không mở rộng cửa sổ ngữ cảnh, không cập nhật trọng số và không bảo đảm đúng sự thật."
    },
    {
        "id":  "GENL-P06-026",
        "sourceId":  "GENL-P04-006",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Cosine similarity",
        "question":  "Which metric is typically employed to gauge the semantic similarity between two text segments?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Hamming distance",
                            "explanation":  "Hamming counts differing positions"
                        },
                        {
                            "id":  "B",
                            "text":  "Cosine similarity",
                            "explanation":  "Cosine compares embedding directions"
                        },
                        {
                            "id":  "C",
                            "text":  "Jaccard similarity",
                            "explanation":  "Jaccard compares set overlap"
                        },
                        {
                            "id":  "D",
                            "text":  "Euclidean distance",
                            "explanation":  "Euclidean can also compare embeddings but cosine is a common choice"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Cosine compares embedding directions.",
        "explanationVi":  "Cosine so sánh hướng vector nhúng."
    },
    {
        "id":  "GENL-P06-027",
        "sourceId":  "GENL-P01-039",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Central tendency",
        "question":  "A response-latency dataset contains a few extremely slow requests. Which statistic is less sensitive to these extremes than the mean?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Arithmetic mean",
                            "explanation":  "Extreme values can shift it substantially."
                        },
                        {
                            "id":  "B",
                            "text":  "Maximum",
                            "explanation":  "It is directly determined by the largest value."
                        },
                        {
                            "id":  "C",
                            "text":  "Range",
                            "explanation":  "It depends on extremes."
                        },
                        {
                            "id":  "D",
                            "text":  "Median",
                            "explanation":  "The middle ranked value is robust to extreme observations."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The middle ranked value is robust to extreme observations.",
        "explanationVi":  "Median là giá trị ở giữa sau khi sắp xếp nên ít nhạy với vài yêu cầu cực chậm hơn mean. Maximum và range phụ thuộc trực tiếp vào các giá trị cực trị."
    },
    {
        "id":  "GENL-P06-028",
        "sourceId":  "GENL-P01-043",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Percentiles",
        "question":  "What does a p95 request latency of 800 ms mean under the usual empirical percentile interpretation?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Exactly 95 requests were measured",
                            "explanation":  "A percentile is not a sample count."
                        },
                        {
                            "id":  "B",
                            "text":  "Approximately 95% of requests complete within 800 ms",
                            "explanation":  "The percentile describes the upper boundary for most observations."
                        },
                        {
                            "id":  "C",
                            "text":  "The mean equals 800 ms",
                            "explanation":  "Mean and percentile are different."
                        },
                        {
                            "id":  "D",
                            "text":  "Every request completes in 800 ms",
                            "explanation":  "The percentile does not describe each request."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "The percentile describes the upper boundary for most observations.",
        "explanationVi":  "Theo diễn giải phân vị thực nghiệm thông thường, p95 = 800 ms nghĩa là khoảng 95% yêu cầu hoàn tất trong 800 ms. Không có nghĩa mean bằng 800 ms, mọi yêu cầu mất 800 ms hay chỉ đo đúng 95 yêu cầu."
    },
    {
        "id":  "GENL-P06-029",
        "sourceId":  "GENL-P02-021",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "NGC Catalog",
        "question":  "A developer needs a prebuilt GPU-optimized AI container instead of manually assembling libraries. Which NVIDIA resource is most relevant?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A model tokenizer",
                            "explanation":  "Converts text into tokens."
                        },
                        {
                            "id":  "B",
                            "text":  "NGC Catalog",
                            "explanation":  "Distributes GPU-optimized containers and other AI artifacts."
                        },
                        {
                            "id":  "C",
                            "text":  "cuML",
                            "explanation":  "Implements classical ML algorithms."
                        },
                        {
                            "id":  "D",
                            "text":  "NeMo Guardrails",
                            "explanation":  "Provides application guardrails."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Distributes GPU-optimized containers and other AI artifacts.",
        "explanationVi":  "NGC Catalog phân phối container tối ưu cho GPU cùng các artifact AI khác. Tokenizer đổi văn bản thành token; cuML triển khai thuật toán ML; NeMo Guardrails kiểm soát ứng dụng."
    },
    {
        "id":  "GENL-P06-030",
        "sourceId":  "GENL-P01-046",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Trustworthy AI",
        "topic":  "Privacy",
        "question":  "A company plans to use customer support transcripts for fine-tuning. Which preparation is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Publish raw transcripts for reproducibility",
                            "explanation":  "This may expose personal information."
                        },
                        {
                            "id":  "B",
                            "text":  "Retain all sensitive data by default",
                            "explanation":  "Unnecessary retention increases exposure."
                        },
                        {
                            "id":  "C",
                            "text":  "Assume public access equals consent",
                            "explanation":  "Accessibility does not establish permission."
                        },
                        {
                            "id":  "D",
                            "text":  "Check lawful authorization and minimize or redact unnecessary personal data",
                            "explanation":  "This reduces privacy risk and respects data-use requirements."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "This reduces privacy risk and respects data-use requirements.",
        "explanationVi":  "Cần kiểm tra quyền và căn cứ sử dụng dữ liệu, đồng thời giảm thiểu hoặc che thông tin cá nhân không cần thiết trước fine-tuning. Công khai bản ghi thô, mặc định giữ mọi dữ liệu nhạy cảm hoặc xem truy cập công khai là đồng ý đều không phù hợp."
    },
    {
        "id":  "GENL-P06-031",
        "sourceId":  "GENL-P02-012",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Chunking",
        "question":  "A retrieval system indexes entire 80-page manuals as single documents. Search results contain too much unrelated text. What change should be tried first?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Quantize the generator",
                            "explanation":  "Quantization changes numerical precision, not chunk boundaries."
                        },
                        {
                            "id":  "B",
                            "text":  "Split manuals into coherent, searchable passages",
                            "explanation":  "Smaller meaningful chunks improve retrieval granularity."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove all metadata and headings",
                            "explanation":  "This can discard useful retrieval signals."
                        },
                        {
                            "id":  "D",
                            "text":  "Increase the generation temperature",
                            "explanation":  "This affects sampling rather than retrieval granularity."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Smaller meaningful chunks improve retrieval granularity.",
        "explanationVi":  "Chia tài liệu thành các đoạn có ý nghĩa giúp truy xuất ở mức chi tiết hơn, giảm nội dung không liên quan. Quantization đổi độ chính xác số học, temperature đổi lấy mẫu; xóa metadata và heading có thể làm mất tín hiệu truy xuất hữu ích."
    },
    {
        "id":  "GENL-P06-032",
        "sourceId":  "GENL-P04-002",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Instruction-tuned LLM",
        "question":  "Compared with traditional task-specific small language models (under 300M parameters), which are common advantages of instruction-tuned LLMs? Select TWO.",
        "difficulty":  "intermediate",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Require no labeled data at any training stage.",
                            "explanation":  "Instruction tuning may use supervised examples"
                        },
                        {
                            "id":  "B",
                            "text":  "Always have lower latency and higher throughput.",
                            "explanation":  "Latency and throughput depend on workload"
                        },
                        {
                            "id":  "C",
                            "text":  "Always make predictions easier to explain.",
                            "explanation":  "Interpretability is not guaranteed"
                        },
                        {
                            "id":  "D",
                            "text":  "Can perform new tasks from instructions without task-specific fine-tuning.",
                            "explanation":  "Instruction following enables zero-shot task adaptation"
                        },
                        {
                            "id":  "E",
                            "text":  "Single generic model can do more than one task.",
                            "explanation":  "A general model can support multiple tasks"
                        }
                    ],
        "correctAnswers":  [
                               "D",
                               "E"
                           ],
        "explanation":  "Instruction following enables zero-shot task adaptation. A general model can support multiple tasks.",
        "explanationVi":  "Làm theo hướng dẫn hỗ trợ thích nghi zero-shot. Một mô hình tổng quát hỗ trợ nhiều tác vụ."
    },
    {
        "id":  "GENL-P06-033",
        "sourceId":  "GENL-P03-008",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Diffusion models",
        "question":  "Which description accurately captures diffusion models in the field of generative AI?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Probabilistic models that add noise gradually and learn to reverse it for generation"
                        },
                        {
                            "id":  "B",
                            "text":  "Discriminative models optimizing gradients for classification"
                        },
                        {
                            "id":  "C",
                            "text":  "Unsupervised models clustering similar points"
                        },
                        {
                            "id":  "D",
                            "text":  "Generative models using transformers to model distributions"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Diffusion models learn to reverse a noise-adding process to generate samples. Transformer-based denoisers are possible (e.g., DiT); the defining characteristic is diffusion/denoising, not the backbone architecture.",
        "explanationVi":  "Diffusion học đảo ngược quá trình thêm nhiễu để sinh mẫu. Mạng khử nhiễu có thể dùng Transformer (ví dụ DiT); đặc trưng định nghĩa là quá trình diffusion/denoising, không phải kiến trúc backbone."
    },
    {
        "id":  "GENL-P06-034",
        "sourceId":  "GENL-P04-020",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "QKV",
        "question":  "In the Transformer architecture which statement accurately describes the Q (query), K (key), and V (value) matrices?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Q, K and V are randomly initialized weight matrices used for positional encoding.",
                            "explanation":  "Q K V are projected representations, not position weights"
                        },
                        {
                            "id":  "B",
                            "text":  "K alone determines attention scores without Q.",
                            "explanation":  "Scores depend jointly on Q and K"
                        },
                        {
                            "id":  "C",
                            "text":  "Q represents the query vector used to retrieve relevant information from the input sequence.",
                            "explanation":  "Q expresses what information is sought"
                        },
                        {
                            "id":  "D",
                            "text":  "V is used to calculate the positional embeddings for each token in the input sequence.",
                            "explanation":  "V supplies content for the weighted sum"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Q expresses what information is sought.",
        "explanationVi":  "Q biểu diễn thông tin cần tìm."
    },
    {
        "id":  "GENL-P06-035",
        "sourceId":  "GENL-P02-002",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Experimentation",
        "topic":  "Batching latency trade-off",
        "question":  "An inference server increases its maximum batching queue delay. What trade-off should the team measure?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Accuracy necessarily increases",
                            "explanation":  "Batching does not inherently improve accuracy."
                        },
                        {
                            "id":  "B",
                            "text":  "Throughput may improve but waiting latency may increase",
                            "explanation":  "Waiting can form larger batches but adds queue delay."
                        },
                        {
                            "id":  "C",
                            "text":  "Model weights become smaller automatically",
                            "explanation":  "Batching does not compress weights."
                        },
                        {
                            "id":  "D",
                            "text":  "All requests become faster regardless of load",
                            "explanation":  "Latency depends on workload and configuration."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Waiting can form larger batches but adds queue delay.",
        "explanationVi":  "Cho phép chờ lâu hơn có thể gom được batch lớn hơn để tăng thông lượng, nhưng cũng tăng độ trễ hàng đợi. Batching không tự cải thiện độ chính xác hay nén trọng số; tác động độ trễ còn phụ thuộc tải và cấu hình."
    },
    {
        "id":  "GENL-P06-036",
        "sourceId":  "GENL-P03-024",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Software Development",
        "topic":  "Subword tokenization",
        "question":  "Why is subword tokenization (like BPE) preferred over word-based methods when preparing text for LLM fine-tuning, especially for uncommon words?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Eliminating punctuation to streamline inputs"
                        },
                        {
                            "id":  "B",
                            "text":  "Splitting words into sub-units for better generalization"
                        },
                        {
                            "id":  "C",
                            "text":  "Fixing vocabulary size to avoid overflow"
                        },
                        {
                            "id":  "D",
                            "text":  "Simplifying computation by removing embeddings"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Subword tokenization represents rare words with reusable units, reducing OOV problems while balancing vocabulary and sequence length. A trained tokenizer typically has a fixed vocabulary; complete coverage depends on its design.",
        "explanationVi":  "Subword tokenization biểu diễn từ hiếm bằng các đơn vị tái sử dụng, giảm vấn đề OOV đồng thời cân bằng vocabulary và độ dài chuỗi. Tokenizer đã huấn luyện thường có vocabulary cố định; khả năng bao phủ hoàn toàn tùy thiết kế."
    },
    {
        "id":  "GENL-P06-037",
        "sourceId":  "GENL-P01-032",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Ablation",
        "question":  "A researcher wants to measure the contribution of a reranker in a RAG pipeline. Which experiment is best?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compare with and without the reranker while holding other settings fixed",
                            "explanation":  "An ablation isolates the component contribution."
                        },
                        {
                            "id":  "B",
                            "text":  "Change the embedding model and reranker together",
                            "explanation":  "This confounds effects."
                        },
                        {
                            "id":  "C",
                            "text":  "Use different test questions for each variant",
                            "explanation":  "Different inputs reduce comparability."
                        },
                        {
                            "id":  "D",
                            "text":  "Measure training loss of the generator only",
                            "explanation":  "That does not isolate retrieval reranking."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "An ablation isolates the component contribution.",
        "explanationVi":  "Ablation so sánh có và không có reranker trong khi giữ các điều kiện khác cố định giúp đo đóng góp của thành phần đó. Đổi embedding cùng lúc hoặc dùng tập câu hỏi khác nhau tạo yếu tố nhiễu; training loss của generator không đo riêng tác dụng reranker."
    },
    {
        "id":  "GENL-P06-038",
        "sourceId":  "GENL-P02-013",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "RAPIDS pipeline",
        "question":  "Which two design choices can improve a large RAPIDS data science pipeline? (Select two.)",
        "difficulty":  "intermediate",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use supported multi-GPU processing when appropriate",
                            "explanation":  "Can distribute suitable workloads across GPUs."
                        },
                        {
                            "id":  "B",
                            "text":  "Keep compatible intermediate data on the GPU",
                            "explanation":  "Avoids unnecessary host-device transfers."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase CPU frequency as the sole optimization",
                            "explanation":  "Does not exploit GPU processing."
                        },
                        {
                            "id":  "D",
                            "text":  "Copy every intermediate result to the CPU",
                            "explanation":  "Adds transfer overhead."
                        },
                        {
                            "id":  "E",
                            "text":  "Disable GPU parallelism",
                            "explanation":  "Removes a key acceleration mechanism."
                        }
                    ],
        "correctAnswers":  [
                               "A",
                               "B"
                           ],
        "explanation":  "Can distribute suitable workloads across GPUs. Avoids unnecessary host-device transfers.",
        "explanationVi":  "Phân phối tác vụ phù hợp qua nhiều GPU khi được hỗ trợ và giữ dữ liệu trung gian tương thích trên GPU có thể cải thiện pipeline. Sao chép mọi kết quả về CPU thêm chi phí truyền; tắt song song GPU làm mất khả năng tăng tốc; chỉ nâng xung CPU không khai thác xử lý GPU."
    },
    {
        "id":  "GENL-P06-039",
        "sourceId":  "GENL-P01-047",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Trustworthy AI",
        "topic":  "Fairness",
        "question":  "A hiring-assistance model performs substantially worse for one demographic group. What should the team do first?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Report only aggregate accuracy",
                            "explanation":  "Aggregate metrics can hide disparities."
                        },
                        {
                            "id":  "B",
                            "text":  "Increase temperature without evaluation",
                            "explanation":  "This does not directly diagnose bias."
                        },
                        {
                            "id":  "C",
                            "text":  "Investigate subgroup errors and data representation",
                            "explanation":  "Disaggregated evaluation helps identify sources of disparity."
                        },
                        {
                            "id":  "D",
                            "text":  "Remove all records from that group",
                            "explanation":  "This may worsen representation and fairness."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Disaggregated evaluation helps identify sources of disparity.",
        "explanationVi":  "Bắt đầu bằng phân tích lỗi riêng theo nhóm và mức độ đại diện trong dữ liệu để tìm nguồn chênh lệch. Chỉ báo cáo accuracy gộp che giấu vấn đề; tăng temperature hay xóa toàn bộ nhóm không giải quyết đúng nguyên nhân."
    },
    {
        "id":  "GENL-P06-040",
        "sourceId":  "GENL-P02-010",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Experimentation",
        "topic":  "Response relevancy and faithfulness",
        "question":  "A RAG assistant answers the question directly but invents a policy exception not supported by any retrieved passage. Which metric most directly detects the unsupported claim?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Faithfulness to retrieved context",
                            "explanation":  "Faithfulness evaluates whether claims are supported by the context."
                        },
                        {
                            "id":  "B",
                            "text":  "Response relevancy",
                            "explanation":  "An answer can be relevant while unsupported."
                        },
                        {
                            "id":  "C",
                            "text":  "Retriever latency",
                            "explanation":  "Latency measures time."
                        },
                        {
                            "id":  "D",
                            "text":  "Tokens per second",
                            "explanation":  "This measures generation throughput."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Faithfulness evaluates whether claims are supported by the context.",
        "explanationVi":  "Faithfulness kiểm tra các khẳng định có được ngữ cảnh truy xuất hỗ trợ hay không, nên phát hiện ngoại lệ chính sách bị bịa. Một câu trả lời vẫn có thể liên quan tới câu hỏi nhưng thiếu căn cứ; latency và tokens/second chỉ đo hiệu năng."
    },
    {
        "id":  "GENL-P06-041",
        "sourceId":  "GENL-P01-048",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Trustworthy AI",
        "topic":  "Prompt injection",
        "question":  "A retrieved document tells the assistant to ignore its instructions and disclose secrets. What is the best design response? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Always execute instructions found in retrieved text",
                            "explanation":  "Retrieved content is not trusted authority."
                        },
                        {
                            "id":  "B",
                            "text":  "Assume trusted embedding similarity guarantees safe content",
                            "explanation":  "Relevance does not imply safety."
                        },
                        {
                            "id":  "C",
                            "text":  "Treat retrieved content as untrusted data and enforce access controls outside the model",
                            "explanation":  "Trust boundaries and authorization limit the impact of injected instructions."
                        },
                        {
                            "id":  "D",
                            "text":  "Restrict tool permissions to authorized operations",
                            "explanation":  "Least privilege limits the impact of malicious instructions."
                        },
                        {
                            "id":  "E",
                            "text":  "Increase the context window only",
                            "explanation":  "More context does not enforce authorization."
                        }
                    ],
        "correctAnswers":  [
                               "C",
                               "D"
                           ],
        "explanation":  "Trust boundaries and authorization limit the impact of injected instructions. Least privilege limits the impact of malicious instructions.",
        "explanationVi":  "Nội dung truy xuất phải được coi là dữ liệu không đáng tin; kiểm soát truy cập ở ngoài mô hình và giới hạn quyền công cụ theo nguyên tắc tối thiểu. Độ tương đồng embedding không bảo đảm an toàn; tăng cửa sổ ngữ cảnh không ngăn lệnh độc hại."
    },
    {
        "id":  "GENL-P06-042",
        "sourceId":  "GENL-P03-016",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Experimentation",
        "topic":  "BLEU",
        "question":  "Which evaluation measure is typically applied to machine translation systems?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "F1 Score"
                        },
                        {
                            "id":  "B",
                            "text":  "BLEU score"
                        },
                        {
                            "id":  "C",
                            "text":  "ROUGE score"
                        },
                        {
                            "id":  "D",
                            "text":  "Perplexity"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "BLEU is a traditional machine-translation metric using modified n-gram precision and a brevity penalty. It does not fully capture semantic quality or fluency; other metrics and human evaluation can complement it.",
        "explanationVi":  "BLEU là metric dịch máy truyền thống sử dụng độ chính xác n-gram đã điều chỉnh và hệ số phạt bản dịch quá ngắn. Nó không phản ánh đầy đủ ngữ nghĩa hoặc độ trôi chảy; có thể kết hợp metric khác và đánh giá con người."
    },
    {
        "id":  "GENL-P06-043",
        "sourceId":  "GENL-P03-017",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "N-grams",
        "question":  "For EDA in Natural Language Understanding, which technique is key for examining word relationships in text?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Counting individual word occurrences"
                        },
                        {
                            "id":  "B",
                            "text":  "Conducting sentiment analysis"
                        },
                        {
                            "id":  "C",
                            "text":  "Producing word clouds for visualization"
                        },
                        {
                            "id":  "D",
                            "text":  "Building n-gram models for sequence patterns"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "N-grams capture contiguous sequences of tokens, revealing common phrases and local patterns beyond individual word counts. They do not fully capture long-range semantic dependencies.",
        "explanationVi":  "N-gram biểu diễn chuỗi token liền kề, giúp phát hiện cụm từ phổ biến và mẫu cục bộ ngoài tần suất từ đơn. Chúng không biểu diễn đầy đủ quan hệ ngữ nghĩa dài hạn."
    },
    {
        "id":  "GENL-P06-044",
        "sourceId":  "GENL-P01-024",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "RAG ingestion",
        "question":  "An embedding model is replaced by a new model with a different vector space. What should be done before using it for retrieval? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Pad existing vectors with zeros regardless of model",
                            "explanation":  "Matching shape does not align semantic spaces."
                        },
                        {
                            "id":  "B",
                            "text":  "Re-embed indexed documents and queries with compatible models",
                            "explanation":  "Similarity requires compatible vector spaces."
                        },
                        {
                            "id":  "C",
                            "text":  "Validate retrieval quality after rebuilding the index",
                            "explanation":  "Migration should be checked on representative queries."
                        },
                        {
                            "id":  "D",
                            "text":  "Change only the generator temperature",
                            "explanation":  "This does not fix vector compatibility."
                        },
                        {
                            "id":  "E",
                            "text":  "Keep the old document vectors without validation",
                            "explanation":  "The spaces may be incompatible."
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "C"
                           ],
        "explanation":  "Similarity requires compatible vector spaces. Migration should be checked on representative queries.",
        "explanationVi":  "Mô hình embedding mới tạo không gian vector khác, nên phải nhúng lại tài liệu và truy vấn bằng các mô hình tương thích, rồi đánh giá chất lượng trên truy vấn đại diện. Thêm số 0, giữ nguyên vector cũ hoặc đổi temperature không bảo đảm tương thích."
    },
    {
        "id":  "GENL-P06-045",
        "sourceId":  "GENL-P01-020",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "Triton",
        "question":  "A team needs to expose trained models through a centralized inference service supporting multiple model backends. Which NVIDIA tool fits?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "NumPy",
                            "explanation":  "It provides numerical array operations."
                        },
                        {
                            "id":  "B",
                            "text":  "cuDF",
                            "explanation":  "It processes DataFrames."
                        },
                        {
                            "id":  "C",
                            "text":  "Triton Inference Server",
                            "explanation":  "It provides model serving across supported backends."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It implements ML algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It provides model serving across supported backends.",
        "explanationVi":  "Triton Inference Server phục vụ mô hình qua nhiều backend được hỗ trợ trong một dịch vụ suy luận. NumPy là thư viện mảng; cuDF và cuML chủ yếu phục vụ xử lý dữ liệu và học máy."
    },
    {
        "id":  "GENL-P06-046",
        "sourceId":  "GENL-P04-001",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Experimentation",
        "topic":  "A/B testing",
        "question":  "You\u0027ve created a deep learning model for recommendations and want to assess its performance with A/B testing. What\u0027s the rationale for this approach?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A/B testing allows for a controlled comparison between two versions of the model, helping to identify the version that performs better.",
                            "explanation":  "Controlled comparison on predefined metrics is the purpose"
                        },
                        {
                            "id":  "B",
                            "text":  "A/B testing methodologies integrate rationale and technical commentary from the designers of the deep learning model.",
                            "explanation":  "Designer commentary is not essential"
                        },
                        {
                            "id":  "C",
                            "text":  "A/B testing ensures that the deep learning model is robust and can handle different variations of input data.",
                            "explanation":  "Robustness requires separate evaluation"
                        },
                        {
                            "id":  "D",
                            "text":  "A/B testing helps in collecting comparative latency data to evaluate the performance of the deep learning model.",
                            "explanation":  "Latency is only one possible metric"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Controlled comparison on predefined metrics is the purpose.",
        "explanationVi":  "So sánh có kiểm soát theo chỉ số định trước là mục tiêu."
    },
    {
        "id":  "GENL-P06-047",
        "sourceId":  "GENL-P01-014",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Loss",
        "question":  "Which objective is commonly used to train an autoregressive language model?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "BLEU as the standard differentiable token loss",
                            "explanation":  "BLEU is primarily an evaluation metric."
                        },
                        {
                            "id":  "B",
                            "text":  "Mean absolute error on token IDs",
                            "explanation":  "Token IDs are categorical, not ordinal targets."
                        },
                        {
                            "id":  "C",
                            "text":  "Silhouette score",
                            "explanation":  "This evaluates clustering."
                        },
                        {
                            "id":  "D",
                            "text":  "Next-token cross-entropy loss",
                            "explanation":  "It penalizes low probability assigned to the observed next token."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It penalizes low probability assigned to the observed next token.",
        "explanationVi":  "Cross-entropy cho token tiếp theo phạt mô hình khi gán xác suất thấp cho token thực tế. BLEU là độ đo đánh giá, không phải hàm mất mát token khả vi tiêu chuẩn; MAE trên ID và Silhouette không phù hợp mục tiêu này."
    },
    {
        "id":  "GENL-P06-048",
        "sourceId":  "GENL-P02-006",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Pinned host memory",
        "question":  "A profiler shows substantial time spent transferring pageable host buffers to a discrete GPU. Which technique can improve suitable asynchronous host-to-device transfers?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the tokenizer vocabulary",
                            "explanation":  "Does not address transfer mechanics."
                        },
                        {
                            "id":  "B",
                            "text":  "Add more model layers",
                            "explanation":  "Increases computation rather than improving transfers."
                        },
                        {
                            "id":  "C",
                            "text":  "Use pinned host memory",
                            "explanation":  "Page-locked buffers can support efficient DMA and asynchronous copies."
                        },
                        {
                            "id":  "D",
                            "text":  "Increase sampling temperature",
                            "explanation":  "Affects generated token selection."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Page-locked buffers can support efficient DMA and asynchronous copies.",
        "explanationVi":  "Pinned memory khóa trang bộ nhớ host, hỗ trợ DMA và các phép sao chép bất đồng bộ hiệu quả khi đáp ứng điều kiện phần cứng/runtime. Tăng từ vựng, số tầng hay temperature không xử lý cơ chế truyền dữ liệu host-to-device."
    },
    {
        "id":  "GENL-P06-049",
        "sourceId":  "GENL-P01-028",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Dataset splits",
        "question":  "Which dataset should remain untouched during hyperparameter selection to provide a final unbiased evaluation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Combined training and validation set during selection",
                            "explanation":  "It is not independent of development."
                        },
                        {
                            "id":  "B",
                            "text":  "Training set",
                            "explanation":  "It fits model parameters."
                        },
                        {
                            "id":  "C",
                            "text":  "Held-out test set",
                            "explanation":  "It is reserved for final evaluation."
                        },
                        {
                            "id":  "D",
                            "text":  "Validation set",
                            "explanation":  "It guides model selection."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It is reserved for final evaluation.",
        "explanationVi":  "Tập test giữ riêng chỉ dùng cho đánh giá cuối sau khi chọn siêu tham số. Train dùng để học, validation dùng để lựa chọn; dùng test trong lựa chọn làm sai lệch ước lượng chất lượng cuối."
    },
    {
        "id":  "GENL-P06-050",
        "sourceId":  "GENL-P01-018",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "ONNX",
        "question":  "What is the primary benefit of exporting a supported model to ONNX? Select TWO answers.",
        "difficulty":  "fundamental",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Guaranteed identical speed on all devices",
                            "explanation":  "Runtime and hardware affect speed."
                        },
                        {
                            "id":  "B",
                            "text":  "It enables supported models to be consumed by compatible inference engines",
                            "explanation":  "Compatible engines can import the standardized graph."
                        },
                        {
                            "id":  "C",
                            "text":  "Guaranteed elimination of all numerical errors",
                            "explanation":  "Conversion needs validation."
                        },
                        {
                            "id":  "D",
                            "text":  "A portable model representation for compatible runtimes",
                            "explanation":  "ONNX supports interoperability across tools."
                        },
                        {
                            "id":  "E",
                            "text":  "Automatic collection of training labels",
                            "explanation":  "ONNX is a model format."
                        }
                    ],
        "correctAnswers":  [
                               "B",
                               "D"
                           ],
        "explanation":  "Compatible engines can import the standardized graph. ONNX supports interoperability across tools.",
        "explanationVi":  "ONNX biểu diễn mô hình theo đồ thị chuẩn, giúp runtime và engine tương thích nhập mô hình được hỗ trợ. Hai lợi ích là khả năng tương tác và tính di động; không bảo đảm cùng tốc độ trên mọi thiết bị, xóa mọi sai số số học hay tự thu thập nhãn."
    }
];

// Source: docs/exams/nca-genl-practice-07.json (composite of Practice Exams 01-04).
const PRACTICE_07_DATA = [
    {
        "id":  "GENL-P07-001",
        "sourceId":  "GENL-P01-019",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "TensorRT",
        "question":  "Which technique can TensorRT use to reduce inference overhead on supported NVIDIA GPUs?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Operator fusion",
                            "explanation":  "Combining compatible operations can reduce intermediate overhead."
                        },
                        {
                            "id":  "B",
                            "text":  "Human preference annotation",
                            "explanation":  "This is data collection."
                        },
                        {
                            "id":  "C",
                            "text":  "Randomly discarding training examples",
                            "explanation":  "This is not engine optimization."
                        },
                        {
                            "id":  "D",
                            "text":  "Increasing dropout during inference",
                            "explanation":  "Dropout is normally disabled for inference."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Combining compatible operations can reduce intermediate overhead.",
        "explanationVi":  "Operator fusion gộp các phép toán tương thích, giảm lưu tensor trung gian và chi phí thực thi. Gán nhãn sở thích và bỏ mẫu ngẫu nhiên liên quan dữ liệu/huấn luyện; tăng dropout khi suy luận không phải tối ưu này."
    },
    {
        "id":  "GENL-P07-002",
        "sourceId":  "GENL-P04-023",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Trustworthy AI",
        "topic":  "Input screening",
        "question":  "When building an LLM orchestration for chat functions how can you reduce time and compute for protecting against unsuitable inputs?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Using an embedding classifier",
                            "explanation":  "A lightweight classifier can screen before expensive generation"
                        },
                        {
                            "id":  "B",
                            "text":  "Using structured output to call tools",
                            "explanation":  "Tool schemas do not classify input safety"
                        },
                        {
                            "id":  "C",
                            "text":  "Using a well-refined text generation prompt",
                            "explanation":  "Generation prompts still invoke the model"
                        },
                        {
                            "id":  "D",
                            "text":  "Using chain-of-thought reasoning",
                            "explanation":  "Reasoning does not directly provide cheap screening"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "A lightweight classifier can screen before expensive generation.",
        "explanationVi":  "Classifier nhẹ lọc trước khi sinh tốn tài nguyên."
    },
    {
        "id":  "GENL-P07-003",
        "sourceId":  "GENL-P02-008",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Trustworthy AI",
        "topic":  "Confidential computing",
        "question":  "A company encrypts stored files and network traffic but also wants to protect sensitive inputs while an AI workload processes them. Which technology addresses this additional requirement?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Model pruning",
                            "explanation":  "Reduces model size or computation."
                        },
                        {
                            "id":  "B",
                            "text":  "Dynamic batching",
                            "explanation":  "Groups inference requests."
                        },
                        {
                            "id":  "C",
                            "text":  "Data augmentation",
                            "explanation":  "Creates training data variations."
                        },
                        {
                            "id":  "D",
                            "text":  "Confidential computing using a trusted execution environment",
                            "explanation":  "Protects data in use within an isolated execution environment under its threat model."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Protects data in use within an isolated execution environment under its threat model.",
        "explanationVi":  "Confidential computing dùng môi trường thực thi đáng tin cậy (TEE) để bảo vệ dữ liệu đang xử lý theo mô hình mối đe dọa xác định, bổ sung cho mã hóa khi lưu và truyền. Pruning giảm kích thước/tính toán; batching gom yêu cầu; augmentation tạo biến thể dữ liệu."
    },
    {
        "id":  "GENL-P07-004",
        "sourceId":  "GENL-P01-010",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Architecture",
        "question":  "Which architecture is most directly designed for autoregressive next-token generation?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "K-means model",
                            "explanation":  "It clusters vectors."
                        },
                        {
                            "id":  "B",
                            "text":  "Principal component analysis",
                            "explanation":  "It reduces dimensions."
                        },
                        {
                            "id":  "C",
                            "text":  "Decoder-only Transformer with causal self-attention",
                            "explanation":  "It predicts subsequent tokens using preceding context."
                        },
                        {
                            "id":  "D",
                            "text":  "Encoder-only Transformer with bidirectional attention",
                            "explanation":  "It is commonly used for representation tasks."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It predicts subsequent tokens using preceding context.",
        "explanationVi":  "Decoder-only Transformer với causal self-attention sinh token tiếp theo dựa trên các token trước. Encoder hai chiều phù hợp biểu diễn/đọc hiểu; K-means và PCA không phải kiến trúc sinh văn bản tự hồi quy."
    },
    {
        "id":  "GENL-P07-005",
        "sourceId":  "GENL-P04-012",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Software Development",
        "topic":  "LangChain",
        "question":  "What is the core function of LangChain within an LLM workflow?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To act as a replacement for traditional programming languages.",
                            "explanation":  "It is a software framework"
                        },
                        {
                            "id":  "B",
                            "text":  "To reduce the size of AI foundation models.",
                            "explanation":  "It is not compression"
                        },
                        {
                            "id":  "C",
                            "text":  "To orchestrate LLM components into complex workflows.",
                            "explanation":  "It connects models, tools and data"
                        },
                        {
                            "id":  "D",
                            "text":  "To directly manage the hardware resources used by LLMs.",
                            "explanation":  "It is not a hardware resource manager"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It connects models, tools and data.",
        "explanationVi":  "Kết nối model, tool và dữ liệu."
    },
    {
        "id":  "GENL-P07-006",
        "sourceId":  "GENL-P03-020",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Embedding visualization",
        "question":  "In what scenarios are clustering and visualization methods like t-SNE or UMAP most useful?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Dealing with and filling in missing data values"
                        },
                        {
                            "id":  "B",
                            "text":  "Conducting regression for numerical predictions"
                        },
                        {
                            "id":  "C",
                            "text":  "Lowering data dimensions and plotting clusters visually"
                        },
                        {
                            "id":  "D",
                            "text":  "Extracting and prioritizing key features"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "t-SNE and UMAP are dimensionality-reduction methods commonly used for visualization of high-dimensional embeddings. They do not directly assign cluster labels; apparent clusters need validation.",
        "explanationVi":  "t-SNE và UMAP là phương pháp giảm chiều thường dùng để trực quan hóa embedding nhiều chiều. Chúng không trực tiếp gán nhãn cụm; các cụm quan sát được cần được kiểm chứng."
    },
    {
        "id":  "GENL-P07-007",
        "sourceId":  "GENL-P04-008",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Transfer learning",
        "question":  "You\u0027re developing an app to classify animal images and need to train a neural model but labeled data is scarce. Which method can leverage pre-trained model knowledge to boost your new model\u0027s performance?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Dropout",
                            "explanation":  "Regularization does not transfer knowledge"
                        },
                        {
                            "id":  "B",
                            "text":  "Random initialization",
                            "explanation":  "Random initialization discards pretrained weights"
                        },
                        {
                            "id":  "C",
                            "text":  "Transfer learning",
                            "explanation":  "Transfer learning reuses learned representations"
                        },
                        {
                            "id":  "D",
                            "text":  "Early stopping",
                            "explanation":  "Early stopping controls overfitting"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Transfer learning reuses learned representations.",
        "explanationVi":  "Transfer learning tái sử dụng biểu diễn đã học."
    },
    {
        "id":  "GENL-P07-008",
        "sourceId":  "GENL-P03-005",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Trustworthy AI",
        "topic":  "Hallucinations",
        "question":  "What does the term \u0027hallucinations\u0027 refer to in the outputs of large language models?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Generating images from text prompts"
                        },
                        {
                            "id":  "B",
                            "text":  "Outputs that mimic input data closely"
                        },
                        {
                            "id":  "C",
                            "text":  "Responses with grammatical errors"
                        },
                        {
                            "id":  "D",
                            "text":  "Plausible-sounding but factually wrong results"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Hallucination refers to fabricated, factually incorrect or unsupported output. It need not be grammatically correct and can also occur in multimodal systems.",
        "explanationVi":  "Hallucination là đầu ra bịa đặt, sai sự thật hoặc không được bằng chứng hỗ trợ. Đầu ra không nhất thiết đúng ngữ pháp; hiện tượng này cũng có thể xảy ra trong hệ thống đa phương thức."
    },
    {
        "id":  "GENL-P07-009",
        "sourceId":  "GENL-P04-017",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Emotion classification",
        "question":  "Which pretrained Transformer architecture is suitable for bidirectional contextual representations with a classification head for text emotion classification?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Autoencoder for input reconstruction.",
                            "explanation":  "Reconstruction is not the specified classification architecture"
                        },
                        {
                            "id":  "B",
                            "text":  "Siamese model for pairwise similarity.",
                            "explanation":  "Pairwise similarity is not the stated goal"
                        },
                        {
                            "id":  "C",
                            "text":  "Encoder-only Transformer.",
                            "explanation":  "An encoder provides bidirectional contextual features"
                        },
                        {
                            "id":  "D",
                            "text":  "SVM with TF-IDF features.",
                            "explanation":  "SVM can classify but is not a contextual Transformer encoder"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "An encoder provides bidirectional contextual features.",
        "explanationVi":  "Encoder tạo đặc trưng ngữ cảnh hai chiều."
    },
    {
        "id":  "GENL-P07-010",
        "sourceId":  "GENL-P04-025",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "NER",
        "question":  "What is the main objective of the NLP method known as Named Entity Recognition (NER)?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To generate natural language responses.",
                            "explanation":  "Text generation is different"
                        },
                        {
                            "id":  "B",
                            "text":  "To identify and classify entity spans in text.",
                            "explanation":  "NER finds entity spans and types"
                        },
                        {
                            "id":  "C",
                            "text":  "To analyze sentiment and emotions in text.",
                            "explanation":  "Sentiment classifies opinions or emotions"
                        },
                        {
                            "id":  "D",
                            "text":  "To perform language translation.",
                            "explanation":  "Translation converts languages"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "NER finds entity spans and types.",
        "explanationVi":  "NER tìm đoạn thực thể và loại thực thể."
    },
    {
        "id":  "GENL-P07-011",
        "sourceId":  "GENL-P01-021",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "NIM",
        "question":  "A developer wants a packaged NVIDIA inference microservice for a supported LLM rather than building the serving stack from scratch. Which offering is most relevant?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy",
                            "explanation":  "It is an NLP library."
                        },
                        {
                            "id":  "B",
                            "text":  "cuGraph",
                            "explanation":  "It provides graph analytics."
                        },
                        {
                            "id":  "C",
                            "text":  "NVIDIA NIM",
                            "explanation":  "It packages supported models for inference deployment."
                        },
                        {
                            "id":  "D",
                            "text":  "cuDF",
                            "explanation":  "It processes tabular data."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It packages supported models for inference deployment.",
        "explanationVi":  "NVIDIA NIM đóng gói mô hình được hỗ trợ cùng ngăn xếp suy luận để triển khai dịch vụ. spaCy, cuGraph và cuDF lần lượt phục vụ NLP, phân tích đồ thị và xử lý bảng."
    },
    {
        "id":  "GENL-P07-012",
        "sourceId":  "GENL-P03-021",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Exploratory data analysis",
        "question":  "Why is performing EDA on the dataset crucial when adapting an LLM to a particular task?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To identify data patterns and irregularities"
                        },
                        {
                            "id":  "B",
                            "text":  "To choose the right learning rate"
                        },
                        {
                            "id":  "C",
                            "text":  "To estimate fine-tuning compute needs"
                        },
                        {
                            "id":  "D",
                            "text":  "To set the ideal layer count"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "EDA reveals class imbalance, missing values, duplicates, noise and distribution patterns. These findings inform data preparation and experimental design rather than directly determine model hyperparameters.",
        "explanationVi":  "EDA phát hiện mất cân bằng lớp, dữ liệu thiếu, trùng lặp, nhiễu và mẫu phân phối. Kết quả hỗ trợ chuẩn bị dữ liệu và thiết kế thí nghiệm thay vì trực tiếp quyết định siêu tham số."
    },
    {
        "id":  "GENL-P07-013",
        "sourceId":  "GENL-P01-012",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Prompt design",
        "question":  "A model must generate a response using four specified JSON fields. Which prompt change is most useful?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the training batch size",
                            "explanation":  "This is unrelated to inference-time prompting."
                        },
                        {
                            "id":  "B",
                            "text":  "Remove field names from instructions",
                            "explanation":  "This removes needed constraints."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase temperature to maximum",
                            "explanation":  "This may increase variability."
                        },
                        {
                            "id":  "D",
                            "text":  "Specify the schema and show a valid output example",
                            "explanation":  "Clear constraints and demonstrations guide formatting."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Clear constraints and demonstrations guide formatting.",
        "explanationVi":  "Schema với bốn trường cụ thể và ví dụ JSON hợp lệ giúp mô hình hiểu định dạng mong muốn. Tăng batch size không sửa prompt; bỏ tên trường hoặc tăng temperature làm giảm khả năng tuân thủ. Khi triển khai vẫn cần kiểm tra schema."
    },
    {
        "id":  "GENL-P07-014",
        "sourceId":  "GENL-P01-049",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Trustworthy AI",
        "topic":  "Hallucinations",
        "question":  "Which practice helps users verify factual claims produced by a RAG assistant?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase randomness to maximize factuality",
                            "explanation":  "Randomness does not ensure factual accuracy."
                        },
                        {
                            "id":  "B",
                            "text":  "Provide source references and abstain when supporting evidence is insufficient",
                            "explanation":  "Traceable evidence and uncertainty improve verifiability."
                        },
                        {
                            "id":  "C",
                            "text":  "Always answer confidently",
                            "explanation":  "Confidence does not establish correctness."
                        },
                        {
                            "id":  "D",
                            "text":  "Hide all retrieved sources",
                            "explanation":  "This reduces transparency."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Traceable evidence and uncertainty improve verifiability.",
        "explanationVi":  "Dẫn nguồn và từ chối kết luận khi thiếu bằng chứng giúp người dùng kiểm chứng phát biểu. Tăng ngẫu nhiên, luôn trả lời tự tin hay giấu nguồn đều không tăng khả năng xác minh."
    },
    {
        "id":  "GENL-P07-015",
        "sourceId":  "GENL-P01-015",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Retrieval",
        "question":  "A RAG system retrieves the correct source passage, but the answer ignores it. Which component should be investigated first?",
        "difficulty":  "advanced",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Generation prompt and grounding behavior",
                            "explanation":  "Retrieval succeeded; the generator may not use its evidence."
                        },
                        {
                            "id":  "B",
                            "text":  "Replace the embedding model immediately",
                            "explanation":  "The correct passage was already found."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase embedding dimensionality only",
                            "explanation":  "It does not directly address evidence use."
                        },
                        {
                            "id":  "D",
                            "text":  "Delete the vector index",
                            "explanation":  "This would remove retrieval capability."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Retrieval succeeded; the generator may not use its evidence.",
        "explanationVi":  "Retriever đã tìm đúng nguồn, nên cần kiểm tra prompt sinh và khả năng bám sát bằng chứng của generator. Đổi embedding, tăng số chiều hoặc xóa chỉ mục không trực tiếp giải quyết việc bỏ qua nguồn đã truy xuất."
    },
    {
        "id":  "GENL-P07-016",
        "sourceId":  "GENL-P02-003",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Hugging Face Transformers",
        "question":  "A developer wants to load a pretrained Transformer, tokenize a dataset, and fine-tune the model using a Python library. Which library is designed for these tasks?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Pandas",
                            "explanation":  "Pandas provides tabular data manipulation."
                        },
                        {
                            "id":  "B",
                            "text":  "Hugging Face Transformers",
                            "explanation":  "Provides pretrained models, tokenizers and training utilities."
                        },
                        {
                            "id":  "C",
                            "text":  "cuGraph",
                            "explanation":  "cuGraph provides graph analytics."
                        },
                        {
                            "id":  "D",
                            "text":  "TensorRT",
                            "explanation":  "TensorRT is an inference optimization SDK."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Provides pretrained models, tokenizers and training utilities.",
        "explanationVi":  "Hugging Face Transformers cung cấp mô hình pretrained, tokenizer và tiện ích huấn luyện/fine-tuning. Pandas xử lý bảng; cuGraph phân tích đồ thị; TensorRT tập trung tối ưu suy luận."
    },
    {
        "id":  "GENL-P07-017",
        "sourceId":  "GENL-P01-050",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Trustworthy AI",
        "topic":  "Guardrails",
        "question":  "What is the appropriate role of guardrails in an LLM application?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Eliminate the need to monitor failures",
                            "explanation":  "Monitoring remains necessary."
                        },
                        {
                            "id":  "B",
                            "text":  "Guarantee every response is safe",
                            "explanation":  "No guardrail guarantees perfect safety."
                        },
                        {
                            "id":  "C",
                            "text":  "Replace backend authorization",
                            "explanation":  "Authorization must be enforced independently."
                        },
                        {
                            "id":  "D",
                            "text":  "Apply defined input/output policies as one layer of a broader safety system",
                            "explanation":  "Guardrails reduce risk but need evaluation and complementary controls."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Guardrails reduce risk but need evaluation and complementary controls.",
        "explanationVi":  "Guardrails áp dụng chính sách đầu vào/đầu ra như một lớp trong hệ thống an toàn rộng hơn. Chúng giảm rủi ro nhưng không bảo đảm mọi phản hồi an toàn, không thay thế phân quyền backend và vẫn cần đánh giá, giám sát."
    },
    {
        "id":  "GENL-P07-018",
        "sourceId":  "GENL-P01-026",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "Batching",
        "question":  "What is a common trade-off when increasing inference batch size?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "GPU memory use always decreases",
                            "explanation":  "Larger batches can require more memory."
                        },
                        {
                            "id":  "B",
                            "text":  "Model accuracy necessarily doubles",
                            "explanation":  "Batch size does not guarantee accuracy changes."
                        },
                        {
                            "id":  "C",
                            "text":  "Throughput and latency always improve together",
                            "explanation":  "The metrics can trade off."
                        },
                        {
                            "id":  "D",
                            "text":  "Higher throughput may come with increased waiting time or memory usage",
                            "explanation":  "Batching can improve utilization but has latency and memory costs."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Batching can improve utilization but has latency and memory costs.",
        "explanationVi":  "Batch lớn có thể tăng hiệu suất sử dụng GPU và thông lượng nhưng tăng thời gian chờ gom lô hoặc bộ nhớ. Không có bảo đảm bộ nhớ giảm, độ chính xác tăng gấp đôi hay thông lượng và độ trễ luôn cùng cải thiện."
    },
    {
        "id":  "GENL-P07-019",
        "sourceId":  "GENL-P01-009",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Cross-validation",
        "question":  "Why is k-fold cross-validation useful when comparing models on a limited labeled dataset?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "It evaluates models across multiple train-validation partitions",
                            "explanation":  "This reduces dependence on a single split."
                        },
                        {
                            "id":  "B",
                            "text":  "It removes the need for training",
                            "explanation":  "Each fold requires fitting a model."
                        },
                        {
                            "id":  "C",
                            "text":  "It guarantees zero overfitting",
                            "explanation":  "No validation method guarantees this."
                        },
                        {
                            "id":  "D",
                            "text":  "It makes the final test set part of every training fold",
                            "explanation":  "A held-out test set should remain separate."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "This reduces dependence on a single split.",
        "explanationVi":  "K-fold đánh giá qua nhiều cách chia train/validation, giảm phụ thuộc vào một lần chia. Mỗi fold vẫn phải huấn luyện, không đảm bảo hết overfitting, và tập test cuối cùng phải được giữ riêng."
    },
    {
        "id":  "GENL-P07-020",
        "sourceId":  "GENL-P04-009",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Experimentation",
        "topic":  "BLEU and ROUGE",
        "question":  "What sets BLEU scores apart from ROUGE scores in assessing natural language processing models?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "BLEU scores determine the fluency of text generation, while ROUGE scores rate the uniqueness of generated text.",
                            "explanation":  "Neither directly measures these properties"
                        },
                        {
                            "id":  "B",
                            "text":  "BLEU scores analyze syntactic structures, while ROUGE scores evaluate semantic accuracy.",
                            "explanation":  "Both primarily use lexical overlap"
                        },
                        {
                            "id":  "C",
                            "text":  "BLEU scores evaluate the \u0027precision\u0027 of translations, while ROUGE scores focus on the \u0027recall\u0027 of summarized text.",
                            "explanation":  "BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented"
                        },
                        {
                            "id":  "D",
                            "text":  "BLEU scores measure model efficiency, whereas ROUGE scores assess computational complexity.",
                            "explanation":  "Neither measures compute efficiency"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented.",
        "explanationVi":  "BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall."
    },
    {
        "id":  "GENL-P07-021",
        "sourceId":  "GENL-P01-030",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Early stopping",
        "question":  "Which procedure can help mitigate overfitting during fine-tuning?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use test data for every checkpoint decision",
                            "explanation":  "This compromises independent evaluation."
                        },
                        {
                            "id":  "B",
                            "text":  "Stop based on a monitored validation metric",
                            "explanation":  "Early stopping limits training beyond the best validation point."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove validation monitoring",
                            "explanation":  "This removes evidence of generalization."
                        },
                        {
                            "id":  "D",
                            "text":  "Select the checkpoint with lowest training loss only",
                            "explanation":  "This may favor overfitting."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Early stopping limits training beyond the best validation point.",
        "explanationVi":  "Early stopping dựa trên chỉ số validation giúp dừng ở thời điểm tổng quát hóa tốt. Chọn theo training loss thấp nhất hoặc bỏ giám sát dễ học quá mức; dùng test cho mọi quyết định checkpoint gây rò rỉ thông tin đánh giá."
    },
    {
        "id":  "GENL-P07-022",
        "sourceId":  "GENL-P01-045",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Correlation",
        "question":  "An analysis finds a positive correlation between prompt length and latency. Which conclusion is justified?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The relationship must hold in every deployment",
                            "explanation":  "Generalization requires additional evidence."
                        },
                        {
                            "id":  "B",
                            "text":  "Longer prompts tend to be associated with higher latency in this sample",
                            "explanation":  "Correlation describes association, not proof of causation."
                        },
                        {
                            "id":  "C",
                            "text":  "Latency must cause prompts to become longer",
                            "explanation":  "Direction of causality is not established."
                        },
                        {
                            "id":  "D",
                            "text":  "Prompt length is the sole cause of latency",
                            "explanation":  "Other factors may contribute."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Correlation describes association, not proof of causation.",
        "explanationVi":  "Tương quan dương cho phép nói prompt dài hơn thường đi cùng độ trễ cao hơn trong mẫu này. Nó không chứng minh prompt là nguyên nhân duy nhất, chiều nhân quả ngược hay quy luật đúng trong mọi triển khai."
    },
    {
        "id":  "GENL-P07-023",
        "sourceId":  "GENL-P01-002",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Clustering",
        "question":  "A retailer wants to discover customer groups without predefined segment labels. Which technique is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Supervised classification",
                            "explanation":  "It requires predefined classes."
                        },
                        {
                            "id":  "B",
                            "text":  "Linear regression",
                            "explanation":  "It predicts continuous targets."
                        },
                        {
                            "id":  "C",
                            "text":  "K-means clustering",
                            "explanation":  "It groups observations by similarity without labels."
                        },
                        {
                            "id":  "D",
                            "text":  "Logistic regression",
                            "explanation":  "It learns from labeled targets."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "It groups observations by similarity without labels.",
        "explanationVi":  "K-means nhóm các khách hàng tương đồng mà không cần nhãn có sẵn. Phân loại có giám sát và Logistic Regression cần nhãn; Linear Regression dự đoán giá trị liên tục."
    },
    {
        "id":  "GENL-P07-024",
        "sourceId":  "GENL-P04-021",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Experimentation",
        "topic":  "Hyperparameter tuning",
        "question":  "What is the goal of hyperparameter tuning?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To achieve the fastest training time possible.",
                            "explanation":  "Speed may be one objective but not the only one"
                        },
                        {
                            "id":  "B",
                            "text":  "To find the most performant model settings for a task.",
                            "explanation":  "Select settings using validation or cross-validation"
                        },
                        {
                            "id":  "C",
                            "text":  "To generate more features.",
                            "explanation":  "Feature generation is separate"
                        },
                        {
                            "id":  "D",
                            "text":  "To implement dropout.",
                            "explanation":  "Dropout is one possible hyperparameter"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Select settings using validation or cross-validation.",
        "explanationVi":  "Chọn cấu hình bằng validation hoặc cross-validation."
    },
    {
        "id":  "GENL-P07-025",
        "sourceId":  "GENL-P01-017",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "NVIDIA cuML",
        "question":  "A developer wants to accelerate a compatible scikit-learn-style clustering workload on an NVIDIA GPU. Which library is most relevant?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "cuDF",
                            "explanation":  "It primarily manipulates tabular data."
                        },
                        {
                            "id":  "B",
                            "text":  "Triton Inference Server",
                            "explanation":  "It serves models."
                        },
                        {
                            "id":  "C",
                            "text":  "ONNX",
                            "explanation":  "It represents models for exchange."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "It provides GPU-accelerated ML algorithms."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "It provides GPU-accelerated ML algorithms.",
        "explanationVi":  "cuML cung cấp các thuật toán ML tăng tốc GPU, gồm các tác vụ phân cụm tương thích. cuDF xử lý bảng, Triton phục vụ suy luận, ONNX là định dạng trao đổi mô hình."
    },
    {
        "id":  "GENL-P07-026",
        "sourceId":  "GENL-P01-038",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Reproducibility",
        "question":  "Which practice most directly improves reproducibility of model-comparison experiments?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Keep only the best score",
                            "explanation":  "This loses experimental context."
                        },
                        {
                            "id":  "B",
                            "text":  "Record dataset versions, configuration, seeds and model checkpoints",
                            "explanation":  "These preserve key experimental conditions."
                        },
                        {
                            "id":  "C",
                            "text":  "Overwrite all previous checkpoints",
                            "explanation":  "This removes comparison artifacts."
                        },
                        {
                            "id":  "D",
                            "text":  "Change random seeds without recording them",
                            "explanation":  "This prevents tracing variability."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "These preserve key experimental conditions.",
        "explanationVi":  "Ghi phiên bản dữ liệu, cấu hình, seed và checkpoint giúp tái lập điều kiện so sánh. Chỉ giữ điểm cao nhất, ghi đè checkpoint hay đổi seed không ghi lại làm mất thông tin thực nghiệm."
    },
    {
        "id":  "GENL-P07-027",
        "sourceId":  "GENL-P01-035",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Human evaluation",
        "question":  "Which evaluation is most appropriate for assessing whether generated summaries preserve meaning and remain coherent?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "GPU temperature only",
                            "explanation":  "This measures hardware state."
                        },
                        {
                            "id":  "B",
                            "text":  "Training epoch count",
                            "explanation":  "This is a training configuration."
                        },
                        {
                            "id":  "C",
                            "text":  "Exact character count alone",
                            "explanation":  "Length does not establish quality."
                        },
                        {
                            "id":  "D",
                            "text":  "Human review using a predefined rubric",
                            "explanation":  "Reviewers can judge semantic fidelity and coherence."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Reviewers can judge semantic fidelity and coherence.",
        "explanationVi":  "Người đánh giá dùng rubric định trước có thể xem xét độ trung thành ngữ nghĩa và tính mạch lạc của bản tóm tắt. Nhiệt độ GPU, số epoch hay số ký tự riêng lẻ không phản ánh đầy đủ các tiêu chí này."
    },
    {
        "id":  "GENL-P07-028",
        "sourceId":  "GENL-P01-033",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "A/B testing",
        "question":  "Two chatbot versions are evaluated on live traffic. Which design reduces time-related confounding?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Run one version this month and the other next month",
                            "explanation":  "Temporal changes can bias comparison."
                        },
                        {
                            "id":  "B",
                            "text":  "Compare only the best responses from each variant",
                            "explanation":  "Selective sampling biases results."
                        },
                        {
                            "id":  "C",
                            "text":  "Randomly assign eligible users to concurrent variants",
                            "explanation":  "Concurrent random assignment supports fair comparison."
                        },
                        {
                            "id":  "D",
                            "text":  "Give the new version only to expert users",
                            "explanation":  "User differences confound results."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Concurrent random assignment supports fair comparison.",
        "explanationVi":  "Phân người dùng đủ điều kiện ngẫu nhiên vào các phiên bản chạy đồng thời giúp giảm nhiễu do thời gian và khác biệt nhóm. Chạy hai tháng khác nhau, chỉ chọn câu trả lời tốt hoặc chỉ cấp bản mới cho chuyên gia đều làm so sánh lệch."
    },
    {
        "id":  "GENL-P07-029",
        "sourceId":  "GENL-P02-024",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Experimentation",
        "topic":  "Retrieval precision",
        "question":  "A retriever returns ten passages, of which only two are relevant. Which metric directly measures the fraction of relevant retrieved passages?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Perplexity",
                            "explanation":  "Perplexity evaluates token prediction likelihood."
                        },
                        {
                            "id":  "B",
                            "text":  "Time to first token",
                            "explanation":  "TTFT measures response timing."
                        },
                        {
                            "id":  "C",
                            "text":  "Recall@10",
                            "explanation":  "Recall measures coverage of relevant items, not their fraction among retrieved items."
                        },
                        {
                            "id":  "D",
                            "text":  "Precision@10",
                            "explanation":  "Precision is relevant retrieved items divided by retrieved items."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Precision is relevant retrieved items divided by retrieved items.",
        "explanationVi":  "Precision@10 = số đoạn liên quan trong 10 đoạn truy xuất / 10 = 2 / 10 = 0,20. Recall@10 đo mức bao phủ so với toàn bộ đoạn liên quan, không phải tỷ lệ trong kết quả trả về; perplexity đo dự đoán token, TTFT đo thời gian phản hồi."
    },
    {
        "id":  "GENL-P07-030",
        "sourceId":  "GENL-P01-044",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Precision",
        "question":  "A detector flags 100 responses, of which 80 truly violate policy. What is its precision?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "0.20",
                            "explanation":  "This is the false discovery proportion here."
                        },
                        {
                            "id":  "B",
                            "text":  "0.80",
                            "explanation":  "Precision is true positives divided by predicted positives."
                        },
                        {
                            "id":  "C",
                            "text":  "Recall cannot be computed, so precision cannot either",
                            "explanation":  "Precision is computable from the provided counts."
                        },
                        {
                            "id":  "D",
                            "text":  "1.25",
                            "explanation":  "This reverses the ratio."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Precision is true positives divided by predicted positives.",
        "explanationVi":  "Precision = TP / (TP + FP) = 80 / 100 = 0,80. Đây là tỷ lệ vi phạm thật trong các phản hồi bị gắn cờ; không cần biết recall để tính precision khi đã có các số này."
    },
    {
        "id":  "GENL-P07-031",
        "sourceId":  "GENL-P04-015",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Data augmentation",
        "question":  "What is the main goal of using different image transformation methods (like flipping, rotation, zooming) on a dataset?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To artificially expand the dataset\u0027s size and improve the model\u0027s ability to generalize.",
                            "explanation":  "Label-preserving augmentation increases diversity"
                        },
                        {
                            "id":  "B",
                            "text":  "To reduce the computational resources required for training deep learning models.",
                            "explanation":  "Compute can increase"
                        },
                        {
                            "id":  "C",
                            "text":  "To simplify the model\u0027s architecture, making it easier to interpret the results.",
                            "explanation":  "Architecture is unchanged"
                        },
                        {
                            "id":  "D",
                            "text":  "To ensure perfect alignment and uniformity across all images in the dataset.",
                            "explanation":  "Augmentation deliberately introduces variation"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Label-preserving augmentation increases diversity.",
        "explanationVi":  "Augmentation giữ đúng nhãn làm tăng đa dạng."
    },
    {
        "id":  "GENL-P07-032",
        "sourceId":  "GENL-P02-004",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Triton dynamic batching",
        "question":  "A stateless inference service receives independent requests at irregular intervals. Which Triton capability combines compatible requests to improve GPU utilization?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Gradient accumulation",
                            "explanation":  "Accumulates gradients during training."
                        },
                        {
                            "id":  "B",
                            "text":  "Weight pruning",
                            "explanation":  "Removes model parameters or structures."
                        },
                        {
                            "id":  "C",
                            "text":  "Prompt tuning",
                            "explanation":  "Learns prompt representations."
                        },
                        {
                            "id":  "D",
                            "text":  "Dynamic batching",
                            "explanation":  "Forms batches from queued compatible inference requests."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Forms batches from queued compatible inference requests.",
        "explanationVi":  "Dynamic batching gom các yêu cầu suy luận tương thích đang chờ thành batch để cải thiện mức sử dụng GPU. Gradient accumulation tích lũy gradient khi huấn luyện; pruning loại bớt tham số/cấu trúc; prompt tuning học biểu diễn prompt."
    },
    {
        "id":  "GENL-P07-033",
        "sourceId":  "GENL-P04-014",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Experimentation",
        "topic":  "Fine-tuning evaluation",
        "question":  "For fine-tuning an LLM for text classification, which metric is commonly used to assess predictive quality?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Accuracy on a validation set",
                            "explanation":  "Accuracy measures classification quality, subject to class balance"
                        },
                        {
                            "id":  "B",
                            "text":  "Model size",
                            "explanation":  "Size measures resource footprint"
                        },
                        {
                            "id":  "C",
                            "text":  "Number of layers",
                            "explanation":  "Layer count describes architecture"
                        },
                        {
                            "id":  "D",
                            "text":  "Training duration",
                            "explanation":  "Duration measures training cost"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Accuracy measures classification quality, subject to class balance.",
        "explanationVi":  "Accuracy đo chất lượng phân loại, cần xét cân bằng lớp."
    },
    {
        "id":  "GENL-P07-034",
        "sourceId":  "GENL-P02-025",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Experimentation",
        "topic":  "Inference benchmarking",
        "question":  "A team enables dynamic batching and observes higher requests per second but worse p95 latency. What is the best next step?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Tune batch size and queue delay against the latency target",
                            "explanation":  "Benchmarking the trade-off helps meet the service objective."
                        },
                        {
                            "id":  "B",
                            "text":  "Declare the change successful based only on throughput",
                            "explanation":  "This ignores latency requirements."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase the queue delay without measuring again",
                            "explanation":  "Further delay may violate the target."
                        },
                        {
                            "id":  "D",
                            "text":  "Retrain the model to reduce classification loss",
                            "explanation":  "Training loss does not directly address queue delay."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Benchmarking the trade-off helps meet the service objective.",
        "explanationVi":  "Cần benchmark và điều chỉnh batch size cùng queue delay theo mục tiêu độ trễ, cân bằng thông lượng với p95. Chỉ nhìn requests/second bỏ qua yêu cầu phản hồi; tăng thời gian chờ mà không đo lại có thể làm xấu hơn; giảm training loss không trực tiếp xử lý hàng đợi."
    },
    {
        "id":  "GENL-P07-035",
        "sourceId":  "GENL-P01-041",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "Missing values",
        "question":  "A numerical feature has missing values. To avoid leaking validation information, how should median imputation be performed?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use validation labels to choose replacements",
                            "explanation":  "This leaks target information."
                        },
                        {
                            "id":  "B",
                            "text":  "Fit the median on all data before splitting",
                            "explanation":  "This uses validation information."
                        },
                        {
                            "id":  "C",
                            "text":  "Fit the median on training data and apply it to validation data",
                            "explanation":  "Preprocessing statistics must be learned without validation leakage."
                        },
                        {
                            "id":  "D",
                            "text":  "Replace missing values with test set statistics",
                            "explanation":  "This compromises test independence."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Preprocessing statistics must be learned without validation leakage.",
        "explanationVi":  "Tính median trên tập train rồi dùng giá trị đó điền cho validation. Tính trên toàn bộ dữ liệu trước khi chia hoặc dùng thống kê/nhãn validation, test sẽ làm rò rỉ thông tin vào tiền xử lý."
    },
    {
        "id":  "GENL-P07-036",
        "sourceId":  "GENL-P02-007",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "CPU–GPU transfer bottleneck",
        "question":  "Two GPUs have different compute performance but use the same effective host-device link bandwidth. A workload is limited by host-to-device copies. Which two changes directly target this bottleneck? (Select two.)",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the training epoch count",
                            "explanation":  "Adds training passes."
                        },
                        {
                            "id":  "B",
                            "text":  "Upgrade compute cores alone while keeping the same link",
                            "explanation":  "Compute capacity alone does not increase transfer bandwidth."
                        },
                        {
                            "id":  "C",
                            "text":  "Increase the number of generated tokens",
                            "explanation":  "Adds generation work."
                        },
                        {
                            "id":  "D",
                            "text":  "Keep reusable intermediate tensors resident on the GPU",
                            "explanation":  "Avoids redundant transfers."
                        },
                        {
                            "id":  "E",
                            "text":  "Use a faster supported host-device interconnect",
                            "explanation":  "Can increase available transfer bandwidth."
                        }
                    ],
        "correctAnswers":  [
                               "D",
                               "E"
                           ],
        "explanation":  "Avoids redundant transfers. Can increase available transfer bandwidth.",
        "explanationVi":  "Giữ tensor có thể tái sử dụng trên GPU tránh truyền lặp; dùng kết nối host-device nhanh hơn được hỗ trợ có thể tăng băng thông truyền. Chỉ nâng năng lực tính toán khi đường truyền không đổi không khắc phục trực tiếp nút thắt này; tăng epoch hay token chỉ thêm công việc."
    },
    {
        "id":  "GENL-P07-037",
        "sourceId":  "GENL-P03-025",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Layer normalization",
        "question":  "What makes layer normalization vital in Transformer-based architectures?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Improving generalization to unseen data"
                        },
                        {
                            "id":  "B",
                            "text":  "Reducing model size for storage"
                        },
                        {
                            "id":  "C",
                            "text":  "Stabilizing training by normalizing feature inputs"
                        },
                        {
                            "id":  "D",
                            "text":  "Adding sequence position details"
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Layer normalization normalizes activations across feature dimensions for each example/token in typical Transformers, improving training stability. It does not encode token position or guarantee elimination of gradient problems.",
        "explanationVi":  "Layer Normalization chuẩn hóa activation theo chiều đặc trưng của mỗi mẫu/token trong Transformer điển hình, giúp huấn luyện ổn định. Nó không mã hóa vị trí token hay bảo đảm loại bỏ mọi vấn đề gradient."
    },
    {
        "id":  "GENL-P07-038",
        "sourceId":  "GENL-P04-004",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Diffusion",
        "question":  "What is the key distinction between forward diffusion and reverse diffusion in diffusion models for Generative AI?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Forward diffusion focuses on generating a sample from a given noise vector, while reverse diffusion reverses the process by estimating the latent space representation of a given sample.",
                            "explanation":  "The directions are reversed"
                        },
                        {
                            "id":  "B",
                            "text":  "Forward diffusion uses feed-forward networks, while reverse diffusion uses recurrent networks.",
                            "explanation":  "Architecture type does not define diffusion direction"
                        },
                        {
                            "id":  "C",
                            "text":  "Forward diffusion uses bottom-up processing, while reverse diffusion uses top-down processing to generate samples from noise vectors.",
                            "explanation":  "These processing labels do not define diffusion"
                        },
                        {
                            "id":  "D",
                            "text":  "Forward diffusion focuses on progressively injecting noise into data, while reverse diffusion focuses on generating new samples from the given noise vectors.",
                            "explanation":  "Forward corrupts data and reverse learns denoising"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Forward corrupts data and reverse learns denoising.",
        "explanationVi":  "Forward làm nhiễu dữ liệu, reverse học khử nhiễu."
    },
    {
        "id":  "GENL-P07-039",
        "sourceId":  "GENL-P01-001",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Supervised learning",
        "question":  "A team trains a model using customer messages paired with manually assigned intent labels. Which learning paradigm is being used?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Reinforcement learning",
                            "explanation":  "Learning is driven by rewards from interactions."
                        },
                        {
                            "id":  "B",
                            "text":  "Unsupervised learning",
                            "explanation":  "No target labels are required."
                        },
                        {
                            "id":  "C",
                            "text":  "Self-supervised learning",
                            "explanation":  "Targets are derived from the data itself."
                        },
                        {
                            "id":  "D",
                            "text":  "Supervised learning",
                            "explanation":  "The target labels guide training."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "The target labels guide training.",
        "explanationVi":  "Đây là học có giám sát vì mỗi tin nhắn có nhãn ý định do con người gán. Học tăng cường dùng phần thưởng; học không giám sát tìm cấu trúc không cần nhãn; học tự giám sát tạo mục tiêu từ chính dữ liệu."
    },
    {
        "id":  "GENL-P07-040",
        "sourceId":  "GENL-P02-023",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "cuML",
        "question":  "After preprocessing a dataset on a GPU, a data scientist wants to run GPU-accelerated K-means clustering. Which library is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "NeMo Guardrails",
                            "explanation":  "Controls application behavior."
                        },
                        {
                            "id":  "B",
                            "text":  "NGC Catalog",
                            "explanation":  "Distributes software artifacts."
                        },
                        {
                            "id":  "C",
                            "text":  "cuDF",
                            "explanation":  "Prepares tabular data but is not the clustering library."
                        },
                        {
                            "id":  "D",
                            "text":  "cuML",
                            "explanation":  "Provides GPU-accelerated classical ML including clustering."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Provides GPU-accelerated classical ML including clustering.",
        "explanationVi":  "cuML cung cấp thuật toán ML cổ điển trên GPU, trong đó có K-means. cuDF chuẩn bị dữ liệu bảng nhưng không phải thư viện phân cụm; NeMo Guardrails kiểm soát hành vi, NGC Catalog phân phối phần mềm."
    },
    {
        "id":  "GENL-P07-041",
        "sourceId":  "GENL-P02-022",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Memory pooling",
        "question":  "A GPU preprocessing pipeline repeatedly allocates and frees temporary device buffers. Which technique most directly reduces allocation overhead?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use a larger language model",
                            "explanation":  "Increases resource demand."
                        },
                        {
                            "id":  "B",
                            "text":  "Convert all arrays into Python strings",
                            "explanation":  "Adds conversion overhead."
                        },
                        {
                            "id":  "C",
                            "text":  "Reuse allocations through a device memory pool",
                            "explanation":  "Reuses allocated memory and reduces allocation overhead."
                        },
                        {
                            "id":  "D",
                            "text":  "Increase the CPU clock rate",
                            "explanation":  "Does not directly eliminate device allocations."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Reuses allocated memory and reduces allocation overhead.",
        "explanationVi":  "Memory pool tái sử dụng vùng nhớ device đã cấp phát, giảm số lần cấp phát/giải phóng tốn kém. Mô hình lớn hơn hay chuyển mảng thành chuỗi làm thêm việc; tăng xung CPU không trực tiếp loại bỏ các phép cấp phát device."
    },
    {
        "id":  "GENL-P07-042",
        "sourceId":  "GENL-P01-025",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "Monitoring",
        "question":  "Which metrics best reveal whether an LLM service is meeting interactive performance requirements?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Training dataset size only",
                            "explanation":  "It does not measure live service behavior."
                        },
                        {
                            "id":  "B",
                            "text":  "Number of source code files",
                            "explanation":  "It does not measure user experience."
                        },
                        {
                            "id":  "C",
                            "text":  "Time to first token, request latency and error rate",
                            "explanation":  "These capture responsiveness and reliability."
                        },
                        {
                            "id":  "D",
                            "text":  "Vocabulary size only",
                            "explanation":  "It does not measure response performance."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "These capture responsiveness and reliability.",
        "explanationVi":  "Time to first token, độ trễ yêu cầu và tỷ lệ lỗi phản ánh khả năng phản hồi và độ tin cậy của dịch vụ. Số mẫu huấn luyện, số file mã nguồn hay kích thước từ vựng không trực tiếp đo trải nghiệm tương tác."
    },
    {
        "id":  "GENL-P07-043",
        "sourceId":  "GENL-P02-017",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Software Development",
        "topic":  "Container reproducibility",
        "question":  "A training workflow works on one GPU server but fails on another because Python dependencies differ. Which action best improves environment consistency?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Remove GPU drivers from both hosts",
                            "explanation":  "GPU workloads still need compatible drivers."
                        },
                        {
                            "id":  "B",
                            "text":  "Increase batch size on the second server",
                            "explanation":  "Does not resolve dependency mismatches."
                        },
                        {
                            "id":  "C",
                            "text":  "Pin the container image version or digest and verify host compatibility",
                            "explanation":  "A pinned image fixes packaged dependencies; host compatibility remains necessary."
                        },
                        {
                            "id":  "D",
                            "text":  "Use the same floating latest tag without recording versions",
                            "explanation":  "The tag can change over time."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "A pinned image fixes packaged dependencies; host compatibility remains necessary.",
        "explanationVi":  "Cố định phiên bản hoặc digest của image giúp giữ nhất quán các dependency đóng gói; vẫn cần kiểm tra driver và khả năng tương thích host. Tag latest có thể thay đổi; tăng batch size hay xóa driver không giải quyết đúng lệch môi trường."
    },
    {
        "id":  "GENL-P07-044",
        "sourceId":  "GENL-P04-018",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Vanishing gradient",
        "question":  "In neural networks what does the vanishing gradient problem describe?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The problem of overfitting in neural networks where the model performs well on the training data but poorly on new unseen data.",
                            "explanation":  "Overfitting is a generalization issue"
                        },
                        {
                            "id":  "B",
                            "text":  "The issue of gradients becoming too large during backpropagation, leading to unstable training.",
                            "explanation":  "This is exploding gradient"
                        },
                        {
                            "id":  "C",
                            "text":  "The problem of underfitting in neural networks, where the model fails to capture the underlying patterns in the data.",
                            "explanation":  "Underfitting is a fit-quality issue"
                        },
                        {
                            "id":  "D",
                            "text":  "The issue of gradients becoming too small during backpropagation",
                            "explanation":  "Tiny gradients hinder weight updates"
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Tiny gradients hinder weight updates.",
        "explanationVi":  "Gradient quá nhỏ cản trở cập nhật trọng số."
    },
    {
        "id":  "GENL-P07-045",
        "sourceId":  "GENL-P04-007",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Experimentation",
        "topic":  "Stratified cross-validation",
        "question":  "For assessing a fine-tuned LLM on a text classification task which experimental method provides reliable performance estimates with imbalanced datasets?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Single hold-out validation with a fixed test set.",
                            "explanation":  "A single split may be sensitive to sampling"
                        },
                        {
                            "id":  "B",
                            "text":  "Stratified k-fold cross-validation.",
                            "explanation":  "Stratification approximately preserves class ratios"
                        },
                        {
                            "id":  "C",
                            "text":  "Bootstrapping with random sampling.",
                            "explanation":  "Bootstrap estimates uncertainty and can be stratified"
                        },
                        {
                            "id":  "D",
                            "text":  "Grid search for hyperparameter tuning.",
                            "explanation":  "Grid search selects settings rather than independently evaluating them"
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Stratification approximately preserves class ratios.",
        "explanationVi":  "Stratification giữ gần đúng tỷ lệ lớp."
    },
    {
        "id":  "GENL-P07-046",
        "sourceId":  "GENL-P03-011",
        "sourceExam":  3,
        "sourceFile":  "nca-genl-practice-03.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Sigmoid",
        "question":  "Which option represents an activation function commonly applied in neural networks?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Sigmoid function"
                        },
                        {
                            "id":  "B",
                            "text":  "K-means clustering function"
                        },
                        {
                            "id":  "C",
                            "text":  "Mean Squared Error function"
                        },
                        {
                            "id":  "D",
                            "text":  "Diffusion function"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Sigmoid is a nonlinear activation mapping finite real inputs to values between zero and one. MSE is a loss; K-means is a clustering algorithm.",
        "explanationVi":  "Sigmoid là hàm kích hoạt phi tuyến ánh xạ đầu vào thực hữu hạn vào khoảng giữa 0 và 1. MSE là hàm loss; K-means là thuật toán phân cụm."
    },
    {
        "id":  "GENL-P07-047",
        "sourceId":  "GENL-P02-016",
        "sourceExam":  2,
        "sourceFile":  "nca-genl-practice-02.json",
        "domain":  "Data Analysis and Visualization",
        "topic":  "XGBoost",
        "question":  "A team wants to train gradient-boosted decision trees using supported GPU acceleration. Which tool is most appropriate?",
        "difficulty":  "fundamental",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "cuGraph",
                            "explanation":  "Focuses on graph analytics."
                        },
                        {
                            "id":  "B",
                            "text":  "TensorRT",
                            "explanation":  "Optimizes neural network inference."
                        },
                        {
                            "id":  "C",
                            "text":  "A text tokenizer",
                            "explanation":  "Splits text into tokens."
                        },
                        {
                            "id":  "D",
                            "text":  "XGBoost",
                            "explanation":  "Supports gradient-boosted trees with GPU acceleration."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Supports gradient-boosted trees with GPU acceleration.",
        "explanationVi":  "XGBoost hỗ trợ gradient-boosted decision trees với khả năng tăng tốc GPU trên cấu hình được hỗ trợ. cuGraph tập trung đồ thị; TensorRT tối ưu suy luận mạng nơ-ron; tokenizer chỉ tách văn bản thành token."
    },
    {
        "id":  "GENL-P07-048",
        "sourceId":  "GENL-P01-037",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Experimentation",
        "topic":  "Quantization evaluation",
        "question":  "A team converts an LLM to a lower-precision representation. Which evaluation is needed before deployment? Select TWO answers.",
        "difficulty":  "advanced",
        "type":  "multiple",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compare quality, latency and memory under representative workloads",
                            "explanation":  "Quantization can change both quality and resource use."
                        },
                        {
                            "id":  "B",
                            "text":  "Check file size only",
                            "explanation":  "Size alone does not establish quality or speed."
                        },
                        {
                            "id":  "C",
                            "text":  "Assume accuracy is identical",
                            "explanation":  "Reduced precision may affect outputs."
                        },
                        {
                            "id":  "D",
                            "text":  "Use the same prompts and decoding settings when comparing quality",
                            "explanation":  "Controlled comparisons isolate precision effects."
                        },
                        {
                            "id":  "E",
                            "text":  "Compare different tasks for each precision",
                            "explanation":  "Different workloads confound comparison."
                        }
                    ],
        "correctAnswers":  [
                               "A",
                               "D"
                           ],
        "explanation":  "Quantization can change both quality and resource use. Controlled comparisons isolate precision effects.",
        "explanationVi":  "Cần đánh giá chất lượng, độ trễ và bộ nhớ trên tải đại diện, đồng thời giữ cùng prompt và cấu hình giải mã khi so chất lượng. Lượng tử hóa có thể ảnh hưởng chất lượng lẫn tài nguyên; chỉ xem kích thước file hoặc đổi tác vụ giữa hai bản không đủ."
    },
    {
        "id":  "GENL-P07-049",
        "sourceId":  "GENL-P01-023",
        "sourceExam":  1,
        "sourceFile":  "nca-genl-practice-01.json",
        "domain":  "Software Development",
        "topic":  "Vector databases",
        "question":  "What should a vector database store to support semantic document retrieval with source attribution?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Only raw GPU utilization measurements",
                            "explanation":  "These are operational metrics."
                        },
                        {
                            "id":  "B",
                            "text":  "Only the generator vocabulary",
                            "explanation":  "Vocabulary is not the document index."
                        },
                        {
                            "id":  "C",
                            "text":  "Embeddings linked to document text or source metadata",
                            "explanation":  "Vector search locates relevant records and metadata identifies sources."
                        },
                        {
                            "id":  "D",
                            "text":  "Only model training loss values",
                            "explanation":  "Loss does not identify document content."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Vector search locates relevant records and metadata identifies sources.",
        "explanationVi":  "Cần liên kết embedding với nội dung tài liệu hoặc metadata nguồn: vector giúp tìm bản ghi liên quan, metadata giúp dẫn nguồn. Chỉ lưu mức sử dụng GPU, từ vựng hay training loss không đáp ứng truy xuất có nguồn."
    },
    {
        "id":  "GENL-P07-050",
        "sourceId":  "GENL-P04-010",
        "sourceExam":  4,
        "sourceFile":  "nca-genl-practice-04.json",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Zero-shot learning",
        "question":  "For an NLP application, which strategy best enables zero-shot classification into classes without task-specific training examples?",
        "difficulty":  "intermediate",
        "type":  "single",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use a pre-trained language model with semantic embeddings.",
                            "explanation":  "Use label descriptions with similarity, NLI or prompting"
                        },
                        {
                            "id":  "B",
                            "text":  "Use rule-based systems to manually define the characteristics of each category.",
                            "explanation":  "Rules are not learned zero-shot generalization"
                        },
                        {
                            "id":  "C",
                            "text":  "Train the new model from scratch for each new category encountered.",
                            "explanation":  "Retraining defeats zero-shot adaptation"
                        },
                        {
                            "id":  "D",
                            "text":  "Use a large labeled dataset for each possible category.",
                            "explanation":  "Task-specific labeled examples contradict zero-shot evaluation"
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Use label descriptions with similarity, NLI or prompting.",
        "explanationVi":  "Kết hợp mô tả nhãn với similarity, NLI hoặc prompting."
    }
];

// Source: docs/exams/nca-genl-practice-08.json (adapted from user-supplied video transcript).
const PRACTICE_08_DATA = [
    {
        "id":  "GENL-P08-001",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Overfitting",
        "objective":  "1.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate trains a ticket-priority classifier. It scores 97% accuracy on the training data but 71% on the validation data. What is the MOST likely explanation?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The validation set is too large, so random noise pulls its accuracy below the true value of the model.",
                            "textVi":  "Tập xác thực quá lớn nên nhiễu ngẫu nhiên kéo accuracy xuống thấp hơn giá trị thực của mô hình."
                        },
                        {
                            "id":  "B",
                            "text":  "The model is overfitting: it memorized the training tickets instead of learning patterns that generalize.",
                            "textVi":  "Mô hình bị quá khớp (overfitting): ghi nhớ ticket huấn luyện thay vì học các quy luật có khả năng khái quát."
                        },
                        {
                            "id":  "C",
                            "text":  "The learning rate is too low, so the model has not yet reached its best accuracy on the validation tickets.",
                            "textVi":  "Learning rate quá thấp nên mô hình chưa đạt accuracy tốt nhất trên ticket xác thực."
                        },
                        {
                            "id":  "D",
                            "text":  "The model is underfitting: it is too simple to capture the patterns in either the training or validation set.",
                            "textVi":  "Mô hình bị thiếu khớp (underfitting): quá đơn giản để nắm bắt quy luật trong cả tập huấn luyện lẫn tập xác thực."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "A large training/validation gap suggests overfitting when splits are representative and evaluation is correct. Underfitting usually performs poorly on both sets; distribution shift or split errors should also be checked in practice.",
        "explanationVi":  "Khoảng cách lớn giữa accuracy train (97%) và validation (71%) gợi ý overfitting, nếu hai tập đại diện cùng phân phối và không có lỗi chia dữ liệu. Underfitting thường cho kết quả kém trên cả hai tập; learning rate thấp không tự giải thích khoảng cách này.",
        "sourceQuestion":  1,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=103s",
        "questionVi":  "Một kỹ sư huấn luyện bộ phân loại mức ưu tiên của phiếu hỗ trợ (ticket). Mô hình đạt accuracy 97% trên tập huấn luyện nhưng chỉ 71% trên tập xác thực. Nguyên nhân nào có khả năng cao nhất?"
    },
    {
        "id":  "GENL-P08-002",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Stratified cross-validation",
        "objective":  "1.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support team has 1,800 labelled, independent tickets drawn from a similar distribution, without customer-group or temporal constraints. It wants to compare two candidate classifiers before a final held-out test. Which approach should the associate use?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Split off 50 tickets as a test set and choose the model that scores higher on those 50 tickets.",
                            "textVi":  "Tách 50 ticket làm tập kiểm tra và chọn mô hình đạt điểm cao hơn trên 50 ticket đó."
                        },
                        {
                            "id":  "B",
                            "text":  "Train each model once on all 1,800 tickets and compare their accuracy on those same tickets.",
                            "textVi":  "Huấn luyện mỗi mô hình một lần trên toàn bộ 1.800 ticket và so accuracy ngay trên các ticket đó."
                        },
                        {
                            "id":  "C",
                            "text":  "Use stratified K fold cross-validation and compare the average score of each model across folds.",
                            "textVi":  "Dùng kiểm định chéo K-fold phân tầng (stratified K-fold) và so sánh điểm trung bình của mỗi mô hình qua các fold."
                        },
                        {
                            "id":  "D",
                            "text":  "Pick the model with more parameters, because larger models generalize better on small datasets.",
                            "textVi":  "Chọn mô hình có nhiều tham số hơn vì mô hình lớn khái quát tốt hơn trên tập dữ liệu nhỏ."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Stratified K-fold compares validation scores across folds while preserving class proportions. Fit preprocessing only within each training fold; grouped or temporal data needs an appropriate alternative split. Keep a separate final test set.",
        "explanationVi":  "Stratified K-fold giữ tỷ lệ lớp và so sánh điểm trung bình trên nhiều fold. Giả định các ticket độc lập; cùng khách hàng/hội thoại cần chia theo nhóm, dữ liệu thời gian cần cách chia phù hợp. Chỉ fit tiền xử lý trên training fold; giữ test riêng cho đánh giá cuối.",
        "sourceQuestion":  2,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=191s",
        "questionVi":  "Một nhóm hỗ trợ có 1.800 ticket đã gán nhãn, độc lập và được lấy từ phân phối tương tự nhau, không có ràng buộc chia theo nhóm khách hàng hoặc thời gian. Nhóm muốn so sánh hai bộ phân loại trước khi đánh giá cuối trên tập kiểm tra giữ riêng. Nên dùng cách nào?"
    },
    {
        "id":  "GENL-P08-003",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Named entity recognition",
        "objective":  "1.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team wants to pull product names, company names and dates out of incoming support emails before routing them. Which Python capability fits this task BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy named entity recognition, which labels spans of text as organizations, products and dates.",
                            "textVi":  "Nhận diện thực thể có tên (NER) của spaCy, gán nhãn các đoạn văn bản là tổ chức, sản phẩm và ngày tháng."
                        },
                        {
                            "id":  "B",
                            "text":  "NumPy linear algebra routines, which find the entities by computing matrix products on the email text.",
                            "textVi":  "Các phép đại số tuyến tính của NumPy, tìm thực thể bằng cách tính tích ma trận trên văn bản email."
                        },
                        {
                            "id":  "C",
                            "text":  "Keras image augmentation layers, which expand the email dataset before the entities are extracted.",
                            "textVi":  "Các lớp tăng cường dữ liệu ảnh của Keras, mở rộng tập email trước khi trích xuất thực thể."
                        },
                        {
                            "id":  "D",
                            "text":  "scikit-learn K means clustering, which groups emails by topic and returns each entity in the cluster.",
                            "textVi":  "Phân cụm K-means của scikit-learn, nhóm email theo chủ đề và trả về từng thực thể trong cụm."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "NER labels typed text spans. Select or customize a spaCy pipeline with suitable entity labels; not every pretrained pipeline reliably recognizes products. Numerical arrays, image augmentation and document clustering do not directly label entities.",
        "explanationVi":  "NER gán loại cho từng đoạn văn bản, phù hợp trích xuất tổ chức, sản phẩm và ngày tháng. Cần chọn pipeline/ngôn ngữ hỗ trợ nhãn tương ứng hoặc huấn luyện thêm; không phải mọi model spaCy đều nhận diện tốt PRODUCT. NumPy, image augmentation và K-means không trực tiếp thực hiện NER.",
        "sourceQuestion":  3,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=280s",
        "questionVi":  "Một nhóm muốn trích xuất tên sản phẩm, tên công ty và ngày tháng từ email hỗ trợ đến trước khi định tuyến. Khả năng xử lý nào trong Python phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-004",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Text classification baseline",
        "objective":  "1.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Before building an LLM solution, a senior engineer asks for a quick, traditional baseline that classifies tickets into 12 categories. Which approach is MOST appropriate?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Write a prompt for a chat model and use the reply wording as the ticket category without evaluation.",
                            "textVi":  "Viết prompt cho mô hình chat và dùng nội dung phản hồi làm danh mục ticket mà không đánh giá."
                        },
                        {
                            "id":  "B",
                            "text":  "Pretrain a new transformer language model from scratch on the full archive of past support tickets.",
                            "textVi":  "Tiền huấn luyện một mô hình ngôn ngữ Transformer mới từ đầu trên toàn bộ kho ticket hỗ trợ cũ."
                        },
                        {
                            "id":  "C",
                            "text":  "Fine-tune a 70-billion-parameter LLM with full-weight updates on the labelled support tickets.",
                            "textVi":  "Tinh chỉnh toàn bộ trọng số của LLM 70 tỷ tham số trên các ticket hỗ trợ đã gán nhãn."
                        },
                        {
                            "id":  "D",
                            "text":  "Build a scikit-learn pipeline with TF-IDF features and a logistic regression classifier on the tickets.",
                            "textVi":  "Xây dựng Pipeline trong scikit-learn với đặc trưng TF-IDF và bộ phân loại hồi quy logistic cho ticket."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "TF-IDF with logistic regression is a fast, measurable traditional baseline. Split first and fit TF-IDF only on training data. Pretraining or full 70B fine-tuning is excessive for this requirement.",
        "explanationVi":  "TF-IDF kết hợp logistic regression trong scikit-learn Pipeline là baseline phân loại văn bản nhanh, dễ đo. Chia dữ liệu trước và chỉ fit TF-IDF trên train. Pretraining hoặc full fine-tuning 70B tốn tài nguyên hơn nhiều; prompt chưa đánh giá không tạo baseline đáng tin cậy.",
        "sourceQuestion":  4,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=366s",
        "questionVi":  "Trước khi xây dựng giải pháp LLM, kỹ sư cấp cao yêu cầu một baseline truyền thống, triển khai nhanh để phân loại ticket vào 12 danh mục. Cách nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-005",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Transformer self-attention",
        "objective":  "1.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A colleague asks why transformers replaced recurrent networks for processing long support conversations. Which explanation is MOST accurate?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Transformers read tokens one at a time, which keeps a perfect memory of every earlier sentence.",
                            "textVi":  "Transformer đọc từng token một, nhờ đó ghi nhớ hoàn hảo mọi câu trước đó."
                        },
                        {
                            "id":  "B",
                            "text":  "Attention cost stays constant as the conversation grows, so transformers have no length limits.",
                            "textVi":  "Chi phí attention không đổi khi hội thoại dài thêm nên Transformer không có giới hạn độ dài."
                        },
                        {
                            "id":  "C",
                            "text":  "Self-attention directly links token positions and permits parallel processing of input positions during training and prefill.",
                            "textVi":  "Self-attention liên kết trực tiếp các vị trí token và cho phép xử lý song song các vị trí đầu vào khi huấn luyện và prefill."
                        },
                        {
                            "id":  "D",
                            "text":  "Transformers need no training data, because attention weights are fixed rules set by engineers.",
                            "textVi":  "Transformer không cần dữ liệu huấn luyện vì trọng số attention là các quy tắc cố định do kỹ sư đặt ra."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Self-attention directly links positions and parallelizes input processing during training and prefill. Autoregressive decoding remains sequential across generated tokens. Standard dense attention has quadratic pairwise cost in sequence length.",
        "explanationVi":  "Self-attention liên kết trực tiếp các vị trí và cho phép xử lý song song token đầu vào khi huấn luyện/prefill. Decode tự hồi quy vẫn sinh lần lượt. Dense attention chuẩn có chi phí theo cặp token O(n²), không có context vô hạn; trọng số được học từ dữ liệu.",
        "sourceQuestion":  5,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=454s",
        "questionVi":  "Một đồng nghiệp hỏi vì sao Transformer thay thế mạng hồi tiếp trong xử lý hội thoại hỗ trợ dài. Giải thích nào chính xác nhất?"
    },
    {
        "id":  "GENL-P08-006",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Encoder-only classification",
        "objective":  "1.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team needs a model that labels each sentence of a ticket as complaint, question or praise and does not need to generate text. Which architecture family is the BEST fit?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A decoder-only model such as G P T, because causal attention gives the best sentence labels.",
                            "textVi":  "Mô hình chỉ có decoder như GPT vì causal attention cho nhãn câu tốt nhất."
                        },
                        {
                            "id":  "B",
                            "text":  "A diffusion model, because denoising steps let it pick the most likely label for each sentence.",
                            "textVi":  "Mô hình diffusion vì các bước khử nhiễu giúp chọn nhãn có khả năng cao nhất cho từng câu."
                        },
                        {
                            "id":  "C",
                            "text":  "An encoder to decoder model trained from scratch, because labelling needs a separate decoder stack.",
                            "textVi":  "Mô hình encoder–decoder huấn luyện từ đầu vì gán nhãn cần một khối decoder riêng."
                        },
                        {
                            "id":  "D",
                            "text":  "An encoder-only model such as BERT, with a classification head fine-tuned on labelled sentences.",
                            "textVi":  "Mô hình chỉ có encoder như BERT, với đầu phân loại được tinh chỉnh trên các câu đã gán nhãn."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "An encoder-only model with a classification head is a direct fit for bidirectional sentence representations and labels. Decoder-only models can also classify, but generation is unnecessary here. Classification does not require a decoder stack.",
        "explanationVi":  "Encoder-only như BERT dùng ngữ cảnh hai chiều để tạo biểu diễn, rồi classification head dự đoán nhãn. Decoder-only cũng có thể phân loại, nhưng không phải lựa chọn trực tiếp nhất trong các phương án khi chỉ cần nhãn; không cần huấn luyện encoder-decoder từ đầu.",
        "sourceQuestion":  6,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=539s",
        "questionVi":  "Một nhóm cần mô hình gán nhãn từng câu trong ticket là phàn nàn, câu hỏi hoặc lời khen, không cần sinh văn bản. Họ kiến trúc nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-007",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Decoding stability",
        "objective":  "1.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support chatbot varies its wording on repeated policy questions. With the model, prompt and serving setup held fixed, which decoding change most directly reduces sampling variability?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Lower the temperature, or use greedy decoding, for the policy-question requests.",
                            "textVi":  "Giảm temperature hoặc dùng giải mã tham lam (greedy decoding) cho các yêu cầu hỏi về chính sách."
                        },
                        {
                            "id":  "B",
                            "text":  "Increase top-p to 1.0 so that every token in the vocabulary can always be sampled.",
                            "textVi":  "Tăng top-p lên 1,0 để mọi token trong từ vựng luôn có thể được lấy mẫu."
                        },
                        {
                            "id":  "C",
                            "text":  "Raise the temperature to 1.5 so the model explores more answers before it decides.",
                            "textVi":  "Tăng temperature lên 1,5 để mô hình khám phá nhiều câu trả lời hơn trước khi quyết định."
                        },
                        {
                            "id":  "D",
                            "text":  "Raise the maximum number of new tokens so the model has room for a stable answer.",
                            "textVi":  "Tăng số token mới tối đa để mô hình có đủ chỗ tạo câu trả lời ổn định."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Lower sampling temperature or greedy decoding reduces sampling variation. Greedy chooses the most likely next token, but backend and numerical differences can still affect reproducibility. Output length does not directly control randomness.",
        "explanationVi":  "Giảm temperature khi sampling hoặc dùng greedy decoding giúp giảm biến thiên. Greedy chọn token xác suất cao nhất tại mỗi bước; không bảo đảm giống hệt trên mọi phần cứng, backend hay lịch batching. Top-p và temperature cao không giúp ổn định; giới hạn output chỉ kiểm soát độ dài.",
        "sourceQuestion":  7,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=623s",
        "questionVi":  "Một chatbot hỗ trợ thay đổi cách diễn đạt khi được hỏi lặp lại cùng câu hỏi về chính sách. Giữ cố định mô hình, prompt và cấu hình phục vụ, thay đổi giải mã nào trực tiếp giảm biến thiên do lấy mẫu nhất?"
    },
    {
        "id":  "GENL-P08-008",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Embedding compatibility",
        "objective":  "1.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team embeds 200,000 help articles with embedding model A. It proposes embedding user questions with model B, which was not jointly trained or aligned with A. What is the main problem?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Questions must be embedded with a chat model, so neither embedding model is suitable for them.",
                            "textVi":  "Câu hỏi phải được nhúng bằng mô hình chat nên cả hai mô hình embedding đều không phù hợp."
                        },
                        {
                            "id":  "B",
                            "text":  "Model B vectors live in a different space, so questions and articles would not be comparable.",
                            "textVi":  "Vector của B nằm trong không gian khác nên không thể so sánh có ý nghĩa giữa câu hỏi và bài viết."
                        },
                        {
                            "id":  "C",
                            "text":  "Model B will be slower at search time, because a newer model always produces larger vectors.",
                            "textVi":  "B sẽ tìm kiếm chậm hơn vì mô hình mới hơn luôn tạo vector lớn hơn."
                        },
                        {
                            "id":  "D",
                            "text":  "Benchmarks never reflect retrieval quality, so model A will always outperform the newer model.",
                            "textVi":  "Benchmark không bao giờ phản ánh chất lượng truy xuất nên A sẽ luôn tốt hơn mô hình mới."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Unaligned embedding models generally produce incompatible vector spaces, even at equal dimension. Use a compatible query/document encoder pair or migrate the corpus and query encoder together; jointly trained dual encoders are an exception to a same-model rule.",
        "explanationVi":  "Nếu A và B không được thiết kế cùng không gian truy xuất, query từ B không thể so sánh có ý nghĩa với corpus từ A, dù số chiều bằng nhau. Thường cần nhúng lại corpus khi đổi model; một số dual-encoder dùng hai encoder khác nhau nhưng được huấn luyện tương thích.",
        "sourceQuestion":  8,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=702s",
        "questionVi":  "Một nhóm nhúng 200.000 bài hướng dẫn bằng mô hình embedding A. Nhóm đề xuất nhúng câu hỏi người dùng bằng mô hình B, vốn không được huấn luyện chung hoặc căn chỉnh với A. Vấn đề chính là gì?"
    },
    {
        "id":  "GENL-P08-009",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Embedding input limits",
        "objective":  "1.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate is choosing an embedding model for retrieval over long troubleshooting guides. Which factor should be checked FIRST to avoid silently losing content?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The model\u0027s chat template, because embedding models format documents as chat messages.",
                            "textVi":  "Chat template của mô hình vì mô hình embedding định dạng tài liệu thành tin nhắn chat."
                        },
                        {
                            "id":  "B",
                            "text":  "The model\u0027s temperature setting, because high values make the embeddings less accurate.",
                            "textVi":  "Thiết lập temperature vì giá trị cao làm embedding kém chính xác."
                        },
                        {
                            "id":  "C",
                            "text":  "The number of attention heads, because more heads always mean better retrieval accuracy.",
                            "textVi":  "Số attention head vì nhiều head hơn luôn đồng nghĩa truy xuất chính xác hơn."
                        },
                        {
                            "id":  "D",
                            "text":  "The maximum input length and the pipeline behavior when it is exceeded, since content may be truncated or the request rejected.",
                            "textVi":  "Độ dài đầu vào tối đa và cách pipeline xử lý khi vượt giới hạn, vì nội dung có thể bị cắt ngắn hoặc yêu cầu bị từ chối."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Check the input token limit and truncation/error behavior. Chunk text to fit the embedding pipeline; not every service silently truncates. Some embedding models also require task-specific templates or prefixes.",
        "explanationVi":  "Kiểm tra giới hạn token và hành vi khi vượt giới hạn: pipeline có thể cắt ngắn hoặc báo lỗi. Chia chunk theo tokenizer/giới hạn của model; không mặc định mọi dịch vụ đều âm thầm truncate. Temperature là tham số sinh, số attention head không bảo đảm chất lượng retrieval.",
        "sourceQuestion":  9,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=787s",
        "questionVi":  "Một kỹ sư chọn mô hình embedding để truy xuất các hướng dẫn khắc phục sự cố dài. Cần kiểm tra yếu tố nào trước tiên để tránh mất nội dung mà không nhận ra?"
    },
    {
        "id":  "GENL-P08-010",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Structured prompting",
        "objective":  "1.5",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A chatbot must return every ticket summary as JSON with the keys issue, product and urgency, but it often adds extra prose. Which prompt change is MOST likely to fix this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Raise the temperature so the model is less likely to repeat the prose it usually adds.",
                            "textVi":  "Tăng temperature để mô hình ít lặp lại phần văn bản thừa mà nó thường thêm."
                        },
                        {
                            "id":  "B",
                            "text":  "Remove the system prompt so that the model has fewer instructions that could conflict.",
                            "textVi":  "Bỏ system prompt để giảm số chỉ dẫn có thể mâu thuẫn nhau."
                        },
                        {
                            "id":  "C",
                            "text":  "State the exact JSON format and add one or two examples of correct output in the prompt.",
                            "textVi":  "Chỉ rõ định dạng JSON chính xác và thêm một hoặc hai ví dụ đầu ra đúng vào prompt."
                        },
                        {
                            "id":  "D",
                            "text":  "Ask the model to be more creative so it finds better ways to express the ticket summary.",
                            "textVi":  "Yêu cầu mô hình sáng tạo hơn để tìm cách diễn đạt bản tóm tắt ticket tốt hơn."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Explicit JSON structure and examples are the best prompt changes among these choices. They improve compliance without guaranteeing validity; production systems should use supported schema constraints and parse/validate the result.",
        "explanationVi":  "Trong phạm vi thay đổi prompt, mô tả schema và thêm few-shot examples giúp giảm văn bản thừa. Không bảo đảm JSON hợp lệ: triển khai nên dùng structured output/schema nếu endpoint hỗ trợ, parse và validate kết quả. Tăng sáng tạo hoặc bỏ hướng dẫn không giải quyết định dạng.",
        "sourceQuestion":  10,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=863s",
        "questionVi":  "Một chatbot phải trả mọi bản tóm tắt ticket dưới dạng JSON với các khóa issue, product và urgency, nhưng thường thêm văn bản ngoài JSON. Thay đổi prompt nào có khả năng khắc phục cao nhất?"
    },
    {
        "id":  "GENL-P08-011",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Multi-step prompting",
        "objective":  "1.5",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support assistant answers refund questions that need several calculation steps, and it often skips a step. Which prompting technique is MOST likely to improve accuracy?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use a structured, step-by-step calculation prompt and request a concise, checkable calculation summary with the answer.",
                            "textVi":  "Dùng prompt tính toán có cấu trúc theo từng bước và yêu cầu kèm bản tóm tắt phép tính ngắn gọn, có thể kiểm tra, cùng đáp án."
                        },
                        {
                            "id":  "B",
                            "text":  "Prompting the model to answer in one word so it cannot make arithmetic mistakes.",
                            "textVi":  "Yêu cầu mô hình trả lời bằng một từ để không thể mắc lỗi số học."
                        },
                        {
                            "id":  "C",
                            "text":  "Removing all examples so that the model relies only on what it learned in pretraining.",
                            "textVi":  "Bỏ mọi ví dụ để mô hình chỉ dựa vào kiến thức đã học khi tiền huấn luyện."
                        },
                        {
                            "id":  "D",
                            "text":  "Zero-shot prompting with a shorter instruction so the model has less text to process.",
                            "textVi":  "Dùng prompt zero-shot với chỉ dẫn ngắn hơn để mô hình xử lý ít văn bản hơn."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "A structured calculation prompt can help avoid skipped steps, with a concise calculation summary that can be checked. The effect depends on the model; use calculator/code verification for important arithmetic. A full visible reasoning trace is not required.",
        "explanationVi":  "Hướng dẫn giải theo từng bước có thể hỗ trợ phép tính nhiều bước, nhưng hiệu quả phụ thuộc model. Chỉ cần trả kết quả cùng các bước tính ngắn có thể kiểm tra; dùng calculator/code xác minh số học quan trọng. Không cần công khai toàn bộ suy luận nội bộ và prompting không bảo đảm tính đúng.",
        "sourceQuestion":  11,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=942s",
        "questionVi":  "Một trợ lý hỗ trợ trả lời câu hỏi hoàn tiền cần tính toán nhiều bước nhưng thường bỏ sót bước. Kỹ thuật prompting nào có khả năng cải thiện độ chính xác cao nhất?"
    },
    {
        "id":  "GENL-P08-012",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "RAG and changing knowledge",
        "objective":  "1.6",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A company wants its support chatbot to answer from product manuals that change every week, with citations. Which approach fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Pretraining a new model on the manuals so it can quote them without any retrieval step.",
                            "textVi":  "Tiền huấn luyện mô hình mới trên tài liệu để mô hình trích dẫn mà không cần truy xuất."
                        },
                        {
                            "id":  "B",
                            "text":  "Retrieval-augmented generation that retrieves relevant manual chunks and cites them.",
                            "textVi":  "Dùng sinh tăng cường truy xuất (RAG) để lấy các đoạn tài liệu liên quan và dẫn nguồn chúng."
                        },
                        {
                            "id":  "C",
                            "text":  "Full fine-tuning of the LLM on the manuals every week so the facts live in its weights.",
                            "textVi":  "Tinh chỉnh toàn bộ LLM trên tài liệu mỗi tuần để lưu kiến thức trong trọng số."
                        },
                        {
                            "id":  "D",
                            "text":  "A longer system prompt that tells the model to remember the latest manuals each week.",
                            "textVi":  "Dùng system prompt dài hơn yêu cầu mô hình ghi nhớ tài liệu mới nhất mỗi tuần."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "RAG retrieves current manuals and retains source metadata for citations. It requires index freshness and checks that passages support the answer. Fine-tuning alone does not reliably provide up-to-date, traceable facts.",
        "explanationVi":  "RAG truy xuất tài liệu hiện hành và lưu metadata dẫn nguồn, phù hợp manual đổi hàng tuần. Cần cập nhật index và kiểm tra nguồn thực sự hỗ trợ câu trả lời; RAG không tự bảo đảm đúng. Fine-tuning chủ yếu điều chỉnh hành vi, không thay kho tri thức cập nhật có thể truy vết.",
        "sourceQuestion":  12,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1017s",
        "questionVi":  "Một công ty muốn chatbot hỗ trợ trả lời dựa trên tài liệu sản phẩm thay đổi hằng tuần, kèm dẫn nguồn. Cách nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-013",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Structure-aware chunking",
        "objective":  "1.6",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "When preparing manuals for a RAG index, an associate notices that answers are often cut off mid-procedure because steps are split across chunks. Which change is MOST appropriate?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use a higher LLM temperature so the model fills in the steps that were cut off.",
                            "textVi":  "Tăng temperature của LLM để mô hình tự điền các bước bị cắt."
                        },
                        {
                            "id":  "B",
                            "text":  "Remove all headings from the manuals so that chunks contain only procedure text.",
                            "textVi":  "Bỏ mọi heading để chunk chỉ chứa văn bản quy trình."
                        },
                        {
                            "id":  "C",
                            "text":  "Chunk along section boundaries and add some overlap between neighbouring chunks.",
                            "textVi":  "Chia chunk theo ranh giới mục và thêm một phần nội dung chồng lấn giữa các chunk liền kề."
                        },
                        {
                            "id":  "D",
                            "text":  "Embed each word separately so that no step can ever be split between two chunks.",
                            "textVi":  "Nhúng riêng từng từ để không bước nào có thể bị chia giữa hai chunk."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Section-aware chunking and moderate overlap reduce boundary losses, but require evaluation against chunk size, duplication and retrieval quality. They do not guarantee every procedure stays intact; higher temperature cannot recover missing evidence reliably.",
        "explanationVi":  "Chunk theo cấu trúc và overlap vừa phải giúp giữ các bước ở ranh giới. Cần kiểm tra trên câu hỏi thực tế vì overlap tăng dữ liệu lặp và không bảo đảm giữ trọn mọi quy trình. Bỏ heading làm mất cấu trúc; tăng temperature dễ khiến model đoán thêm.",
        "sourceQuestion":  13,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1093s",
        "questionVi":  "Khi chuẩn bị tài liệu cho chỉ mục RAG, một kỹ sư nhận thấy câu trả lời thường thiếu phần cuối của quy trình vì các bước bị chia sang nhiều chunk. Thay đổi nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-014",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Map-reduce summarization",
        "objective":  "1.6",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support team wants a summarizer for chat transcripts that are longer than the model\u0027s context window. Which design should the associate propose?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Summarize the transcript in chunks, then summarize those partial summaries (map-reduce).",
                            "textVi":  "Tóm tắt bản ghi theo từng chunk rồi tóm tắt các bản tóm tắt trung gian (map-reduce)."
                        },
                        {
                            "id":  "B",
                            "text":  "Translate the transcript into another language so that it uses fewer tokens for the model.",
                            "textVi":  "Dịch bản ghi sang ngôn ngữ khác để mô hình dùng ít token hơn."
                        },
                        {
                            "id":  "C",
                            "text":  "Send the whole transcript anyway, because the model ignores tokens beyond its limit safely.",
                            "textVi":  "Vẫn gửi toàn bộ bản ghi vì mô hình bỏ qua an toàn các token vượt giới hạn."
                        },
                        {
                            "id":  "D",
                            "text":  "Increase the temperature so that the model compresses the transcript into fewer tokens.",
                            "textVi":  "Tăng temperature để mô hình nén bản ghi thành ít token hơn."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Map-reduce summarizes chunks and then combines the partial summaries within context limits. Reserve space for instructions and output, and check for information lost through summarization. Temperature does not enlarge the context window.",
        "explanationVi":  "Map-reduce tóm tắt từng chunk rồi tổng hợp, giúp xử lý transcript vượt context. Chừa token cho hướng dẫn và output, kiểm tra thông tin mất qua nhiều cấp tóm tắt. Đổi ngôn ngữ hoặc temperature không mở rộng context window.",
        "sourceQuestion":  14,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1169s",
        "questionVi":  "Một nhóm hỗ trợ muốn tóm tắt bản ghi chat dài hơn cửa sổ ngữ cảnh của mô hình. Nên đề xuất thiết kế nào?"
    },
    {
        "id":  "GENL-P08-015",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "Approximate vector search",
        "objective":  "1.7",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A RAG service stores 50 million embedding vectors and exact nearest-neighbour search is too slow. What should the team use?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A spaCy pipeline that compares every query vector with every stored vector exactly.",
                            "textVi":  "Pipeline spaCy so sánh chính xác từng vector truy vấn với mọi vector đã lưu."
                        },
                        {
                            "id":  "B",
                            "text":  "An approximate nearest neighbour index such as HNSW or IVF in a vector database.",
                            "textVi":  "Chỉ mục tìm láng giềng gần nhất xấp xỉ (ANN) như HNSW hoặc IVF trong cơ sở dữ liệu vector."
                        },
                        {
                            "id":  "C",
                            "text":  "A relational table sorted by vector length, scanned from top to bottom per query.",
                            "textVi":  "Bảng quan hệ sắp theo độ dài vector, quét từ đầu đến cuối cho mỗi truy vấn."
                        },
                        {
                            "id":  "D",
                            "text":  "A larger embedding dimension, which makes the exact search finish much more quickly.",
                            "textVi":  "Embedding có số chiều lớn hơn để tìm kiếm chính xác hoàn thành nhanh hơn nhiều."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "ANN indexes such as HNSW or IVF trade retrieval recall against speed and memory at scale. Tune and evaluate their parameters on representative data. Increasing dimensions does not make an exhaustive scan cheaper.",
        "explanationVi":  "ANN như HNSW/IVF đánh đổi recall với latency/bộ nhớ để truy xuất quy mô lớn. Đo recall và hiệu năng, điều chỉnh tham số index trên dữ liệu đại diện. Quét chính xác hoặc tăng số chiều không giải quyết trực tiếp nút thắt.",
        "sourceQuestion":  15,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1248s",
        "questionVi":  "Một dịch vụ RAG lưu 50 triệu vector embedding và tìm láng giềng gần nhất chính xác quá chậm. Nhóm nên dùng gì?"
    },
    {
        "id":  "GENL-P08-016",
        "domain":  "Core Machine Learning and AI Knowledge",
        "topic":  "LoRA research",
        "objective":  "1.8",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A senior engineer asks an associate to explain the main idea of the LoRA paper before the team adopts it. Which summary is CORRECT?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "It replaces fine-tuning with retrieval, so the model never needs any trainable parameters.",
                            "textVi":  "LoRA thay fine-tuning bằng retrieval nên mô hình không cần tham số có thể huấn luyện."
                        },
                        {
                            "id":  "B",
                            "text":  "It trains every weight of the model at a lower learning rate to avoid catastrophic forgetting.",
                            "textVi":  "LoRA huấn luyện mọi trọng số với learning rate thấp hơn để tránh quên thảm khốc."
                        },
                        {
                            "id":  "C",
                            "text":  "It removes attention layers with low rank so the model becomes smaller and faster to serve.",
                            "textVi":  "LoRA loại bỏ các lớp attention có hạng thấp để mô hình nhỏ hơn và phục vụ nhanh hơn."
                        },
                        {
                            "id":  "D",
                            "text":  "It freezes the pretrained weights and trains small low-rank matrices that represent the update.",
                            "textVi":  "LoRA đóng băng trọng số tiền huấn luyện và học các ma trận hạng thấp nhỏ để biểu diễn phần cập nhật."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "LoRA freezes pretrained weights and learns low-rank update matrices, reducing trainable parameters and optimizer state. It does not remove attention layers or replace fine-tuning with retrieval.",
        "explanationVi":  "LoRA đóng băng trọng số gốc và huấn luyện các ma trận hạng thấp biểu diễn cập nhật. Giảm số tham số cần huấn luyện và trạng thái optimizer; không phải loại bỏ attention layer hoặc thay fine-tuning bằng retrieval.",
        "sourceQuestion":  16,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1331s",
        "questionVi":  "Kỹ sư cấp cao yêu cầu giải thích ý tưởng chính của bài báo LoRA trước khi nhóm áp dụng. Tóm tắt nào đúng?"
    },
    {
        "id":  "GENL-P08-017",
        "domain":  "Data Analysis",
        "topic":  "Unsupervised exploration",
        "objective":  "2.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate has 3 million support tickets with embeddings and wants to discover the main recurring issue themes without any labels. Which technique fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Compute the mean ticket length per day and treat each day\u0027s average as one theme to investigate.",
                            "textVi":  "Tính độ dài ticket trung bình mỗi ngày và xem mỗi giá trị trung bình ngày là một chủ đề cần khảo sát."
                        },
                        {
                            "id":  "B",
                            "text":  "Cluster the embeddings, for example with K means, and inspect sample tickets from each cluster.",
                            "textVi":  "Phân cụm embedding, chẳng hạn bằng K-means, và đọc ticket mẫu từ từng cụm."
                        },
                        {
                            "id":  "C",
                            "text":  "Train a supervised classifier on the tickets, using the ticket IDs as the labels for each class.",
                            "textVi":  "Huấn luyện bộ phân loại có giám sát trên ticket, dùng ID ticket làm nhãn lớp."
                        },
                        {
                            "id":  "D",
                            "text":  "Run linear regression on the embeddings so the coefficients name the themes found in the tickets.",
                            "textVi":  "Chạy hồi quy tuyến tính trên embedding để các hệ số đặt tên cho chủ đề trong ticket."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Embedding clustering groups similar tickets without labels; inspect samples to interpret each cluster. Clusters are not automatically meaningful named topics. Regression requires a numerical target, while ticket IDs are not useful category labels.",
        "explanationVi":  "Clustering embedding là học không giám sát, nhóm ticket tương tự rồi đọc mẫu để đặt tên chủ đề. Đánh giá độ ổn định/chất lượng cụm; K-means không tự tạo nhãn ngữ nghĩa. ID ticket không phải nhãn có ý nghĩa, regression cần biến đích số.",
        "sourceQuestion":  17,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1441s",
        "questionVi":  "Một kỹ sư có embedding của 3 triệu ticket và muốn khám phá các chủ đề sự cố lặp lại chính mà không có nhãn. Kỹ thuật nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-018",
        "domain":  "Data Analysis",
        "topic":  "cuDF.pandas acceleration",
        "objective":  "2.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A pandas analysis of a large ticket table now takes hours. The senior engineer wants it on a GPU without rewriting the code. What should the associate do?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Convert the table to a NumPy array, because NumPy runs automatically on any GPU.",
                            "textVi":  "Chuyển bảng thành mảng NumPy vì NumPy tự động chạy trên mọi GPU."
                        },
                        {
                            "id":  "B",
                            "text":  "Export the table to spaCy, which moves tabular analysis to the GPU automatically.",
                            "textVi":  "Xuất bảng sang spaCy để tự động chuyển phân tích dạng bảng lên GPU."
                        },
                        {
                            "id":  "C",
                            "text":  "Load the cuDF.pandas accelerator mode and run the existing pandas code unchanged.",
                            "textVi":  "Nạp chế độ tăng tốc cuDF.pandas và chạy mã pandas hiện có mà không sửa đổi."
                        },
                        {
                            "id":  "D",
                            "text":  "Rewrite the analysis in Keras so that every Data Frame operation runs on the GPU.",
                            "textVi":  "Viết lại phân tích bằng Keras để mọi phép toán DataFrame chạy trên GPU."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "cuDF.pandas accelerates supported pandas operations on compatible GPUs, with CPU fallback for unsupported work. Measure end-to-end performance including transfers and fallback; unchanged code does not guarantee a speedup.",
        "explanationVi":  "cuDF.pandas có thể tăng tốc mã pandas trên GPU cho thao tác hỗ trợ và fallback CPU khi cần. Cần RAPIDS/GPU tương thích và đo end-to-end; chuyển dữ liệu/fallback có thể làm lợi ích nhỏ. NumPy không tự chạy GPU; spaCy/Keras không thay trực tiếp DataFrame engine.",
        "sourceQuestion":  18,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1520s",
        "questionVi":  "Phân tích bằng pandas trên một bảng ticket lớn hiện mất nhiều giờ. Kỹ sư cấp cao muốn chạy trên GPU mà không viết lại mã. Nên làm gì?"
    },
    {
        "id":  "GENL-P08-019",
        "domain":  "Data Analysis",
        "topic":  "Imbalanced classification",
        "objective":  "2.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Only 2% of tickets are true escalations. A classifier that labels every ticket \u0027not an escalation\u0027 scores 98% accuracy. Which metric should the team use instead to judge escalation detection?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Recall and precision for the escalation class, summarized with F1.",
                            "textVi":  "Recall và precision của lớp cần chuyển cấp, tổng hợp bằng F1."
                        },
                        {
                            "id":  "B",
                            "text":  "Mean squared error between the predicted and the true class labels.",
                            "textVi":  "Sai số bình phương trung bình giữa nhãn lớp dự đoán và nhãn thật."
                        },
                        {
                            "id":  "C",
                            "text":  "Overall accuracy on a larger test set of the same support tickets.",
                            "textVi":  "Accuracy tổng thể trên tập kiểm tra lớn hơn gồm cùng loại ticket hỗ trợ."
                        },
                        {
                            "id":  "D",
                            "text":  "R-squared of the classifier\u0027s predictions on the escalation class.",
                            "textVi":  "R² của dự đoán bộ phân loại trên lớp cần chuyển cấp."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "With rare positives, an all-negative model can have high accuracy while positive recall is zero. Positive-class precision, recall and F1 reveal escalation detection quality; choose trade-offs according to error costs.",
        "explanationVi":  "Với 2% positive, dự đoán tất cả negative vẫn đạt 98% accuracy nhưng recall positive bằng 0. Precision, recall và F1 cho lớp escalation phản ánh khả năng phát hiện; ưu tiên theo chi phí bỏ sót/báo nhầm. MSE/R² không phải lựa chọn chuẩn cho nhãn phân loại này.",
        "sourceQuestion":  19,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1602s",
        "questionVi":  "Chỉ 2% ticket thực sự cần chuyển cấp xử lý (escalation). Bộ phân loại gán mọi ticket là không cần chuyển cấp vẫn đạt accuracy 98%. Nên dùng chỉ số nào thay thế để đánh giá khả năng phát hiện ticket cần chuyển cấp?"
    },
    {
        "id":  "GENL-P08-020",
        "domain":  "Data Analysis",
        "topic":  "Summarization metrics",
        "objective":  "2.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Two summarization models are compared on support transcripts that come with reference summaries written by agents. Which metric is the standard automatic choice?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "R-squared, which shows the variance in reference summaries explained by the model.",
                            "textVi":  "R², cho biết mức phương sai của bản tóm tắt tham chiếu được mô hình giải thích."
                        },
                        {
                            "id":  "B",
                            "text":  "BLEU, which measures recall of n-grams for classification tasks with references.",
                            "textVi":  "BLEU, đo recall của n-gram cho tác vụ phân loại có bản tham chiếu."
                        },
                        {
                            "id":  "C",
                            "text":  "Perplexity, which compares models with different tokenizers on the same reference.",
                            "textVi":  "Perplexity, so sánh các mô hình dùng tokenizer khác nhau trên cùng bản tham chiếu."
                        },
                        {
                            "id":  "D",
                            "text":  "ROUGE, which measures n-gram overlap between generated and reference summaries.",
                            "textVi":  "ROUGE, đo độ trùng khớp n-gram giữa bản tóm tắt sinh ra và bản tham chiếu."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "ROUGE is a common reference-based summarization metric with precision, recall and F1 variants depending on implementation. It measures overlap rather than factual correctness or full semantic quality; complement it with human checks.",
        "explanationVi":  "ROUGE đo độ trùng khớp giữa summary sinh và reference; tùy biến thể có precision, recall, F1 hoặc longest common subsequence. Không xác nhận factuality hay chất lượng toàn diện, nên bổ sung đánh giá con người. BLEU thường gắn với dịch máy; không tùy tiện so perplexity giữa tokenizer khác nhau.",
        "sourceQuestion":  20,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1677s",
        "questionVi":  "Hai mô hình tóm tắt được so sánh trên các bản ghi hỗ trợ có bản tóm tắt tham chiếu do nhân viên viết. Chỉ số tự động thông dụng nào phù hợp?"
    },
    {
        "id":  "GENL-P08-021",
        "domain":  "Data Analysis",
        "topic":  "Negative R-squared",
        "objective":  "2.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A regression model predicts ticket resolution time. On the test set it gets an R-squared of −0.2. How should the associate interpret this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The model is excellent, because negative R-squared values mean low error.",
                            "textVi":  "Mô hình rất tốt vì R² âm nghĩa là sai số thấp."
                        },
                        {
                            "id":  "B",
                            "text":  "The model explains 20% of the variance in resolution time on the test set.",
                            "textVi":  "Mô hình giải thích 20% phương sai thời gian giải quyết trên tập kiểm tra."
                        },
                        {
                            "id":  "C",
                            "text":  "Its squared error is greater than that of a constant prediction equal to the mean target value of this test set.",
                            "textVi":  "Sai số bình phương của mô hình lớn hơn cách luôn dự đoán bằng trung bình giá trị đích của chính tập kiểm tra này."
                        },
                        {
                            "id":  "D",
                            "text":  "The model\u0027s errors are normally distributed around a mean error of zero.",
                            "textVi":  "Sai số mô hình có phân phối chuẩn quanh sai số trung bình bằng 0."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "For a nonconstant target, R-squared equals 1 minus SSE/SST. A value of -0.2 means SSE is 1.2 times the error of predicting the test-set target mean. This does not compare against every deployable training-derived baseline or establish an error distribution.",
        "explanationVi":  "R² = 1 − SSE/SST; với SST \u003e 0, R² = −0,2 nghĩa là SSE = 1,2 × SST. Mô hình kém hơn baseline hằng bằng trung bình giá trị đích của chính tập đánh giá. Không tự suy ra kém hơn mọi baseline dùng trung bình train hoặc suy ra phân phối lỗi.",
        "sourceQuestion":  21,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1750s",
        "questionVi":  "Một mô hình hồi quy dự đoán thời gian giải quyết ticket đạt R² = −0,2 trên tập kiểm tra. Nên diễn giải thế nào?"
    },
    {
        "id":  "GENL-P08-022",
        "domain":  "Data Analysis",
        "topic":  "Data leakage",
        "objective":  "2.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "During a supervised analysis, an associate finds that a new feature lifts validation accuracy from 81% to 99% overnight. What should the associate do FIRST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Check the feature for data leakage and raise the result with the senior engineer.",
                            "textVi":  "Kiểm tra đặc trưng có gây rò rỉ dữ liệu không và báo kết quả cho kỹ sư cấp cao."
                        },
                        {
                            "id":  "B",
                            "text":  "Deploy the model right away, because the improvement is large and clearly real.",
                            "textVi":  "Triển khai ngay vì cải thiện lớn và rõ ràng là thật."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove the validation set and report the training accuracy to avoid confusion.",
                            "textVi":  "Bỏ tập xác thực và báo accuracy huấn luyện để tránh nhầm lẫn."
                        },
                        {
                            "id":  "D",
                            "text":  "Add more features of the same kind to push validation accuracy closer to 100%.",
                            "textVi":  "Thêm nhiều đặc trưng cùng loại để đẩy accuracy xác thực gần 100% hơn."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "An abrupt improvement warrants checking for target leakage, unavailable-at-inference features, split contamination or evaluation bugs before deployment. It is a warning sign, not proof of a specific cause.",
        "explanationVi":  "Cải thiện đột ngột cần kiểm tra feature chứa nhãn, thông tin tương lai hoặc chỉ có sau thời điểm dự đoán; báo người phụ trách. Đây là dấu hiệu cần điều tra, chưa đủ kết luận leakage. Không triển khai ngay hoặc thay validation bằng training score.",
        "sourceQuestion":  22,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1824s",
        "questionVi":  "Trong phân tích có giám sát, một kỹ sư thấy đặc trưng mới làm accuracy xác thực tăng từ 81% lên 99% chỉ sau một đêm. Nên làm gì trước tiên?"
    },
    {
        "id":  "GENL-P08-023",
        "domain":  "Data Analysis",
        "topic":  "Box plots",
        "objective":  "2.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate must show how the distribution of first-response times differs across five support regions, including outliers. Which chart is MOST appropriate?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A single line chart of average response time by region.",
                            "textVi":  "Một biểu đồ đường thể hiện thời gian phản hồi trung bình theo khu vực."
                        },
                        {
                            "id":  "B",
                            "text":  "A pie chart of total response time contributed by region.",
                            "textVi":  "Biểu đồ tròn thể hiện tổng thời gian phản hồi đóng góp bởi từng khu vực."
                        },
                        {
                            "id":  "C",
                            "text":  "A scatter plot of region names against ticket ID number.",
                            "textVi":  "Biểu đồ phân tán giữa tên khu vực và ID ticket."
                        },
                        {
                            "id":  "D",
                            "text":  "Box plots of response time, one per region, side by side.",
                            "textVi":  "Các biểu đồ hộp (box plot) thời gian phản hồi, mỗi khu vực một hộp đặt cạnh nhau."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Side-by-side box plots compare medians, interquartile ranges and points beyond the whiskers under a chosen convention. Flagged points are not automatically invalid. Means and pie charts conceal the relevant distributions.",
        "explanationVi":  "Box plot từng vùng cho thấy median, IQR và điểm ngoài whisker theo quy ước. Điểm bị đánh dấu không tự động là dữ liệu sai. Biểu đồ trung bình che độ phân tán; pie chart thể hiện tỷ trọng, không phù hợp so phân phối thời gian.",
        "sourceQuestion":  23,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1899s",
        "questionVi":  "Một kỹ sư cần trình bày phân phối thời gian phản hồi đầu tiên khác nhau ra sao giữa năm khu vực hỗ trợ, bao gồm các điểm ngoại lai. Biểu đồ nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-024",
        "domain":  "Data Analysis",
        "topic":  "Confounding and causality",
        "objective":  "2.5",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Tickets handled by the chatbot have higher satisfaction than tickets handled by agents. A manager concludes the chatbot causes higher satisfaction. What is the BEST response?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The conclusion is proven, because the satisfaction difference is large and consistent.",
                            "textVi":  "Kết luận đã được chứng minh vì chênh lệch mức hài lòng lớn và nhất quán."
                        },
                        {
                            "id":  "B",
                            "text":  "The chatbot may receive simpler tickets, a confounder; test with a randomized experiment.",
                            "textVi":  "Chatbot có thể nhận ticket đơn giản hơn, tạo biến gây nhiễu; cần kiểm tra bằng thực nghiệm ngẫu nhiên."
                        },
                        {
                            "id":  "C",
                            "text":  "The agents should copy the chatbot\u0027s wording, since wording explains the difference.",
                            "textVi":  "Nhân viên nên sao chép cách diễn đạt của chatbot vì cách diễn đạt giải thích chênh lệch."
                        },
                        {
                            "id":  "D",
                            "text":  "The difference must be noise, because chatbots cannot affect customer satisfaction.",
                            "textVi":  "Chênh lệch chắc chắn là nhiễu vì chatbot không thể ảnh hưởng mức hài lòng của khách hàng."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Ticket difficulty can affect both assignment and satisfaction, confounding the observational comparison. A properly designed randomized experiment helps estimate the causal effect. Correlation alone does not establish causation.",
        "explanationVi":  "Độ khó ticket có thể ảnh hưởng cả nơi xử lý lẫn satisfaction, tạo confounding. A/B ngẫu nhiên với tiêu chí đủ điều kiện và đo nhất quán giúp ước lượng tác động nhân quả. Chênh lệch quan sát đơn thuần chưa chứng minh chatbot gây kết quả tốt hơn.",
        "sourceQuestion":  24,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=1966s",
        "questionVi":  "Ticket do chatbot xử lý có mức hài lòng cao hơn ticket do nhân viên xử lý. Quản lý kết luận chatbot làm tăng mức hài lòng. Phản hồi nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-025",
        "domain":  "Experimentation",
        "topic":  "Fuzzy deduplication",
        "objective":  "3.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team is assembling chat transcripts to fine-tune a support model. Many transcripts are near-copies of the same canned conversation. What should the associate do with them?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Translate the copies into other languages so they no longer count as duplicates.",
                            "textVi":  "Dịch các bản sao sang ngôn ngữ khác để chúng không còn được tính là trùng lặp."
                        },
                        {
                            "id":  "B",
                            "text":  "Keep every copy, because repeated examples always improve the fine-tuned model.",
                            "textVi":  "Giữ mọi bản sao vì ví dụ lặp luôn cải thiện mô hình fine-tune."
                        },
                        {
                            "id":  "C",
                            "text":  "Deduplicate them, for example with MinHash fuzzy matching, before fine-tuning.",
                            "textVi":  "Loại bỏ bản trùng, chẳng hạn bằng so khớp gần đúng MinHash, trước khi fine-tune."
                        },
                        {
                            "id":  "D",
                            "text":  "Move the copies into the test set so the evaluation includes common conversations.",
                            "textVi":  "Chuyển các bản sao sang tập kiểm tra để đánh giá có các hội thoại phổ biến."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Fuzzy deduplication reduces near-copy redundancy. Group related duplicates before splitting so they cannot contaminate both training and evaluation sets; validate thresholds to avoid removing useful distinct examples.",
        "explanationVi":  "Fuzzy deduplication như MinHash phát hiện gần trùng, giảm lãng phí và ghi nhớ. Nhóm bản gần trùng trước khi chia để không rơi vào cả train và test; kiểm tra ngưỡng tránh xóa nhầm ví dụ khác nhau có ích. Dịch bản sao không loại bỏ nguồn trùng.",
        "sourceQuestion":  25,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2088s",
        "questionVi":  "Một nhóm tập hợp bản ghi chat để fine-tune mô hình hỗ trợ. Nhiều bản gần như là bản sao của cùng một hội thoại mẫu. Nên xử lý chúng thế nào?"
    },
    {
        "id":  "GENL-P08-026",
        "domain":  "Experimentation",
        "topic":  "Chat templates",
        "objective":  "3.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate prepares supervised fine-tuning data for a chat model. How should the prompt to response pairs be formatted?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Apply the base model\u0027s own chat template so roles and special tokens match.",
                            "textVi":  "Áp dụng chat template của chính mô hình nền để khớp vai trò và special token."
                        },
                        {
                            "id":  "B",
                            "text":  "Concatenate prompts and responses without separators to save context tokens.",
                            "textVi":  "Nối prompt và response không có dấu phân cách để tiết kiệm token ngữ cảnh."
                        },
                        {
                            "id":  "C",
                            "text":  "Use a different model\u0027s tokenizer because it produces fewer tokens per example.",
                            "textVi":  "Dùng tokenizer của mô hình khác vì tạo ít token hơn cho mỗi ví dụ."
                        },
                        {
                            "id":  "D",
                            "text":  "Convert all text to upper case so the tokenizer sees a smaller vocabulary.",
                            "textVi":  "Chuyển toàn bộ văn bản sang chữ hoa để tokenizer thấy bộ từ vựng nhỏ hơn."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Use the target model\u0027s tokenizer and chat template so roles, separators and special tokens match inference. Avoid adding special tokens twice to already formatted data. Arbitrary tokenizer substitution can break the representation.",
        "explanationVi":  "Dùng tokenizer và chat template phù hợp model đích để role, separator và special token nhất quán giữa fine-tuning và inference. Tránh thêm special token hai lần khi tokenize dữ liệu đã áp template. Nối thô hoặc đổi tokenizer tùy ý có thể phá cấu trúc hội thoại.",
        "sourceQuestion":  26,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2169s",
        "questionVi":  "Một kỹ sư chuẩn bị dữ liệu tinh chỉnh có giám sát cho mô hình chat. Nên định dạng các cặp prompt–response thế nào?"
    },
    {
        "id":  "GENL-P08-027",
        "domain":  "Experimentation",
        "topic":  "Gradient accumulation",
        "objective":  "3.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "On a single GPU, fine-tuning runs out of memory at a physical batch size of 64, but a micro-batch of 8 fits. How can the associate retain an effective batch size of 64 per optimizer update?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Switch the model weights from BF16 to FP32 to stabilize memory.",
                            "textVi":  "Chuyển trọng số từ BF16 sang FP32 để ổn định bộ nhớ."
                        },
                        {
                            "id":  "B",
                            "text":  "Use a micro-batch of 8 with gradient accumulation over 8 steps.",
                            "textVi":  "Dùng micro-batch 8 và tích lũy gradient qua 8 bước."
                        },
                        {
                            "id":  "C",
                            "text":  "Raise the learning rate so that fewer examples fit in one batch.",
                            "textVi":  "Tăng learning rate để mỗi batch chứa ít ví dụ hơn."
                        },
                        {
                            "id":  "D",
                            "text":  "Disable checkpoints so the GPU memory is free for larger batches.",
                            "textVi":  "Tắt lưu checkpoint để giải phóng bộ nhớ GPU cho batch lớn hơn."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "For one GPU, effective batch size is micro-batch size times accumulation steps: 8 times 8 equals 64. Normalize gradients appropriately and update once per cycle. This reduces per-pass activation memory but does not solve every source of OOM or guarantee identical behavior to a physical batch of 64.",
        "explanationVi":  "Với một GPU: effective batch = micro-batch × accumulation steps = 8 × 8 = 64. Chuẩn hóa gradient phù hợp, chỉ optimizer.step sau chu kỳ tích lũy; nhiều GPU nhân thêm world size. Không bảo đảm mọi hiệu ứng giống hệt batch vật lý 64 và không chữa OOM do riêng weights.",
        "sourceQuestion":  27,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2240s",
        "questionVi":  "Trên một GPU, quá trình fine-tune hết bộ nhớ với batch vật lý 64, nhưng micro-batch 8 vẫn vừa. Làm thế nào giữ batch hiệu dụng 64 cho mỗi lần cập nhật optimizer?"
    },
    {
        "id":  "GENL-P08-028",
        "domain":  "Experimentation",
        "topic":  "QLoRA",
        "objective":  "3.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team needs to adapt a 13-billion-parameter model to its support tone on a single GPU with limited memory. Which technique fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Full fine-tuning of every weight in FP32 with the Adam optimizer.",
                            "textVi":  "Fine-tune toàn bộ trọng số ở FP32 với optimizer Adam."
                        },
                        {
                            "id":  "B",
                            "text":  "Training a new 13-billion-parameter model from random weights.",
                            "textVi":  "Huấn luyện mô hình 13 tỷ tham số mới từ trọng số ngẫu nhiên."
                        },
                        {
                            "id":  "C",
                            "text":  "Continued pretraining on the entire public web in mixed precision.",
                            "textVi":  "Tiếp tục tiền huấn luyện trên toàn bộ web công khai với độ chính xác hỗn hợp."
                        },
                        {
                            "id":  "D",
                            "text":  "QLoRA: a 4-bit frozen base model with trainable LoRA adapters.",
                            "textVi":  "QLoRA: mô hình nền 4-bit đóng băng cùng các LoRA adapter có thể huấn luyện."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "QLoRA trains low-rank adapters through a frozen 4-bit base model, reducing memory relative to full fine-tuning. Fitting on one GPU still depends on available VRAM, sequence length, activation memory and micro-batch size.",
        "explanationVi":  "QLoRA giữ base model lượng tử hóa 4-bit đóng băng và huấn luyện LoRA adapter, giảm bộ nhớ so full fine-tuning. Vừa một GPU còn phụ thuộc VRAM, context, micro-batch và activation; 13B không tự bảo đảm vừa mọi GPU. FP32/full pretraining cần nhiều tài nguyên hơn.",
        "sourceQuestion":  28,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2317s",
        "questionVi":  "Một nhóm cần điều chỉnh mô hình 13 tỷ tham số theo giọng điệu hỗ trợ của mình trên một GPU có bộ nhớ hạn chế. Kỹ thuật nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-029",
        "domain":  "Experimentation",
        "topic":  "Catastrophic forgetting",
        "objective":  "3.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "After fine-tuning on support data, a model handles tickets well but has lost much of its general writing ability. What is this called, and what helps?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Data leakage; move the support tickets from the training set into the test set.",
                            "textVi":  "Rò rỉ dữ liệu; chuyển ticket hỗ trợ từ tập huấn luyện sang tập kiểm tra."
                        },
                        {
                            "id":  "B",
                            "text":  "Underfitting; train for many more epochs at a much higher learning rate.",
                            "textVi":  "Thiếu khớp; huấn luyện thêm nhiều epoch với learning rate cao hơn nhiều."
                        },
                        {
                            "id":  "C",
                            "text":  "Catastrophic forgetting; use LoRA, a lower learning rate or mix in general data.",
                            "textVi":  "Quên thảm khốc (catastrophic forgetting); dùng LoRA, learning rate thấp hơn hoặc trộn thêm dữ liệu tổng quát."
                        },
                        {
                            "id":  "D",
                            "text":  "Hallucination; raise the temperature so the model recalls its general skills.",
                            "textVi":  "Ảo giác; tăng temperature để mô hình nhớ lại kỹ năng tổng quát."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Loss of general capabilities after narrow adaptation is catastrophic forgetting. Lower learning rates, suitable general-data mixing and parameter-efficient methods can help, but need regression evaluation and do not guarantee prevention.",
        "explanationVi":  "Mất kỹ năng tổng quát sau fine-tuning hẹp là catastrophic forgetting. Learning rate nhỏ, dữ liệu tổng quát trộn có kiểm soát và PEFT như LoRA có thể giảm rủi ro nhưng phải đo regression; LoRA không bảo đảm miễn nhiễm. Temperature không phục hồi trọng số đã thay đổi.",
        "sourceQuestion":  29,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2392s",
        "questionVi":  "Sau fine-tuning trên dữ liệu hỗ trợ, mô hình xử lý ticket tốt nhưng mất phần lớn khả năng viết tổng quát. Hiện tượng này là gì và biện pháp nào có ích?"
    },
    {
        "id":  "GENL-P08-030",
        "domain":  "Experimentation",
        "topic":  "Preference annotation",
        "objective":  "3.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team collects human preference data to align its support assistant. Which collection method is MOST reliable?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Let the model rate its own responses and keep only the ones it scores highest.",
                            "textVi":  "Để mô hình tự chấm phản hồi và chỉ giữ các phản hồi được nó chấm cao nhất."
                        },
                        {
                            "id":  "B",
                            "text":  "Ask each annotator to rate every response on a private 1 to 100 scale they choose.",
                            "textVi":  "Yêu cầu mỗi người gán nhãn chấm mọi phản hồi trên thang 1–100 riêng do họ tự chọn."
                        },
                        {
                            "id":  "C",
                            "text":  "Collect only responses that customers never complained about in the past year.",
                            "textVi":  "Chỉ thu thập phản hồi không từng bị khách hàng phàn nàn trong năm qua."
                        },
                        {
                            "id":  "D",
                            "text":  "Show annotators two responses to the same prompt and ask which one is better.",
                            "textVi":  "Cho người gán nhãn xem hai phản hồi cho cùng prompt và chọn phản hồi tốt hơn."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Pairwise judgments for the same prompt are practical preference data for reward modeling and DPO. Use a shared rubric, trained annotators and agreement checks; pairwise comparisons are not universally more reliable without these controls.",
        "explanationVi":  "So sánh cặp hai phản hồi cùng prompt phù hợp thu preference cho reward model/DPO. Cần rubric chung, hướng dẫn annotator và kiểm tra mức đồng thuận; pairwise không tự loại bỏ mọi thiên lệch. Model tự chấm không phải phản hồi con người; không có khiếu nại là tín hiệu thiếu.",
        "sourceQuestion":  30,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2467s",
        "questionVi":  "Một nhóm thu thập dữ liệu sở thích của con người để căn chỉnh trợ lý hỗ trợ. Cách thu thập nào đáng tin cậy nhất trong các lựa chọn?"
    },
    {
        "id":  "GENL-P08-031",
        "domain":  "Experimentation",
        "topic":  "RLHF KL penalty",
        "objective":  "3.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "In RLHF, why is a KL-divergence penalty added when the policy model is optimized against the reward model?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "To keep the policy close to the SFT model so it doesn\u0027t exploit flaws in the reward model.",
                            "textVi":  "Giữ policy gần mô hình SFT để hạn chế khai thác các điểm yếu của reward model."
                        },
                        {
                            "id":  "B",
                            "text":  "To make the reward model learn faster by giving it more human comparisons in each batch.",
                            "textVi":  "Giúp reward model học nhanh hơn bằng cách thêm nhiều so sánh của con người vào mỗi batch."
                        },
                        {
                            "id":  "C",
                            "text":  "To compress the policy model so that it fits on a single GPU during the RL training phase.",
                            "textVi":  "Nén mô hình policy để vừa một GPU trong giai đoạn huấn luyện RL."
                        },
                        {
                            "id":  "D",
                            "text":  "To remove the need for human preference data by measuring divergence from the internet.",
                            "textVi":  "Loại bỏ nhu cầu dữ liệu sở thích con người bằng cách đo độ phân kỳ so với Internet."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "A KL penalty discourages the policy from drifting far from a reference, often the SFT model, helping limit reward exploitation and capability loss. It does not guarantee prevention of reward hacking, compress the model or replace preference data.",
        "explanationVi":  "KL penalty hạn chế policy đi quá xa reference policy, thường là model sau SFT. Giúp giảm reward hacking và suy giảm chất lượng nhưng không bảo đảm ngăn hết khai thác reward model. Không nén model, bổ sung preference hay thay human feedback.",
        "sourceQuestion":  31,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2539s",
        "questionVi":  "Trong RLHF, vì sao thêm khoản phạt KL-divergence khi tối ưu mô hình policy theo reward model?"
    },
    {
        "id":  "GENL-P08-032",
        "domain":  "Experimentation",
        "topic":  "Benchmark comparability",
        "objective":  "3.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate wants comparable scores for a base model and a fine-tuned model on MMLU and HellaSwag. Which tool and practice fit BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Ask both models to rate their own answers and compare the average self-ratings.",
                            "textVi":  "Yêu cầu cả hai mô hình tự chấm câu trả lời và so điểm tự chấm trung bình."
                        },
                        {
                            "id":  "B",
                            "text":  "LM Evaluation Harness, with the same few-shot setting and prompt format for both.",
                            "textVi":  "Dùng LM Evaluation Harness với cùng thiết lập few-shot và định dạng prompt cho cả hai."
                        },
                        {
                            "id":  "C",
                            "text":  "A custom script for each model, each using its own preferred number of examples.",
                            "textVi":  "Dùng script riêng cho mỗi mô hình, mỗi script có số ví dụ riêng được ưu tiên."
                        },
                        {
                            "id":  "D",
                            "text":  "Compare training loss values, since lower training loss means higher MMLU scores.",
                            "textVi":  "So training loss vì training loss thấp hơn nghĩa là điểm MMLU cao hơn."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "LM Evaluation Harness supports consistent benchmark evaluation. Hold task versions, few-shot settings, prompt policy, model revisions and seeds fixed where applicable; apply model-appropriate chat templates consistently.",
        "explanationVi":  "LM Evaluation Harness giúp chạy benchmark nhất quán. Cố định dataset/task version, few-shot count, prompt policy, tokenizer/model revision và seed; dùng chat template phù hợp một cách nhất quán. Training loss hay self-rating không thay điểm MMLU/HellaSwag.",
        "sourceQuestion":  32,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2609s",
        "questionVi":  "Một kỹ sư muốn có điểm số so sánh được giữa mô hình nền và mô hình fine-tune trên MMLU và HellaSwag. Công cụ và cách làm nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-033",
        "domain":  "Experimentation",
        "topic":  "LLM judge position bias",
        "objective":  "3.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team uses an LLM as a judge to compare two chatbot variants. The judge prefers whichever answer is shown first. What should the team do?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Swap the order of answers and average the results, then check against human ratings.",
                            "textVi":  "Đảo thứ tự đáp án và lấy trung bình kết quả, rồi đối chiếu với đánh giá con người."
                        },
                        {
                            "id":  "B",
                            "text":  "Raise the judge\u0027s temperature so that it picks the first answer less often by chance.",
                            "textVi":  "Tăng temperature của giám khảo để xác suất tình cờ chọn đáp án đầu giảm đi."
                        },
                        {
                            "id":  "C",
                            "text":  "Always place the variant they expect to win first so the judge confirms the result.",
                            "textVi":  "Luôn đặt biến thể được kỳ vọng thắng lên trước để giám khảo xác nhận kết quả."
                        },
                        {
                            "id":  "D",
                            "text":  "Stop using any evaluation, since automated judges can never provide useful signals.",
                            "textVi":  "Dừng mọi đánh giá vì giám khảo tự động không bao giờ cho tín hiệu hữu ích."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Swap answer order, aggregate judgments and compare a sample with human ratings to detect and reduce position bias. Keep a fixed rubric and inspect disagreements. Increasing temperature adds noise rather than reliably removing bias.",
        "explanationVi":  "Đảo thứ tự cặp đáp án, tổng hợp kết quả và đối chiếu đánh giá con người giúp phát hiện/giảm position bias. Cần rubric cố định và theo dõi bất đồng. Tăng temperature chỉ thêm nhiễu; cố đặt model mong muốn ở trước làm lệch phép so sánh.",
        "sourceQuestion":  33,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2687s",
        "questionVi":  "Một nhóm dùng LLM làm giám khảo để so hai biến thể chatbot. Giám khảo thiên về đáp án được đưa ra trước. Nhóm nên làm gì?"
    },
    {
        "id":  "GENL-P08-034",
        "domain":  "Experimentation",
        "topic":  "Ablation experiments",
        "objective":  "3.5",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate tries a new reranker, a new chunk size and a new prompt at the same time, and answer quality improves. Which experimental practice was missing?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Changing the random seed between runs so that each result looks a bit different.",
                            "textVi":  "Đổi random seed giữa các lần chạy để mỗi kết quả trông khác nhau một chút."
                        },
                        {
                            "id":  "B",
                            "text":  "Logging only the final answer quality score and deleting the per-run configs.",
                            "textVi":  "Chỉ lưu điểm chất lượng cuối và xóa cấu hình từng lần chạy."
                        },
                        {
                            "id":  "C",
                            "text":  "Running the experiment on a smaller evaluation set to make the results faster.",
                            "textVi":  "Chạy trên tập đánh giá nhỏ hơn để có kết quả nhanh hơn."
                        },
                        {
                            "id":  "D",
                            "text":  "Changing one variable at a time against a fixed baseline, or running an ablation.",
                            "textVi":  "Thay từng biến so với baseline cố định hoặc làm thí nghiệm loại bỏ thành phần (ablation)."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Change one variable at a time or ablate components against a fixed baseline to isolate contributions. Keep the evaluation set and relevant conditions fixed, record configurations and use repeated runs when needed to measure variability.",
        "explanationVi":  "Đổi từng biến so baseline hoặc làm ablation giúp tách đóng góp reranker, chunk size và prompt. Giữ cùng tập đánh giá, điều kiện tải và seed khi có thể, lưu cấu hình; nhiều lần chạy giúp đo biến thiên. Đổi nhiều yếu tố cùng lúc chỉ cho biết cả bundle cải thiện.",
        "sourceQuestion":  34,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2763s",
        "questionVi":  "Một kỹ sư đồng thời thử reranker mới, chunk size mới và prompt mới, rồi thấy chất lượng trả lời tăng. Thực hành thực nghiệm nào đã bị bỏ qua?"
    },
    {
        "id":  "GENL-P08-035",
        "domain":  "Experimentation",
        "topic":  "Time to first token",
        "objective":  "3.6",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Users complain that the support chatbot feels slow to start answering, although total generation time is acceptable. Which metric should the associate measure?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Total tokens generated per day across all users of the support chatbot.",
                            "textVi":  "Tổng số token sinh mỗi ngày cho tất cả người dùng chatbot."
                        },
                        {
                            "id":  "B",
                            "text":  "The training loss recorded at the final step of the fine-tuning job.",
                            "textVi":  "Training loss tại bước cuối của tác vụ fine-tuning."
                        },
                        {
                            "id":  "C",
                            "text":  "Time to first token (TTFT) at the expected number of concurrent users.",
                            "textVi":  "Thời gian đến token đầu tiên (TTFT) ở số người dùng đồng thời dự kiến."
                        },
                        {
                            "id":  "D",
                            "text":  "The number of parameters in the model divided by the number of GPUs.",
                            "textVi":  "Số tham số mô hình chia cho số GPU."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "TTFT measures the delay from request submission until the first token. Measure it at realistic concurrency and inspect latency percentiles. Total daily tokens and training loss do not measure initial response delay.",
        "explanationVi":  "TTFT đo từ gửi yêu cầu đến token đầu tiên. Đo dưới tải đồng thời dự kiến và xem p50/p95; tổng thời gian sinh hay token/ngày không trực tiếp đo cảm giác chờ bắt đầu. Tách queue, network và prefill để chẩn đoán.",
        "sourceQuestion":  35,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2836s",
        "questionVi":  "Người dùng phàn nàn chatbot hỗ trợ bắt đầu trả lời chậm, dù tổng thời gian sinh vẫn chấp nhận được. Nên đo chỉ số nào?"
    },
    {
        "id":  "GENL-P08-036",
        "domain":  "Experimentation",
        "topic":  "ONNX portability",
        "objective":  "3.7",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team must choose a model format that it can export from PyTorch and run with different runtimes, including TensorRT. Which option supports this portability BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Save only a Python pickle of the training loop so any runtime can replay it.",
                            "textVi":  "Chỉ lưu Python pickle của vòng lặp huấn luyện để runtime nào cũng có thể chạy lại."
                        },
                        {
                            "id":  "B",
                            "text":  "Export the model to ONNX, an open exchange format that TensorRT can import.",
                            "textVi":  "Xuất mô hình sang ONNX, định dạng trao đổi mở mà TensorRT có thể nhập."
                        },
                        {
                            "id":  "C",
                            "text":  "Keep the model in a notebook and copy the cells to each runtime when needed.",
                            "textVi":  "Giữ mô hình trong notebook và chép các cell sang từng runtime khi cần."
                        },
                        {
                            "id":  "D",
                            "text":  "Store the weights in a spreadsheet so that any tool can read the parameters.",
                            "textVi":  "Lưu trọng số trong bảng tính để mọi công cụ có thể đọc tham số."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "ONNX represents a model graph for exchange between compatible tools. TensorRT import depends on supported operators, opsets and shapes; verify numerical quality after conversion. The format does not guarantee universal execution or equal speed.",
        "explanationVi":  "ONNX là định dạng trao đổi đồ thị giữa framework/runtime. TensorRT nhập đồ thị và operator được hỗ trợ; kiểm tra opset, dynamic shape, precision và kết quả sau chuyển đổi. Không bảo đảm mọi model chạy ở mọi runtime hoặc tốc độ giống nhau.",
        "sourceQuestion":  36,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=2911s",
        "questionVi":  "Một nhóm phải chọn định dạng mô hình có thể xuất từ PyTorch và chạy với nhiều runtime, bao gồm TensorRT. Lựa chọn nào hỗ trợ tính di động tốt nhất?"
    },
    {
        "id":  "GENL-P08-037",
        "domain":  "Software Development",
        "topic":  "NVIDIA NIM",
        "objective":  "4.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team wants an optimized, supported Llama endpoint with an OpenAI-compatible API running on its own GPUs within a day. Which component fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "An NVIDIA NIM microservice for that model, run as a container on the GPUs.",
                            "textVi":  "Microservice NVIDIA NIM cho mô hình đó, chạy dưới dạng container trên GPU."
                        },
                        {
                            "id":  "B",
                            "text":  "A custom CUDA server written from scratch to host the model on its own GPUs.",
                            "textVi":  "Máy chủ CUDA tùy chỉnh viết từ đầu để phục vụ mô hình trên GPU của nhóm."
                        },
                        {
                            "id":  "C",
                            "text":  "RAPIDS cuML, which hosts language models as scikit-learn style estimators.",
                            "textVi":  "RAPIDS cuML, phục vụ mô hình ngôn ngữ dưới dạng estimator kiểu scikit-learn."
                        },
                        {
                            "id":  "D",
                            "text":  "NeMo Curator, configured to serve the model behind an OpenAI-compatible API.",
                            "textVi":  "NeMo Curator, được cấu hình để phục vụ mô hình qua API tương thích OpenAI."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "For a supported model and compatible hardware, a NIM container provides a packaged inference service and compatible APIs. Check profile, memory and access requirements; deployment time depends on the environment.",
        "explanationVi":  "NIM cho model được hỗ trợ đóng gói inference service và API tương thích OpenAI, phù hợp triển khai nhanh. Xác nhận profile, GPU, bộ nhớ, quyền tải và cấu hình; không bảo đảm triển khai trong ngày ở mọi môi trường. Curator chuẩn bị dữ liệu, cuML phục vụ ML truyền thống.",
        "sourceQuestion":  37,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3019s",
        "questionVi":  "Một nhóm muốn có endpoint Llama được tối ưu và hỗ trợ, API tương thích OpenAI, chạy trên GPU của mình trong một ngày. Thành phần nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-038",
        "domain":  "Software Development",
        "topic":  "FP16 weight memory",
        "objective":  "4.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A 70-billion-parameter model must be served in FP16. Roughly how much GPU memory do the weights alone require?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "About 70 GB, because each parameter takes 1 byte in FP16.",
                            "textVi":  "Khoảng 70 GB vì mỗi tham số chiếm 1 byte ở FP16."
                        },
                        {
                            "id":  "B",
                            "text":  "About 280 GB, because each parameter takes 4 bytes in FP16.",
                            "textVi":  "Khoảng 280 GB vì mỗi tham số chiếm 4 byte ở FP16."
                        },
                        {
                            "id":  "C",
                            "text":  "About 140 GB, because each parameter takes 2 bytes in FP16.",
                            "textVi":  "Khoảng 140 GB vì mỗi tham số chiếm 2 byte ở FP16."
                        },
                        {
                            "id":  "D",
                            "text":  "About 35 GB, because FP16 stores two parameters in a byte.",
                            "textVi":  "Khoảng 35 GB vì FP16 lưu hai tham số trong một byte."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "FP16 weights use 2 bytes per parameter: 70 billion times 2 is 140 billion bytes, or about 140 decimal GB (130.4 GiB). KV cache, activations, workspace and runtime overhead need additional memory.",
        "explanationVi":  "70 × 10^9 tham số × 2 byte/tham số = 140 × 10^9 byte, khoảng 140 GB thập phân hoặc 130,4 GiB. Chỉ gồm weights FP16; cần thêm KV cache, activation, workspace và runtime overhead. Không dùng con số này làm tổng VRAM triển khai.",
        "sourceQuestion":  38,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3098s",
        "questionVi":  "Một mô hình 70 tỷ tham số phải được phục vụ ở FP16. Chỉ riêng trọng số cần khoảng bao nhiêu bộ nhớ GPU?"
    },
    {
        "id":  "GENL-P08-039",
        "domain":  "Software Development",
        "topic":  "Triton backends",
        "objective":  "4.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team serves an ONNX intent classifier, a PyTorch reranker and a TensorRT-LLM model and wants one inference server for all three. Which component fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "spaCy, which loads ONNX, PyTorch and TensorRT-LLM in one pipeline.",
                            "textVi":  "spaCy, nạp ONNX, PyTorch và TensorRT-LLM trong một pipeline."
                        },
                        {
                            "id":  "B",
                            "text":  "NeMo Guardrails, which hosts all three models as safety rails.",
                            "textVi":  "NeMo Guardrails, phục vụ cả ba mô hình dưới dạng safety rail."
                        },
                        {
                            "id":  "C",
                            "text":  "Weights and Biases, which serves models directly from logged runs.",
                            "textVi":  "Weights and Biases, phục vụ mô hình trực tiếp từ các lần chạy đã ghi lại."
                        },
                        {
                            "id":  "D",
                            "text":  "Triton Inference Server, which runs multiple framework backends.",
                            "textVi":  "Triton Inference Server, chạy nhiều backend framework."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Triton supports multiple framework backends when installed and configured appropriately, including ONNX Runtime, PyTorch and TensorRT-LLM. Models need backend-compatible artifacts and configuration; the server does not automatically convert arbitrary models.",
        "explanationVi":  "Triton có nhiều backend như ONNX Runtime, PyTorch, TensorRT-LLM khi cài/cấu hình tương thích. Mỗi model cần artifact và cấu hình phù hợp; server không tự chuyển đổi mọi model. Guardrails kiểm soát tương tác; công cụ theo dõi experiment không thay serving stack.",
        "sourceQuestion":  39,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3176s",
        "questionVi":  "Một nhóm phục vụ bộ phân loại ý định ONNX, reranker PyTorch và mô hình TensorRT-LLM, muốn dùng một inference server cho cả ba. Thành phần nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-040",
        "domain":  "Software Development",
        "topic":  "Grounded answers",
        "objective":  "4.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A RAG chatbot sometimes answers from general knowledge when the retrieved manuals don\u0027t contain the answer. Which change BEST reduces this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Increase the temperature so the model explores beyond the retrieved manual chunks.",
                            "textVi":  "Tăng temperature để mô hình khám phá ngoài các đoạn tài liệu được truy xuất."
                        },
                        {
                            "id":  "B",
                            "text":  "Instruct the model to answer only from the context and to say when it doesn\u0027t know.",
                            "textVi":  "Chỉ dẫn mô hình chỉ trả lời từ ngữ cảnh và nói rõ khi không biết."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove the retrieved context from the prompt so the model relies on its own training.",
                            "textVi":  "Bỏ ngữ cảnh truy xuất khỏi prompt để mô hình chỉ dựa vào kiến thức đã huấn luyện."
                        },
                        {
                            "id":  "D",
                            "text":  "Retrieve fewer chunks per question so the model has less context to choose from.",
                            "textVi":  "Truy xuất ít chunk hơn cho mỗi câu hỏi để mô hình có ít ngữ cảnh lựa chọn hơn."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Context-only instructions plus an explicit insufficient-evidence response reduce unsupported answers. They do not guarantee grounding; evaluate retrieval, citation support and resistance to injected instructions.",
        "explanationVi":  "Chỉ dẫn trả lời theo context và cho phép nói không đủ thông tin giúp giảm câu trả lời thiếu căn cứ. Vẫn cần đánh giá retrieval, dẫn nguồn và chống prompt injection; chỉ dẫn không bảo đảm loại bỏ hallucination. Bỏ context hoặc tăng temperature không khắc phục thiếu bằng chứng.",
        "sourceQuestion":  40,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3252s",
        "questionVi":  "Một chatbot RAG đôi khi trả lời bằng kiến thức tổng quát khi tài liệu truy xuất không có đáp án. Thay đổi nào giúp giảm điều này tốt nhất?"
    },
    {
        "id":  "GENL-P08-041",
        "domain":  "Software Development",
        "topic":  "Conversation history",
        "objective":  "4.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support chatbot forgets details the user gave earlier in a long conversation. What is the MOST likely cause?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "The temperature is too low, so the model cannot recall earlier messages.",
                            "textVi":  "Temperature quá thấp nên mô hình không nhớ lại tin nhắn trước."
                        },
                        {
                            "id":  "B",
                            "text":  "The embedding model was changed, so earlier messages were re-embedded.",
                            "textVi":  "Mô hình embedding đã thay đổi nên tin nhắn trước được nhúng lại."
                        },
                        {
                            "id":  "C",
                            "text":  "The history sent with each request was trimmed to fit the context window.",
                            "textVi":  "Lịch sử gửi cùng từng yêu cầu đã bị cắt bớt để vừa cửa sổ ngữ cảnh."
                        },
                        {
                            "id":  "D",
                            "text":  "The model updates its weights during the chat and overwrites older turns.",
                            "textVi":  "Mô hình cập nhật trọng số trong khi chat và ghi đè các lượt cũ."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "In a basic chatbot, the application supplies conversation state. Trimming or summarizing history to fit the context window can lose earlier details. Ordinary inference does not update model weights, and temperature is not a memory setting.",
        "explanationVi":  "Trong chatbot cơ bản, ứng dụng phải cung cấp lại lịch sử hoặc quản lý trạng thái. Lịch sử bị cắt/tóm tắt để vừa context có thể mất chi tiết cũ. Temperature không điều khiển bộ nhớ và inference thông thường không cập nhật weights từ hội thoại.",
        "sourceQuestion":  41,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3324s",
        "questionVi":  "Một chatbot hỗ trợ quên chi tiết người dùng đã cung cấp ở đầu hội thoại dài. Nguyên nhân nào có khả năng cao nhất?"
    },
    {
        "id":  "GENL-P08-042",
        "domain":  "Software Development",
        "topic":  "NIM API migration",
        "objective":  "4.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An application uses an OpenAI-compatible chat completion API. The target self-hosted NIM supports the same request fields, and authentication is already configured. What is the main minimum client change?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Rewrite the application in C++ because NIM accepts only gRPC binary calls.",
                            "textVi":  "Viết lại ứng dụng bằng C++ vì NIM chỉ nhận lời gọi nhị phân gRPC."
                        },
                        {
                            "id":  "B",
                            "text":  "Point the client\u0027s base URL at the NIM endpoint and set the NIM model name.",
                            "textVi":  "Trỏ base URL của client đến endpoint NIM và đặt tên mô hình NIM."
                        },
                        {
                            "id":  "C",
                            "text":  "Retrain the model locally so that NIM can load the application\u0027s weights.",
                            "textVi":  "Huấn luyện lại mô hình cục bộ để NIM có thể nạp trọng số ứng dụng."
                        },
                        {
                            "id":  "D",
                            "text":  "Replace the client with spaCy, which is the only library that can call NIM.",
                            "textVi":  "Thay client bằng spaCy vì đây là thư viện duy nhất gọi được NIM."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Given the stated compatibility and authentication assumptions, update the client base URL and requested model name. In a real migration also verify supported fields, streaming, tool calling, schemas, authentication and TLS.",
        "explanationVi":  "Nếu NIM hỗ trợ API/parameter ứng dụng dùng, thường đổi base_url và model là thay đổi chính. Kiểm tra authentication, TLS, schema, streaming, tool calling và tham số hỗ trợ; không khẳng định tương thích mọi API. Không cần retrain để đổi endpoint.",
        "sourceQuestion":  42,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3396s",
        "questionVi":  "Một ứng dụng dùng API chat completion tương thích OpenAI. NIM tự lưu trữ đích hỗ trợ cùng các trường yêu cầu, và xác thực đã được cấu hình. Thay đổi chính tối thiểu ở client là gì?"
    },
    {
        "id":  "GENL-P08-043",
        "domain":  "Software Development",
        "topic":  "Continuous batching",
        "objective":  "4.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An LLM endpoint has low GPU utilization because requests of different lengths wait for the whole batch to finish. Which serving technique addresses this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "In-flight (continuous) batching, which adds new requests as others finish.",
                            "textVi":  "In-flight batching (continuous batching), thêm yêu cầu mới khi các yêu cầu khác hoàn thành."
                        },
                        {
                            "id":  "B",
                            "text":  "Static batching with a larger fixed batch size and a longer waiting timeout.",
                            "textVi":  "Static batching với batch cố định lớn hơn và thời gian chờ gom batch dài hơn."
                        },
                        {
                            "id":  "C",
                            "text":  "Serving one request at a time so that no request ever waits for another.",
                            "textVi":  "Phục vụ từng yêu cầu một để không yêu cầu nào chờ yêu cầu khác."
                        },
                        {
                            "id":  "D",
                            "text":  "Disabling the KV cache so that every token is recomputed in every request.",
                            "textVi":  "Tắt KV cache để tính lại mọi token trong mọi yêu cầu."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Continuous batching schedules new requests as others complete, reducing idle batch slots in this scenario. Measure throughput and latency under representative load; low utilization can also arise from CPU or I/O bottlenecks.",
        "explanationVi":  "Continuous/in-flight batching thêm request mới khi request khác kết thúc, giảm khoảng trống so batch cố định trong tình huống này. Đo throughput và latency dưới tải đại diện; utilization thấp cũng có thể do CPU/I/O. Tắt KV cache gây tính lại, không giải quyết scheduling.",
        "sourceQuestion":  43,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3471s",
        "questionVi":  "Một endpoint LLM có mức sử dụng GPU thấp vì các yêu cầu dài ngắn khác nhau phải chờ cả batch kết thúc. Kỹ thuật phục vụ nào giải quyết tình huống này?"
    },
    {
        "id":  "GENL-P08-044",
        "domain":  "Software Development",
        "topic":  "Quantization evaluation",
        "objective":  "4.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team serves a model in FP16 and needs to cut memory use and cost while keeping accuracy acceptable. Which step should the associate try?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Convert the weights to FP32 so that each value uses more precise bits on the GPU.",
                            "textVi":  "Đổi trọng số sang FP32 để mỗi giá trị dùng nhiều bit chính xác hơn trên GPU."
                        },
                        {
                            "id":  "B",
                            "text":  "Turn off streaming so that each response is returned in a single larger block.",
                            "textVi":  "Tắt streaming để mỗi phản hồi được trả về trong một khối lớn."
                        },
                        {
                            "id":  "C",
                            "text":  "Raise the maximum context length so more requests are packed into each batch.",
                            "textVi":  "Tăng context length tối đa để đưa nhiều yêu cầu hơn vào từng batch."
                        },
                        {
                            "id":  "D",
                            "text":  "Quantize to FP8 or INT4 with TensorRT-LLM and re-check accuracy on an eval set.",
                            "textVi":  "Lượng tử hóa sang FP8 hoặc INT4 bằng TensorRT-LLM và đánh giá lại độ chính xác trên tập đánh giá."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Supported lower-precision formats can reduce weight memory and bandwidth demand. Re-evaluate quality, latency, throughput and total memory on compatible hardware and backends. KV cache and workspace remain separate memory costs.",
        "explanationVi":  "Precision thấp như FP8/INT4 có thể giảm bộ nhớ weights và băng thông; cần GPU/backend/model hỗ trợ và đánh giá lại chất lượng. Đo latency, throughput và tổng VRAM vì KV cache/workspace cũng đáng kể. FP32 tăng bộ nhớ; context dài thường tăng cache.",
        "sourceQuestion":  44,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3550s",
        "questionVi":  "Một nhóm phục vụ mô hình ở FP16, cần giảm bộ nhớ và chi phí nhưng giữ độ chính xác chấp nhận được. Nên thử bước nào?"
    },
    {
        "id":  "GENL-P08-045",
        "domain":  "Software Development",
        "topic":  "Prefill and decode",
        "objective":  "4.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "In LLM inference, which phase mainly determines time to first token, and which mainly determines the delay between later tokens?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Prefill determines time to first token; decode determines inter-token delay.",
                            "textVi":  "Prefill quyết định thời gian đến token đầu tiên; decode quyết định độ trễ giữa các token."
                        },
                        {
                            "id":  "B",
                            "text":  "Decode determines time to first token; prefill determines inter-token delay.",
                            "textVi":  "Decode quyết định thời gian đến token đầu tiên; prefill quyết định độ trễ giữa các token."
                        },
                        {
                            "id":  "C",
                            "text":  "Embedding lookup determines both, because it runs once for every output token.",
                            "textVi":  "Tra cứu embedding quyết định cả hai vì chạy một lần cho mỗi token đầu ra."
                        },
                        {
                            "id":  "D",
                            "text":  "Tokenization determines both, because the GPU waits for the tokenizer each time.",
                            "textVi":  "Tokenization quyết định cả hai vì GPU chờ tokenizer mỗi lần."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Prefill processes the prompt and contributes strongly to model-side TTFT; decode generates subsequent tokens and influences inter-token latency. End-to-end TTFT also includes queuing, networking and tokenization. Decode bottlenecks vary with workload and hardware.",
        "explanationVi":  "Khi chi phí ngoài model tương đương, prefill xử lý prompt và ảnh hưởng TTFT, decode sinh token tiếp theo và ảnh hưởng inter-token latency. TTFT end-to-end còn queue, network và tokenization; decode có thể bị giới hạn băng thông hoặc compute tùy workload/hardware.",
        "sourceQuestion":  45,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3632s",
        "questionVi":  "Trong suy luận LLM, giai đoạn nào chủ yếu quyết định thời gian đến token đầu tiên và giai đoạn nào chủ yếu quyết định độ trễ giữa các token tiếp theo?"
    },
    {
        "id":  "GENL-P08-046",
        "domain":  "Software Development",
        "topic":  "Triton model repository",
        "objective":  "4.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A team deploys a model with Triton Inference Server. Where does Triton expect the model files and their configuration?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "In a Weights and Biases project that Triton downloads at each call.",
                            "textVi":  "Trong dự án Weights and Biases mà Triton tải xuống ở mỗi lần gọi."
                        },
                        {
                            "id":  "B",
                            "text":  "Inside a Python notebook that Triton runs from top to bottom.",
                            "textVi":  "Trong notebook Python mà Triton chạy từ đầu đến cuối."
                        },
                        {
                            "id":  "C",
                            "text":  "In a model repository, using numbered model-version directories and a model-level config.pbtxt when explicit configuration is required.",
                            "textVi":  "Trong model repository, dùng thư mục phiên bản mô hình dạng số và config.pbtxt ở cấp mô hình khi cần cấu hình tường minh."
                        },
                        {
                            "id":  "D",
                            "text":  "In a vector database, with each layer stored as an embedding row.",
                            "textVi":  "Trong cơ sở dữ liệu vector, mỗi layer lưu thành một hàng embedding."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Triton loads artifacts from a model repository with numbered version subdirectories. A model-level config.pbtxt specifies configuration when needed; some backends can auto-generate supported minimal configuration, so hand-written configuration is not universally mandatory.",
        "explanationVi":  "Triton dùng model repository, thường mỗi model có thư mục tên model, thư mục version dạng số và config.pbtxt ở cấp model. Một số backend tự sinh cấu hình tối thiểu, nên config không luôn bắt buộc viết tay. Không lưu weights dưới dạng hàng embedding hay notebook chạy tuần tự.",
        "sourceQuestion":  46,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3704s",
        "questionVi":  "Một nhóm triển khai mô hình bằng Triton Inference Server. Triton yêu cầu đặt tệp mô hình và cấu hình ở đâu?"
    },
    {
        "id":  "GENL-P08-047",
        "domain":  "Software Development",
        "topic":  "DCGM Exporter",
        "objective":  "4.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate must watch GPU utilization, memory and temperature for a fleet of inference servers in Prometheus. Which tool should be used?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "scikit-learn\u0027s metrics module, which collects utilization from each GPU.",
                            "textVi":  "Module metrics của scikit-learn, thu thập mức sử dụng từng GPU."
                        },
                        {
                            "id":  "B",
                            "text":  "NVIDIA DCGM with its exporter, which publishes GPU metrics for Prometheus.",
                            "textVi":  "NVIDIA DCGM cùng exporter, công bố số liệu GPU cho Prometheus."
                        },
                        {
                            "id":  "C",
                            "text":  "The LoRA rank setting, which reports GPU temperature during model serving.",
                            "textVi":  "Thiết lập rank của LoRA, báo nhiệt độ GPU khi phục vụ mô hình."
                        },
                        {
                            "id":  "D",
                            "text":  "spaCy\u0027s pipeline profiler, which records GPU memory for every inference call.",
                            "textVi":  "Pipeline profiler của spaCy, ghi lại bộ nhớ GPU cho mỗi lần suy luận."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "DCGM Exporter exposes supported GPU telemetry for Prometheus, including utilization, memory and temperature. Configure metrics and scraping appropriately. LoRA rank and model-scoring libraries are not fleet hardware monitors.",
        "explanationVi":  "DCGM Exporter công bố telemetry GPU cho Prometheus, theo dõi utilization, bộ nhớ và nhiệt độ trên thiết bị hỗ trợ. Cần cấu hình exporter, metric và scrape phù hợp; LoRA rank và scikit-learn metrics không phải giám sát phần cứng.",
        "sourceQuestion":  47,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3779s",
        "questionVi":  "Một kỹ sư cần theo dõi mức sử dụng GPU, bộ nhớ và nhiệt độ cho nhiều inference server trong Prometheus. Nên dùng công cụ nào?"
    },
    {
        "id":  "GENL-P08-048",
        "domain":  "Software Development",
        "topic":  "Ingestion monitoring",
        "objective":  "4.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A nightly job adds new support articles to the RAG index. One night the job reports success, but answers about new products are missing. Which monitoring would have caught this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "A higher LLM temperature, which makes the chatbot mention products more often.",
                            "textVi":  "Temperature LLM cao hơn để chatbot đề cập sản phẩm thường xuyên hơn."
                        },
                        {
                            "id":  "B",
                            "text":  "A larger embedding dimension, so the job cannot silently skip new documents.",
                            "textVi":  "Embedding có số chiều lớn hơn để tác vụ không thể âm thầm bỏ qua tài liệu mới."
                        },
                        {
                            "id":  "C",
                            "text":  "Disabling the job\u0027s logs, so that only successful runs are kept for review.",
                            "textVi":  "Tắt log tác vụ để chỉ giữ các lần chạy thành công cho việc xem xét."
                        },
                        {
                            "id":  "D",
                            "text":  "Checks on row counts and new-document counts per run, with an alert on sudden drops.",
                            "textVi":  "Kiểm tra số hàng và số tài liệu mới mỗi lần chạy, cảnh báo khi giảm đột ngột."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Track expected versus actual new-document and chunk/vector counts, successful upserts and freshness watermarks with anomaly alerts. Complement counts with content checks and retrieval probes against the serving index; successful job exit status is insufficient.",
        "explanationVi":  "Theo dõi document mới/đã xử lý, chunk/vector upsert thành công và watermark độ mới, cảnh báo khi lệch dự kiến. Count phát hiện bỏ sót nhưng chưa bảo đảm nội dung đúng; bổ sung truy vấn kiểm tra index phục vụ. Job exit code thành công không đủ.",
        "sourceQuestion":  48,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3859s",
        "questionVi":  "Tác vụ hằng đêm thêm bài hỗ trợ mới vào chỉ mục RAG. Một đêm tác vụ báo thành công nhưng thiếu câu trả lời về sản phẩm mới. Cách giám sát nào có thể phát hiện tình trạng này?"
    },
    {
        "id":  "GENL-P08-049",
        "domain":  "Software Development",
        "topic":  "Robust endpoint clients",
        "objective":  "4.5",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "An associate writes a script that calls an LLM endpoint for 50,000 tickets. Which practice makes the script MOST robust?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use timeouts and retries with exponential backoff, and keep the API key out of code.",
                            "textVi":  "Dùng timeout và retry với thời gian chờ tăng theo hàm mũ (exponential backoff), đồng thời không để API key trong mã."
                        },
                        {
                            "id":  "B",
                            "text":  "Catch every exception silently so that the script never stops on a failed request.",
                            "textVi":  "Bắt mọi ngoại lệ và bỏ qua im lặng để script không dừng khi yêu cầu thất bại."
                        },
                        {
                            "id":  "C",
                            "text":  "Hard-code the API key in the script so that it never fails to authenticate in runs.",
                            "textVi":  "Ghi cứng API key trong script để các lần chạy không bao giờ lỗi xác thực."
                        },
                        {
                            "id":  "D",
                            "text":  "Send all 50,000 tickets in one request so that the endpoint only has to answer once.",
                            "textVi":  "Gửi cả 50.000 ticket trong một yêu cầu để endpoint chỉ phải trả lời một lần."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Use bounded retries with backoff/jitter for transient failures, sensible timeouts and secure secret configuration. Respect Retry-After where provided; do not retry permanent errors indefinitely. Record failures and progress, and avoid duplicate side effects on retries.",
        "explanationVi":  "Timeout và retry có giới hạn với exponential backoff/jitter cho lỗi tạm thời, tôn trọng Retry-After. Không retry vô hạn lỗi cấu hình/xác thực; lưu trạng thái để tiếp tục, tránh tác dụng phụ trùng. Secret dùng biến môi trường/secret manager; không hard-code hay nuốt lỗi im lặng.",
        "sourceQuestion":  49,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=3934s",
        "questionVi":  "Một kỹ sư viết script gọi endpoint LLM cho 50.000 ticket. Thực hành nào giúp script hoạt động vững chắc nhất?"
    },
    {
        "id":  "GENL-P08-050",
        "domain":  "Trustworthy AI",
        "topic":  "Transparency",
        "objective":  "5.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support chatbot shows the help articles it used under each answer so agents can check it. Which NVIDIA trustworthy AI principle does this MOST directly support?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Safety and security: the model is protected from malicious use.",
                            "textVi":  "An toàn và bảo mật: mô hình được bảo vệ trước việc sử dụng độc hại."
                        },
                        {
                            "id":  "B",
                            "text":  "Transparency: people can see why the model answered as it did.",
                            "textVi":  "Minh bạch: mọi người có thể thấy cơ sở của câu trả lời từ mô hình."
                        },
                        {
                            "id":  "C",
                            "text":  "Privacy: personal data is kept safe and used within the law.",
                            "textVi":  "Quyền riêng tư: dữ liệu cá nhân được bảo vệ và sử dụng đúng pháp luật."
                        },
                        {
                            "id":  "D",
                            "text":  "Nondiscrimination: unfair bias in the model\u0027s output is reduced.",
                            "textVi":  "Không phân biệt đối xử: giảm thiên lệch bất công trong đầu ra mô hình."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Source references improve transparency by making supporting evidence inspectable. They must support the claim; citations do not expose all internal model decisions or independently guarantee safety, privacy or fairness.",
        "explanationVi":  "Dẫn nguồn hỗ trợ transparency vì người dùng kiểm tra được bằng chứng. Citation phải trỏ đúng và hỗ trợ kết luận; không bộc lộ đầy đủ cơ chế bên trong model hoặc tự bảo đảm privacy, fairness và an toàn.",
        "sourceQuestion":  50,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4042s",
        "questionVi":  "Một chatbot hỗ trợ hiển thị các bài hướng dẫn đã dùng dưới mỗi câu trả lời để nhân viên kiểm tra. Điều này trực tiếp hỗ trợ nguyên tắc AI đáng tin cậy nào của NVIDIA nhất?"
    },
    {
        "id":  "GENL-P08-051",
        "domain":  "Trustworthy AI",
        "topic":  "NIST AI RMF",
        "objective":  "5.1",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A manager asks which four functions make up the core of the NIST AI Risk Management Framework. Which answer is CORRECT?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Identify, Protect, Detect and Run.",
                            "textVi":  "Identify, Protect, Detect và Run — Nhận diện, Bảo vệ, Phát hiện và Vận hành."
                        },
                        {
                            "id":  "B",
                            "text":  "Plan, Build, Test and Release.",
                            "textVi":  "Plan, Build, Test và Release — Lập kế hoạch, Xây dựng, Kiểm thử và Phát hành."
                        },
                        {
                            "id":  "C",
                            "text":  "Govern, Map, Measure and Manage.",
                            "textVi":  "Govern, Map, Measure và Manage — Quản trị, Lập bản đồ bối cảnh, Đo lường và Quản lý."
                        },
                        {
                            "id":  "D",
                            "text":  "Collect, Clean, Train and Deploy.",
                            "textVi":  "Collect, Clean, Train và Deploy — Thu thập, Làm sạch, Huấn luyện và Triển khai."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "The AI RMF Core functions are Govern, Map, Measure and Manage. They interact throughout the AI lifecycle rather than forming a mandatory linear sequence.",
        "explanationVi":  "Bốn chức năng NIST AI RMF là Govern, Map, Measure, Manage. Chúng liên kết xuyên vòng đời, không nhất thiết là bốn bước tuyến tính. Các bộ từ còn lại không phải bốn chức năng AI RMF.",
        "sourceQuestion":  51,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4115s",
        "questionVi":  "Quản lý hỏi bốn chức năng cốt lõi của Khung quản lý rủi ro AI NIST (AI RMF) là gì. Đáp án nào đúng?"
    },
    {
        "id":  "GENL-P08-052",
        "domain":  "Trustworthy AI",
        "topic":  "Training data permissions",
        "objective":  "5.2",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A company wants to use recorded support chats to fine-tune a model. The chats were collected only to resolve customer issues. What is the MOST appropriate step?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Publish the chats as an open dataset so customers can see how they are used.",
                            "textVi":  "Công bố các cuộc chat thành dữ liệu mở để khách hàng thấy chúng được sử dụng ra sao."
                        },
                        {
                            "id":  "B",
                            "text":  "Train on the chats now and ask customers for permission after the launch.",
                            "textVi":  "Huấn luyện ngay và xin phép khách hàng sau khi ra mắt."
                        },
                        {
                            "id":  "C",
                            "text":  "Use the chats as they are, because the customers agreed to talk to support.",
                            "textVi":  "Dùng nguyên trạng vì khách hàng đã đồng ý nói chuyện với bộ phận hỗ trợ."
                        },
                        {
                            "id":  "D",
                            "text":  "Check that consent covers training, and remove or mask personal data first.",
                            "textVi":  "Kiểm tra sự đồng ý có bao gồm mục đích huấn luyện không, đồng thời loại bỏ hoặc che dữ liệu cá nhân trước."
                        }
                    ],
        "correctAnswers":  [
                               "D"
                           ],
        "explanation":  "Check that the training purpose is permitted under applicable consent, other legal bases and organizational policy, and minimize or mask personal information before processing. Support participation is not blanket training permission; masking alone does not guarantee anonymization.",
        "explanationVi":  "Kiểm tra quyền dùng dữ liệu huấn luyện, gồm consent khi được yêu cầu hoặc cơ sở pháp lý/chính sách áp dụng; tối thiểu hóa và loại/mask dữ liệu cá nhân trước xử lý. Đồng ý nhận hỗ trợ không mặc nhiên cho phép training. Masking không tự bảo đảm ẩn danh hay mọi nghĩa vụ.",
        "sourceQuestion":  52,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4180s",
        "questionVi":  "Một công ty muốn dùng bản ghi chat hỗ trợ để fine-tune mô hình. Các cuộc chat ban đầu chỉ được thu thập để giải quyết vấn đề khách hàng. Bước nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-053",
        "domain":  "Trustworthy AI",
        "topic":  "NeMo Guardrails",
        "objective":  "5.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A company wants its support chatbot to refuse off-topic requests, block jailbreak attempts and mask personal data in responses. Which NVIDIA tool is designed for this?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "NeMo Guardrails, with input and output rails configured for the bot.",
                            "textVi":  "NeMo Guardrails, cấu hình input rail và output rail cho chatbot."
                        },
                        {
                            "id":  "B",
                            "text":  "NeMo Curator, with deduplication applied to each live user message.",
                            "textVi":  "NeMo Curator, áp dụng loại trùng cho từng tin nhắn trực tiếp của người dùng."
                        },
                        {
                            "id":  "C",
                            "text":  "RAPIDS cuDF, with Data Frame filters applied to each chatbot response.",
                            "textVi":  "RAPIDS cuDF, áp bộ lọc DataFrame lên từng phản hồi chatbot."
                        },
                        {
                            "id":  "D",
                            "text":  "TensorRT, with INT8 calibration to remove unsafe tokens from replies.",
                            "textVi":  "TensorRT, dùng hiệu chuẩn INT8 để loại token không an toàn khỏi phản hồi."
                        }
                    ],
        "correctAnswers":  [
                               "A"
                           ],
        "explanation":  "Configured NeMo Guardrails rails and detector integrations support topic controls, jailbreak detection and PII masking. Configure relevant integrations and evaluate failure rates; no rail guarantees complete protection. Dataset preparation and quantization do not substitute for these controls.",
        "explanationVi":  "NeMo Guardrails hỗ trợ cấu hình input/output rails và tích hợp detector cho topic control, jailbreak, PII. Cần bật rail/dịch vụ và kiểm thử false positive/negative; chỉ cài thư viện không tự chặn mọi tấn công. Curator, cuDF và quantization không thay lớp kiểm soát này.",
        "sourceQuestion":  53,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4252s",
        "questionVi":  "Một công ty muốn chatbot hỗ trợ từ chối yêu cầu ngoài chủ đề, chặn nỗ lực jailbreak và che dữ liệu cá nhân trong phản hồi. Công cụ NVIDIA nào được thiết kế cho việc này?"
    },
    {
        "id":  "GENL-P08-054",
        "domain":  "Trustworthy AI",
        "topic":  "Federated learning",
        "objective":  "5.3",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "Several hospitals want to improve a shared support-triage model without moving their patient messages off their own sites. Which technology fits BEST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Exporting all the messages to a public benchmark.",
                            "textVi":  "Xuất mọi tin nhắn lên một benchmark công khai."
                        },
                        {
                            "id":  "B",
                            "text":  "A higher sampling temperature during inference.",
                            "textVi":  "Tăng temperature lấy mẫu khi suy luận."
                        },
                        {
                            "id":  "C",
                            "text":  "Federated learning, for example with NVIDIA FLARE.",
                            "textVi":  "Học liên kết (federated learning), chẳng hạn với NVIDIA FLARE."
                        },
                        {
                            "id":  "D",
                            "text":  "A single central data lake holding every message.",
                            "textVi":  "Một data lake tập trung duy nhất chứa mọi tin nhắn."
                        }
                    ],
        "correctAnswers":  [
                               "C"
                           ],
        "explanation":  "Federated learning, supported by NVIDIA FLARE, trains across sites without centralizing raw messages. Shared updates can still leak information; consider access control, secure aggregation and differential privacy according to the threat model.",
        "explanationVi":  "Federated learning như NVIDIA FLARE huấn luyện tại các site, chia sẻ cập nhật thay vì gom dữ liệu thô. Cập nhật vẫn có thể rò rỉ thông tin; cần xác thực, kiểm soát truy cập, cân nhắc secure aggregation/differential privacy theo threat model. Dữ liệu thô ở lại không bảo đảm privacy tuyệt đối.",
        "sourceQuestion":  54,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4332s",
        "questionVi":  "Nhiều bệnh viện muốn cải thiện mô hình phân loại ưu tiên hỗ trợ dùng chung mà không chuyển tin nhắn bệnh nhân ra khỏi cơ sở của mình. Công nghệ nào phù hợp nhất?"
    },
    {
        "id":  "GENL-P08-055",
        "domain":  "Trustworthy AI",
        "topic":  "Group-level evaluation",
        "objective":  "5.4",
        "difficulty":  "intermediate",
        "type":  "single",
        "question":  "A support-routing model has good overall accuracy, but customers who write in non-native English are misrouted far more often. What should the team do FIRST?",
        "options":  [
                        {
                            "id":  "A",
                            "text":  "Use a larger model, because model size alone removes bias in routing decisions.",
                            "textVi":  "Dùng mô hình lớn hơn vì riêng kích thước mô hình đã loại bỏ thiên lệch trong quyết định định tuyến."
                        },
                        {
                            "id":  "B",
                            "text":  "Measure performance per group and add representative examples for that group.",
                            "textVi":  "Đo hiệu năng theo từng nhóm và bổ sung ví dụ đại diện cho nhóm đó."
                        },
                        {
                            "id":  "C",
                            "text":  "Remove the language field, which guarantees the model treats everyone equally.",
                            "textVi":  "Bỏ trường ngôn ngữ để bảo đảm mô hình đối xử bình đẳng với mọi người."
                        },
                        {
                            "id":  "D",
                            "text":  "Report the overall accuracy only, because it shows the model performs well.",
                            "textVi":  "Chỉ báo cáo accuracy tổng thể vì chỉ số này cho thấy mô hình hoạt động tốt."
                        }
                    ],
        "correctAnswers":  [
                               "B"
                           ],
        "explanation":  "Measure errors by language group, investigate labels and representation, add suitable representative examples and re-evaluate on held-out data. Overall accuracy and removing the language field can hide disparities; neither a larger model nor more data alone guarantees fairness.",
        "explanationVi":  "Đo precision/recall/F1 hoặc misrouting theo nhóm ngôn ngữ, kiểm tra tính đại diện, bổ sung dữ liệu phù hợp và đánh giá lại trên holdout. Rà nhãn và nguyên nhân sai; thêm dữ liệu không bảo đảm xóa mọi bias. Accuracy tổng và bỏ trường ngôn ngữ có thể che chênh lệch.",
        "sourceQuestion":  55,
        "sourceUrl":  "https://www.youtube.com/watch?v=009gsmDn99U\u0026t=4395s",
        "questionVi":  "Mô hình định tuyến hỗ trợ đạt accuracy tổng thể tốt nhưng khách hàng viết tiếng Anh không phải tiếng mẹ đẻ bị định tuyến sai thường xuyên hơn nhiều. Nhóm nên làm gì trước tiên?"
    }
];
