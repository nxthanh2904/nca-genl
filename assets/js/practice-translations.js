// English translations of Section 3 in docs/exams/NCA_GENL_Exam_Guide_and_Tips.md.
// Answer keys and Vietnamese explanations are read from the Markdown via DOCS_DATA.
const QUICK_PRACTICE_EN = {
    1: {
        prompt: 'During distributed LLM training across 32 DGX H100 servers, which technology allows a GPU on server A to transfer data directly to or from GPU VRAM on server B over InfiniBand/RoCE without staging the data in CPU system RAM?',
        options: ['GPUDirect Storage (GDS)', 'GPUDirect RDMA', 'CUDA Pinned Memory Pooling', 'NVIDIA Multi-Instance GPU (MIG)']
    },
    2: {
        prompt: 'A single LLM layer is too large to fit in one GPU. An engineer splits the weight matrices within that layer across GPUs connected by NVLink/NVSwitch in the same server. Which parallelism strategy is this?',
        options: ['Distributed Data Parallelism (DDP)', 'Pipeline Parallelism (Inter-layer)', 'Tensor Parallelism (Intra-layer)', 'Independent Sequence Parallelism without weight partitioning']
    },
    3: {
        prompt: 'A data scientist has unlabeled customer data with 800 continuous numerical features and wants to reduce it to 20 orthogonal components while retaining as much variance as possible. Which technique should be used?',
        options: ['K-Means Clustering', 'DBSCAN', 'L2 Ridge Regularization', 'Principal Component Analysis (PCA)']
    },
    4: {
        prompt: 'Which statement most accurately distinguishes Bagging (such as Random Forest) from Boosting (such as XGBoost / Gradient Boosting)?',
        options: ['Bagging trains independent trees in parallel on bootstrap samples to reduce variance; Boosting trains trees sequentially to correct preceding residual errors and reduce bias.', 'Bagging trains trees sequentially to reduce bias; Boosting trains independent trees in parallel to reduce variance.', 'Bagging only supports binary classification; Boosting only supports unlabeled dimensionality reduction.', 'Bagging eliminates the need for validation; Boosting can never overfit, even with an unlimited number of trees.']
    },
    5: {
        prompt: 'Why do Transformers use GPU parallel matrix computation more effectively than RNNs/LSTMs when training on long text sequences?',
        options: ['Transformers discard all token position information and do not require backpropagation.', 'During training, self-attention replaces the RNN dependency on the previous hidden state, allowing simultaneous computation across all known token positions.', 'Standard self-attention has only linear computational complexity O(N) in sequence length N.', 'Transformers generate all output tokens in one forward pass during both training and autoregressive inference.']
    },
    6: {
        prompt: 'What is the fundamental difference between Word2Vec CBOW (Continuous Bag of Words) and Skip-gram?',
        options: ['CBOW creates context-dependent vectors like BERT, whereas Skip-gram creates static vectors.', 'CBOW predicts surrounding context from the center word; Skip-gram predicts the center word from surrounding context.', 'CBOW predicts the center word from surrounding context; Skip-gram predicts surrounding context from the center word.', 'CBOW applies SVD to a global co-occurrence matrix; Skip-gram only counts TF-IDF frequencies.']
    },
    7: {
        prompt: 'In scaled dot-product self-attention, how are attention weights computed before multiplication by the Value matrix V?',
        options: ['Compute Q times the transpose of V, divide by sequence length T, then apply ReLU.', 'Add Q and K, normalize with BatchNorm, then apply Sigmoid.', 'Compute K times the transpose of V, divide by the square root of the number of layers, then apply Tanh.', 'Compute Q times the transpose of K, divide by the square root of the key dimension, add a mask if needed, then apply Softmax.']
    },
    8: {
        prompt: 'Why do modern Transformers typically use LayerNorm or RMSNorm instead of BatchNorm?',
        options: ['They normalize across feature dimensions for each token independently, without relying on batch statistics, supporting variable sequence lengths and autoregressive inference.', 'They automatically prune 50% of network weights like 2:4 pruning.', 'BatchNorm can only run on CPUs and has no CUDA GPU kernels.', 'They completely eliminate the need for residual connections in deep networks.']
    },
    9: {
        prompt: 'What happens during reverse diffusion when a latent diffusion model such as Stable Diffusion generates an image from text?',
        options: ['The VAE encoder progressively adds Gaussian noise to an original image in pixel space until it becomes white noise.', 'A discriminator competes with a generator in a single step to classify real and fake images.', 'A denoising network (U-Net or DiT) iteratively removes noise from a random latent tensor, conditioned on text through cross-attention, before a VAE decoder produces the image.', 'An autoregressive model predicts RGB pixels one by one from the top left to the bottom right using a causal mask.']
    },
    10: {
        prompt: 'An e-commerce company needs an assistant to answer questions about inventory and promotions that change hourly, cite original sources, and avoid constantly retraining model weights. Which architecture fits best?',
        options: ['Continually pretrain the LLM on the entire SQL database every hour.', 'Use DPO to memorize inventory tables in model weights.', 'Use Retrieval-Augmented Generation (RAG) with vector/hybrid search to retrieve current information and insert it into the prompt with source metadata.', 'Distill a 70B model into an 8B model every day.']
    },
    11: {
        prompt: 'What is the core difference between ONNX and NVIDIA TensorRT in deep learning deployment?',
        options: ['ONNX is a proprietary Hopper-only kernel compiler; TensorRT is a tabular storage format replacing Parquet.', 'ONNX is an open intermediate computational graph format for interoperability; TensorRT is an NVIDIA GPU inference optimization SDK/compiler using techniques such as layer fusion, kernel tuning, and quantization.', 'ONNX supports only scikit-learn decision trees; TensorRT is used only for pretraining.', 'A compiled TensorRT engine can run directly on any GPU architecture without rebuilding.']
    },
    12: {
        prompt: 'Which statement correctly describes NVIDIA Triton Inference Server in production?',
        options: ['It is a distributed training library replacing Megatron-LM and supports only FTP.', 'It only serves TensorRT GPU models and rejects ONNX, PyTorch, and CPU Python backends.', 'It requires a separate physical server for every model and cannot chain models into ensembles.', 'It serves multiple supported frameworks/backends on GPUs and CPUs, exposes HTTP/REST and gRPC interfaces, and improves throughput with dynamic batching and concurrent model execution.']
    },
    13: {
        prompt: 'A development team wants to self-host an LLM on Kubernetes without packaging its inference runtime or building its API layer from scratch. Which NVIDIA offering supplies optimized model containers with OpenAI-compatible REST endpoints for supported models?',
        options: ['NVIDIA NIM (NVIDIA Inference Microservices)', 'NVIDIA NeMo Curator', 'NVIDIA Base Command Manager', 'NVIDIA NCCL']
    },
    14: {
        prompt: 'When serving concurrent LLM users with TensorRT-LLM, which technique removes completed sequences and admits queued requests at each iteration without waiting for longer sequences in the same batch to finish?',
        options: ['Static request-level batching', 'In-Flight Batching (Continuous / Iteration-level Batching)', 'Post-Training Quantization (PTQ)', 'Gradient Accumulation']
    },
    15: {
        prompt: 'Which component automates deployment and lifecycle management of the NVIDIA GPU software stack on Kubernetes, including drivers, Container Toolkit, Device Plugin, MIG Manager, and DCGM monitoring exporter?',
        options: ['Only the nvidia-smi utility on a personal workstation', 'The RAPIDS cuDF DataFrame library', 'NVIDIA Garak security testing', 'NVIDIA GPU Operator']
    },
    16: {
        prompt: 'Engineers want to quickly prototype an application that extracts people, organizations, locations, and monetary amounts from contracts, obtain early user feedback, and iterate. Which development approach and NLP task fit best?',
        options: ['Rigid sequential Waterfall and Machine Translation', 'Big Design Up Front (BDUF) and unlabeled K-Means clustering', 'Rapid Application Development (RAD) and Named Entity Recognition (NER)', 'End-of-project black-box testing and LDA topic modeling']
    },
    17: {
        prompt: 'A team evaluates abstractive summaries of long reports and wants to measure both lexical coverage and semantic similarity using contextual token representations. Which pair of metrics fits best?',
        options: ['ROUGE (ROUGE-1, ROUGE-2, ROUGE-L) and BERTScore (precision, recall, F1 on contextual token embeddings)', 'Mean Squared Error (MSE) and R-squared', 'Silhouette Score and Davies-Bouldin Index', 'Word Error Rate (WER) and Intersection over Union (IoU)']
    },
    18: {
        prompt: 'An engineer uses an LLM to translate natural-language questions into SQL, with application-level SQL syntax validation. Which decoding setting best reduces random variation between calls?',
        options: ['Set Temperature to 1.6 and Top-K to 200 to encourage creative SQL.', 'Keep Temperature at 1.0 and disable self-attention in the final layers.', 'Set Repetition Penalty to 5.0 to prohibit repeated SQL keywords such as SELECT, FROM, and WHERE.', 'Set Temperature to 0 or near 0 (greedy decoding) to favor the highest-probability token at each step.']
    },
    19: {
        prompt: 'Which sampling method adapts the number of candidate tokens at each step by keeping the smallest set, sorted by descending probability, whose cumulative probability reaches a threshold such as P = 0.90?',
        options: ['Top-K sampling with fixed K', 'Beam search with fixed beam width', 'Top-P (Nucleus) sampling', 'Temperature scaling without truncating the distribution']
    },
    20: {
        prompt: 'Why does LoRA fine-tuning of a 70B LLM greatly reduce memory needed for gradients and AdamW optimizer states compared with full fine-tuning?',
        options: ['LoRA quantizes all gradients to 1 bit and does not use backpropagation.', 'LoRA freezes base weights W0 and trains only low-rank update matrices at target layers, so the frozen weights require no trainable gradients or optimizer states.', 'LoRA deletes all Transformer feed-forward layers during fine-tuning.', 'LoRA automatically stores every optimizer state on network NFS disks without using system or GPU memory.']
    },
    21: {
        prompt: 'An engineer applies post-training quantization (PTQ) to convert model weights from FP32 to INT8 for inference. Which statement best describes its effect?',
        options: ['Quantized weight storage falls by roughly 4 times (4 bytes to 1 byte per parameter); supported INT8 kernels can improve throughput, with accuracy impact depending on calibration and the model.', 'PTQ requires retraining the entire model from scratch for weeks using fake-quantization nodes.', 'Converting FP32 to INT8 increases numerical dynamic range by 4 times.', 'PTQ removes three quarters of Transformer layers while keeping each parameter at 32 bits.']
    },
    22: {
        prompt: 'After supervised fine-tuning, what technical advantage does Direct Preference Optimization (DPO) offer over traditional RLHF using PPO for human-preference alignment?',
        options: ['DPO needs no chosen/rejected response pairs.', 'DPO requires four full models (Actor, Critic, Reward, Reference) simultaneously and therefore more GPUs than PPO.', 'DPO replaces both pretraining and supervised fine-tuning.', 'DPO reformulates a KL-constrained reward optimization objective as a direct loss on prompt/chosen/rejected pairs, avoiding a separate reward model and the PPO reinforcement learning loop.']
    },
    23: {
        prompt: 'A first-stage X-ray disease screening dataset contains 98% healthy cases and 2% disease cases. The goal is to minimize missed patients (false negatives) within acceptable false-alarm limits. Which metric should be prioritized over accuracy?',
        options: ['Maximize specificity and monitor only MSE.', 'Optimize precision to 100% by setting a 0.99 threshold regardless of missed patients.', 'Prioritize recall (sensitivity = TP / (TP + FN)), while monitoring PR-AUC / F1 to manage false positives sent for follow-up.', 'Use the arithmetic mean of accuracy and Pearson correlation.']
    },
    24: {
        prompt: 'A data science team uses Pandas for DataFrames, scikit-learn for classical ML, and NetworkX for graph analysis on CPUs. Which RAPIDS libraries correspond to these three tools for GPU acceleration, in that order?',
        options: ['cuDF, cuML, and cuGraph', 'cuPy, TensorRT, and Triton', 'cuIO, NeMo Curator, and NCCL', 'cuBLAS, cuDNN, and cuVS']
    },
    25: {
        prompt: 'Before training or RAG indexing, an engineer must detect and redact structured strings such as email addresses, 12-digit identity numbers, phone numbers, and simple HTML tag patterns across millions of documents with minimal computation. Which method best fits this pattern-matching step?',
        options: ['Call a 70B decoder-only LLM with chain-of-thought for each line.', 'Use regular expressions (Regex) to match defined character patterns.', 'Apply PCA to a word-frequency table.', 'Use stemming to remove suffixes from all digits and email addresses.']
    },
    26: {
        prompt: 'After an economic shock, a bank sees little change in applicant demographics P(X), but customers with the same income and credit score now default more often. What is this change in P(Y | X) called?',
        options: ['Pure covariate shift / data drift affecting only P(X)', 'Catastrophic forgetting during fine-tuning', 'Internal covariate shift between hidden layers in a forward pass', 'Concept drift: a change in the real relationship between inputs X and target Y']
    },
    27: {
        prompt: 'A healthcare organization uses cloud GPUs and needs to protect the confidentiality and integrity of medical data and model weights during computation (data in use) against unauthorized host OS or hypervisor access under a defined threat model. Which NVIDIA hardware technology fits?',
        options: ['NVIDIA Confidential Computing with a hardware-based TEE on supported Hopper/Blackwell GPUs', 'Default NVIDIA MIG without memory encryption', 'NVIDIA GPUDirect Storage (GDS)', 'Differential privacy that only adds noise to the final text response']
    },
    28: {
        prompt: 'In NeMo Guardrails, why can an embedding classifier comparing inputs with canonical forms be preferable to rigid keyword matching or a large LLM call for every off-topic check?',
        options: ['It requires no numerical vector conversion and uses no memory.', 'Embeddings capture semantic similarity despite synonyms or paraphrases and can offer low latency and lower cost than a large LLM call.', 'It automatically updates the main LLM weights after each blocked question.', 'It prevents all hardware vulnerabilities in GPU drivers.']
    },
    29: {
        prompt: 'An enterprise assistant reads incoming email to summarize it. An attacker sends an external email with hidden instructions to locate financial reports and forward them outside the company. The assistant follows those instructions. What attack occurred?',
        options: ['Direct prompt injection typed by the user into chat', 'Training data poisoning during pretraining', 'Indirect prompt injection through external content retrieved into context', 'Model inversion to recover training data from gradients']
    },
    30: {
        prompt: 'Match these trustworthy AI requirements to the correct solutions: (1) Explain feature contributions and track data provenance; (2) Reduce bias against underrepresented demographic groups; (3) Proactively probe LLM vulnerabilities with automated adversarial tests before production.',
        options: ['(1) Post-training quantization; (2) Layer normalization; (3) Dynamic batching.', '(1) Data augmentation; (2) Automated red teaming; (3) SHAP / LIME.', '(1) NeMo Curator deduplication; (2) Early stopping; (3) PagedAttention.', '(1) SHAP / LIME and data lineage; (2) Diverse datasets, re-weighting, and counterfactual augmentation; (3) Automated red teaming such as NVIDIA Garak.']
    }
};

// Vietnamese explanations for docs/exams/nca-genl-practice-01.json, keyed by stable source ID.
// These translations are used only in instant practice; the timed exam stays English.
const PRACTICE_01_EXPLANATIONS_VI = {
    'GENL-P01-001': 'Đây là học có giám sát vì mỗi tin nhắn có nhãn ý định do con người gán. Học tăng cường dùng phần thưởng; học không giám sát tìm cấu trúc không cần nhãn; học tự giám sát tạo mục tiêu từ chính dữ liệu.',
    'GENL-P01-002': 'K-means nhóm các khách hàng tương đồng mà không cần nhãn có sẵn. Phân loại có giám sát và Logistic Regression cần nhãn; Linear Regression dự đoán giá trị liên tục.',
    'GENL-P01-003': 'Dự đoán token tiếp theo là học tự giám sát: văn bản tự cung cấp token mục tiêu. Không có nhãn do người gán hay vòng tương tác nhận thưởng; đây cũng không phải phân cụm.',
    'GENL-P01-004': 'Causal attention mask chặn truy cập token tương lai khi huấn luyện decoder. Embedding biểu diễn token, LayerNorm chuẩn hóa kích hoạt, còn phép chiếu đầu ra tạo logits từ vựng.',
    'GENL-P01-005': 'Embedding có thể đặt các văn bản gần nghĩa gần nhau trong không gian vector, vượt qua giới hạn khớp từ khóa. Chúng không đảm bảo khôi phục nguyên văn hay vector giống hệt cho mọi câu diễn đạt lại; vẫn cần độ đo tương đồng.',
    'GENL-P01-006': 'RAG truy xuất chính sách mới và đưa vào prompt lúc suy luận, không cần cập nhật trọng số. Tăng số epoch, kích thước từ vựng hay temperature không tự cung cấp chính sách mới.',
    'GENL-P01-007': 'Đưa ba ví dụ có nhãn vào ngữ cảnh là few-shot prompting. Zero-shot không có ví dụ; fine-tuning cập nhật tham số; distillation huấn luyện mô hình học sinh từ mô hình giáo viên.',
    'GENL-P01-008': 'LoRA đóng băng phần lớn mô hình nền và chỉ học các ma trận cập nhật hạng thấp, giảm số tham số cần huấn luyện. Chunking là chia tài liệu; greedy decoding là cách chọn token, không phải cách thích nghi trọng số.',
    'GENL-P01-009': 'K-fold đánh giá qua nhiều cách chia train/validation, giảm phụ thuộc vào một lần chia. Mỗi fold vẫn phải huấn luyện, không đảm bảo hết overfitting, và tập test cuối cùng phải được giữ riêng.',
    'GENL-P01-010': 'Decoder-only Transformer với causal self-attention sinh token tiếp theo dựa trên các token trước. Encoder hai chiều phù hợp biểu diễn/đọc hiểu; K-means và PCA không phải kiến trúc sinh văn bản tự hồi quy.',
    'GENL-P01-011': 'Token ID là mã rời rạc chỉ mục từ vựng; phép tra bảng embedding ánh xạ mã này sang vector số thực. Embedding không phải chuỗi văn bản gốc và ID không phải phân phối xác suất.',
    'GENL-P01-012': 'Schema với bốn trường cụ thể và ví dụ JSON hợp lệ giúp mô hình hiểu định dạng mong muốn. Tăng batch size không sửa prompt; bỏ tên trường hoặc tăng temperature làm giảm khả năng tuân thủ. Khi triển khai vẫn cần kiểm tra schema.',
    'GENL-P01-013': 'Giảm temperature thường làm phân phối tập trung hơn vào token có điểm cao. Thao tác này không mở rộng cửa sổ ngữ cảnh, không cập nhật trọng số và không bảo đảm đúng sự thật.',
    'GENL-P01-014': 'Cross-entropy cho token tiếp theo phạt mô hình khi gán xác suất thấp cho token thực tế. BLEU là độ đo đánh giá, không phải hàm mất mát token khả vi tiêu chuẩn; MAE trên ID và Silhouette không phù hợp mục tiêu này.',
    'GENL-P01-015': 'Retriever đã tìm đúng nguồn, nên cần kiểm tra prompt sinh và khả năng bám sát bằng chứng của generator. Đổi embedding, tăng số chiều hoặc xóa chỉ mục không trực tiếp giải quyết việc bỏ qua nguồn đã truy xuất.',
    'GENL-P01-016': 'cuDF cung cấp thao tác DataFrame trên GPU. spaCy xử lý NLP; TensorRT tối ưu suy luận; cuML cung cấp thuật toán học máy, không phải giao diện DataFrame chính.',
    'GENL-P01-017': 'cuML cung cấp các thuật toán ML tăng tốc GPU, gồm các tác vụ phân cụm tương thích. cuDF xử lý bảng, Triton phục vụ suy luận, ONNX là định dạng trao đổi mô hình.',
    'GENL-P01-018': 'ONNX biểu diễn mô hình theo đồ thị chuẩn, giúp runtime và engine tương thích nhập mô hình được hỗ trợ. Hai lợi ích là khả năng tương tác và tính di động; không bảo đảm cùng tốc độ trên mọi thiết bị, xóa mọi sai số số học hay tự thu thập nhãn.',
    'GENL-P01-019': 'Operator fusion gộp các phép toán tương thích, giảm lưu tensor trung gian và chi phí thực thi. Gán nhãn sở thích và bỏ mẫu ngẫu nhiên liên quan dữ liệu/huấn luyện; tăng dropout khi suy luận không phải tối ưu này.',
    'GENL-P01-020': 'Triton Inference Server phục vụ mô hình qua nhiều backend được hỗ trợ trong một dịch vụ suy luận. NumPy là thư viện mảng; cuDF và cuML chủ yếu phục vụ xử lý dữ liệu và học máy.',
    'GENL-P01-021': 'NVIDIA NIM đóng gói mô hình được hỗ trợ cùng ngăn xếp suy luận để triển khai dịch vụ. spaCy, cuGraph và cuDF lần lượt phục vụ NLP, phân tích đồ thị và xử lý bảng.',
    'GENL-P01-022': 'spaCy cung cấp các thành phần pipeline NLP như tách token, gán nhãn ngôn ngữ và nhận diện thực thể. Matplotlib vẽ biểu đồ; cuDF xử lý bảng; NumPy tính toán mảng.',
    'GENL-P01-023': 'Cần liên kết embedding với nội dung tài liệu hoặc metadata nguồn: vector giúp tìm bản ghi liên quan, metadata giúp dẫn nguồn. Chỉ lưu mức sử dụng GPU, từ vựng hay training loss không đáp ứng truy xuất có nguồn.',
    'GENL-P01-024': 'Mô hình embedding mới tạo không gian vector khác, nên phải nhúng lại tài liệu và truy vấn bằng các mô hình tương thích, rồi đánh giá chất lượng trên truy vấn đại diện. Thêm số 0, giữ nguyên vector cũ hoặc đổi temperature không bảo đảm tương thích.',
    'GENL-P01-025': 'Time to first token, độ trễ yêu cầu và tỷ lệ lỗi phản ánh khả năng phản hồi và độ tin cậy của dịch vụ. Số mẫu huấn luyện, số file mã nguồn hay kích thước từ vựng không trực tiếp đo trải nghiệm tương tác.',
    'GENL-P01-026': 'Batch lớn có thể tăng hiệu suất sử dụng GPU và thông lượng nhưng tăng thời gian chờ gom lô hoặc bộ nhớ. Không có bảo đảm bộ nhớ giảm, độ chính xác tăng gấp đôi hay thông lượng và độ trễ luôn cùng cải thiện.',
    'GENL-P01-027': 'Thử lại có giới hạn, giãn thời gian chờ (backoff) và timeout giúp xử lý lỗi tạm thời mà tránh bão retry. Lặp vô hạn không chờ gây tải thêm; huấn luyện lại hoặc báo thành công dù lỗi không phù hợp.',
    'GENL-P01-028': 'Tập test giữ riêng chỉ dùng cho đánh giá cuối sau khi chọn siêu tham số. Train dùng để học, validation dùng để lựa chọn; dùng test trong lựa chọn làm sai lệch ước lượng chất lượng cuối.',
    'GENL-P01-029': 'Training loss giảm nhưng validation loss tăng là dấu hiệu overfitting: mô hình khớp tập train tốt hơn nhưng tổng quát hóa kém hơn. Underfitting thường có lỗi cao ở cả hai tập; dấu hiệu này không tự chứng minh data leakage.',
    'GENL-P01-030': 'Early stopping dựa trên chỉ số validation giúp dừng ở thời điểm tổng quát hóa tốt. Chọn theo training loss thấp nhất hoặc bỏ giám sát dễ học quá mức; dùng test cho mọi quyết định checkpoint gây rò rỉ thông tin đánh giá.',
    'GENL-P01-031': 'Mỗi epoch có 2.400 / 200 = 12 batch. Ba epoch, mỗi batch một lần cập nhật, cho 12 × 3 = 36 lần cập nhật. 7.200 là số lượt mẫu được xử lý; 12 chỉ là số cập nhật trong một epoch.',
    'GENL-P01-032': 'Ablation so sánh có và không có reranker trong khi giữ các điều kiện khác cố định giúp đo đóng góp của thành phần đó. Đổi embedding cùng lúc hoặc dùng tập câu hỏi khác nhau tạo yếu tố nhiễu; training loss của generator không đo riêng tác dụng reranker.',
    'GENL-P01-033': 'Phân người dùng đủ điều kiện ngẫu nhiên vào các phiên bản chạy đồng thời giúp giảm nhiễu do thời gian và khác biệt nhóm. Chạy hai tháng khác nhau, chỉ chọn câu trả lời tốt hoặc chỉ cấp bản mới cho chuyên gia đều làm so sánh lệch.',
    'GENL-P01-034': 'Với cùng văn bản đánh giá và tokenizer, perplexity thấp hơn thường cho thấy mô hình gán xác suất cao hơn cho các token quan sát được. Nó không bảo đảm đúng sự thật, ít VRAM hay đầu ra đa dạng hơn ở mọi cấu hình giải mã.',
    'GENL-P01-035': 'Người đánh giá dùng rubric định trước có thể xem xét độ trung thành ngữ nghĩa và tính mạch lạc của bản tóm tắt. Nhiệt độ GPU, số epoch hay số ký tự riêng lẻ không phản ánh đầy đủ các tiêu chí này.',
    'GENL-P01-036': 'So sánh phản hồi theo sở thích con người cung cấp tín hiệu alignment để huấn luyện reward model hoặc tối ưu sở thích trực tiếp. Nó không tạo kernel GPU, thay tokenization hay bảo đảm loại bỏ mọi thiên vị.',
    'GENL-P01-037': 'Cần đánh giá chất lượng, độ trễ và bộ nhớ trên tải đại diện, đồng thời giữ cùng prompt và cấu hình giải mã khi so chất lượng. Lượng tử hóa có thể ảnh hưởng chất lượng lẫn tài nguyên; chỉ xem kích thước file hoặc đổi tác vụ giữa hai bản không đủ.',
    'GENL-P01-038': 'Ghi phiên bản dữ liệu, cấu hình, seed và checkpoint giúp tái lập điều kiện so sánh. Chỉ giữ điểm cao nhất, ghi đè checkpoint hay đổi seed không ghi lại làm mất thông tin thực nghiệm.',
    'GENL-P01-039': 'Median là giá trị ở giữa sau khi sắp xếp nên ít nhạy với vài yêu cầu cực chậm hơn mean. Maximum và range phụ thuộc trực tiếp vào các giá trị cực trị.',
    'GENL-P01-040': 'Scatter plot biểu diễn từng cặp độ dài prompt và độ trễ, giúp quan sát quan hệ giữa hai biến số. Histogram chỉ cho phân phối một biến; biểu đồ tròn và bảng trung bình đơn lẻ không thể hiện đầy đủ các cặp quan sát.',
    'GENL-P01-041': 'Tính median trên tập train rồi dùng giá trị đó điền cho validation. Tính trên toàn bộ dữ liệu trước khi chia hoặc dùng thống kê/nhãn validation, test sẽ làm rò rỉ thông tin vào tiền xử lý.',
    'GENL-P01-042': 'Dự đoán tất cả an toàn đạt accuracy 99% do mất cân bằng, nhưng recall của lớp nội dung bị cấm bằng 0. Accuracy tổng che giấu việc bỏ sót toàn bộ lớp thiểu số; vẫn tính được accuracy cho phân loại.',
    'GENL-P01-043': 'Theo diễn giải phân vị thực nghiệm thông thường, p95 = 800 ms nghĩa là khoảng 95% yêu cầu hoàn tất trong 800 ms. Không có nghĩa mean bằng 800 ms, mọi yêu cầu mất 800 ms hay chỉ đo đúng 95 yêu cầu.',
    'GENL-P01-044': 'Precision = TP / (TP + FP) = 80 / 100 = 0,80. Đây là tỷ lệ vi phạm thật trong các phản hồi bị gắn cờ; không cần biết recall để tính precision khi đã có các số này.',
    'GENL-P01-045': 'Tương quan dương cho phép nói prompt dài hơn thường đi cùng độ trễ cao hơn trong mẫu này. Nó không chứng minh prompt là nguyên nhân duy nhất, chiều nhân quả ngược hay quy luật đúng trong mọi triển khai.',
    'GENL-P01-046': 'Cần kiểm tra quyền và căn cứ sử dụng dữ liệu, đồng thời giảm thiểu hoặc che thông tin cá nhân không cần thiết trước fine-tuning. Công khai bản ghi thô, mặc định giữ mọi dữ liệu nhạy cảm hoặc xem truy cập công khai là đồng ý đều không phù hợp.',
    'GENL-P01-047': 'Bắt đầu bằng phân tích lỗi riêng theo nhóm và mức độ đại diện trong dữ liệu để tìm nguồn chênh lệch. Chỉ báo cáo accuracy gộp che giấu vấn đề; tăng temperature hay xóa toàn bộ nhóm không giải quyết đúng nguyên nhân.',
    'GENL-P01-048': 'Nội dung truy xuất phải được coi là dữ liệu không đáng tin; kiểm soát truy cập ở ngoài mô hình và giới hạn quyền công cụ theo nguyên tắc tối thiểu. Độ tương đồng embedding không bảo đảm an toàn; tăng cửa sổ ngữ cảnh không ngăn lệnh độc hại.',
    'GENL-P01-049': 'Dẫn nguồn và từ chối kết luận khi thiếu bằng chứng giúp người dùng kiểm chứng phát biểu. Tăng ngẫu nhiên, luôn trả lời tự tin hay giấu nguồn đều không tăng khả năng xác minh.',
    'GENL-P01-050': 'Guardrails áp dụng chính sách đầu vào/đầu ra như một lớp trong hệ thống an toàn rộng hơn. Chúng giảm rủi ro nhưng không bảo đảm mọi phản hồi an toàn, không thay thế phân quyền backend và vẫn cần đánh giá, giám sát.'
};

// Vietnamese explanations for docs/exams/nca-genl-practice-02.json, keyed by stable source ID.
const PRACTICE_02_EXPLANATIONS_VI = {
    'GENL-P02-001': 'cuDF tăng tốc các thao tác DataFrame như join và tổng hợp dữ liệu trên GPU. cuGraph xử lý đồ thị; cuML cung cấp thuật toán học máy; Triton phục vụ suy luận.',
    'GENL-P02-002': 'Cho phép chờ lâu hơn có thể gom được batch lớn hơn để tăng thông lượng, nhưng cũng tăng độ trễ hàng đợi. Batching không tự cải thiện độ chính xác hay nén trọng số; tác động độ trễ còn phụ thuộc tải và cấu hình.',
    'GENL-P02-003': 'Hugging Face Transformers cung cấp mô hình pretrained, tokenizer và tiện ích huấn luyện/fine-tuning. Pandas xử lý bảng; cuGraph phân tích đồ thị; TensorRT tập trung tối ưu suy luận.',
    'GENL-P02-004': 'Dynamic batching gom các yêu cầu suy luận tương thích đang chờ thành batch để cải thiện mức sử dụng GPU. Gradient accumulation tích lũy gradient khi huấn luyện; pruning loại bớt tham số/cấu trúc; prompt tuning học biểu diễn prompt.',
    'GENL-P02-005': 'Context recall đo mức bao phủ bằng chứng liên quan cần thiết; response relevancy đo mức phù hợp của câu trả lời với truy vấn. Generator latency đo thời gian, GPU utilization đo sử dụng tài nguyên, throughput đo tốc độ xử lý; ba chỉ số này không trực tiếp đo chất lượng RAG.',
    'GENL-P02-006': 'Pinned memory khóa trang bộ nhớ host, hỗ trợ DMA và các phép sao chép bất đồng bộ hiệu quả khi đáp ứng điều kiện phần cứng/runtime. Tăng từ vựng, số tầng hay temperature không xử lý cơ chế truyền dữ liệu host-to-device.',
    'GENL-P02-007': 'Giữ tensor có thể tái sử dụng trên GPU tránh truyền lặp; dùng kết nối host-device nhanh hơn được hỗ trợ có thể tăng băng thông truyền. Chỉ nâng năng lực tính toán khi đường truyền không đổi không khắc phục trực tiếp nút thắt này; tăng epoch hay token chỉ thêm công việc.',
    'GENL-P02-008': 'Confidential computing dùng môi trường thực thi đáng tin cậy (TEE) để bảo vệ dữ liệu đang xử lý theo mô hình mối đe dọa xác định, bổ sung cho mã hóa khi lưu và truyền. Pruning giảm kích thước/tính toán; batching gom yêu cầu; augmentation tạo biến thể dữ liệu.',
    'GENL-P02-009': 'Trích dẫn liên kết tới đoạn tài liệu truy xuất cho phép kiểm toán viên kiểm tra bằng chứng hỗ trợ. Xóa mã tài liệu làm khó truy vết; câu trả lời dài hơn hay temperature cao hơn không thiết lập nguồn gốc và không bảo đảm đúng.',
    'GENL-P02-010': 'Faithfulness kiểm tra các khẳng định có được ngữ cảnh truy xuất hỗ trợ hay không, nên phát hiện ngoại lệ chính sách bị bịa. Một câu trả lời vẫn có thể liên quan tới câu hỏi nhưng thiếu căn cứ; latency và tokens/second chỉ đo hiệu năng.',
    'GENL-P02-011': 'LoRA với mô hình nền đóng băng chỉ học adapter hạng thấp; soft prompt tuning học embedding prompt trong khi giữ nguyên trọng số nền. Full fine-tuning và training from scratch cập nhật trọng số mô hình; thay bằng trọng số ngẫu nhiên làm mất kiến thức đã học.',
    'GENL-P02-012': 'Chia tài liệu thành các đoạn có ý nghĩa giúp truy xuất ở mức chi tiết hơn, giảm nội dung không liên quan. Quantization đổi độ chính xác số học, temperature đổi lấy mẫu; xóa metadata và heading có thể làm mất tín hiệu truy xuất hữu ích.',
    'GENL-P02-013': 'Phân phối tác vụ phù hợp qua nhiều GPU khi được hỗ trợ và giữ dữ liệu trung gian tương thích trên GPU có thể cải thiện pipeline. Sao chép mọi kết quả về CPU thêm chi phí truyền; tắt song song GPU làm mất khả năng tăng tốc; chỉ nâng xung CPU không khai thác xử lý GPU.',
    'GENL-P02-014': 'Làm mới chỉ mục và đưa các đoạn liên quan vào prompt khi truy vấn giúp RAG sử dụng chính sách mới mà không huấn luyện lại LLM. Temperature và số attention head không cung cấp tài liệu mới; chỉ mục đóng băng không phản ánh cập nhật sau đó.',
    'GENL-P02-015': 'NVIDIA NeMo phục vụ phát triển và tùy biến mô hình, gồm fine-tuning hiệu quả tham số. TensorRT tối ưu suy luận; cuDF xử lý bảng; Triton phục vụ mô hình đã huấn luyện.',
    'GENL-P02-016': 'XGBoost hỗ trợ gradient-boosted decision trees với khả năng tăng tốc GPU trên cấu hình được hỗ trợ. cuGraph tập trung đồ thị; TensorRT tối ưu suy luận mạng nơ-ron; tokenizer chỉ tách văn bản thành token.',
    'GENL-P02-017': 'Cố định phiên bản hoặc digest của image giúp giữ nhất quán các dependency đóng gói; vẫn cần kiểm tra driver và khả năng tương thích host. Tag latest có thể thay đổi; tăng batch size hay xóa driver không giải quyết đúng lệch môi trường.',
    'GENL-P02-018': 'Triton cung cấp API phục vụ suy luận, còn TensorRT tối ưu mô hình được hỗ trợ để suy luận hiệu quả. Triton không phải framework huấn luyện và không tự lượng tử hóa mọi mô hình; NGC Catalog mới là nơi phân phối các artifact, không phải TensorRT.',
    'GENL-P02-019': 'NeMo Guardrails cung cấp các cơ chế lập trình để kiểm soát hành vi ứng dụng LLM theo chính sách định trước. NGC Catalog phân phối phần mềm; TensorRT tối ưu suy luận; cuDF xử lý DataFrame, không thay thế chính sách hội thoại.',
    'GENL-P02-020': 'TensorRT gắn với tối ưu mô hình tương thích cho suy luận. PyTorch autograd tính gradient, Adam cập nhật tham số, data collator chuẩn bị batch huấn luyện; chúng không phải công cụ tối ưu suy luận được hỏi.',
    'GENL-P02-021': 'NGC Catalog phân phối container tối ưu cho GPU cùng các artifact AI khác. Tokenizer đổi văn bản thành token; cuML triển khai thuật toán ML; NeMo Guardrails kiểm soát ứng dụng.',
    'GENL-P02-022': 'Memory pool tái sử dụng vùng nhớ device đã cấp phát, giảm số lần cấp phát/giải phóng tốn kém. Mô hình lớn hơn hay chuyển mảng thành chuỗi làm thêm việc; tăng xung CPU không trực tiếp loại bỏ các phép cấp phát device.',
    'GENL-P02-023': 'cuML cung cấp thuật toán ML cổ điển trên GPU, trong đó có K-means. cuDF chuẩn bị dữ liệu bảng nhưng không phải thư viện phân cụm; NeMo Guardrails kiểm soát hành vi, NGC Catalog phân phối phần mềm.',
    'GENL-P02-024': 'Precision@10 = số đoạn liên quan trong 10 đoạn truy xuất / 10 = 2 / 10 = 0,20. Recall@10 đo mức bao phủ so với toàn bộ đoạn liên quan, không phải tỷ lệ trong kết quả trả về; perplexity đo dự đoán token, TTFT đo thời gian phản hồi.',
    'GENL-P02-025': 'Cần benchmark và điều chỉnh batch size cùng queue delay theo mục tiêu độ trễ, cân bằng thông lượng với p95. Chỉ nhìn requests/second bỏ qua yêu cầu phản hồi; tăng thời gian chờ mà không đo lại có thể làm xấu hơn; giảm training loss không trực tiếp xử lý hàng đợi.'
};

// Vietnamese explanations for Practice Exam 03, keyed by stable source ID.
const PRACTICE_03_EXPLANATIONS_VI = {
    "GENL-P03-001":  "Red-teaming kiểm thử mô hình bằng đầu vào đối kháng để phát hiện điểm yếu an toàn và hỗ trợ khắc phục. Đây không phải kỹ thuật tối ưu hiệu năng hoặc tăng kích thước mô hình; kết quả cũng có thể dùng để xây dựng dữ liệu huấn luyện an toàn.",
    "GENL-P03-002":  "Accountability đề cập trách nhiệm đối với quyết định và tác động của AI, bao gồm giám sát và khắc phục. Privacy tập trung bảo vệ thông tin cá nhân; trách nhiệm pháp lý có phạm vi hẹp hơn trong ngữ cảnh này.",
    "GENL-P03-003":  "Khả năng giải thích giúp các bên liên quan hiểu và kiểm tra quyết định của AI. Độ chính xác, độ phức tạp và tính tự chủ không tự bảo đảm sự phù hợp về đạo đức; explainability cũng không đủ nếu đứng riêng lẻ.",
    "GENL-P03-004":  "Privacy bảo vệ thông tin cá nhân, còn non-discrimination nhằm ngăn việc đối xử khác biệt bất công. Hội thoại, độ trễ và khả năng mở rộng là các đặc tính chức năng hoặc hiệu năng.",
    "GENL-P03-005":  "Hallucination là đầu ra bịa đặt, sai sự thật hoặc không được bằng chứng hỗ trợ. Đầu ra không nhất thiết đúng ngữ pháp; hiện tượng này cũng có thể xảy ra trong hệ thống đa phương thức.",
    "GENL-P03-006":  "Data lineage truy vết nguồn gốc và các biến đổi dữ liệu, là lựa chọn phù hợp nhất trong đề. Nó hỗ trợ kiểm toán nhưng không tự xác minh nội dung sinh ra; có thể cần thêm content provenance và xác minh nội dung.",
    "GENL-P03-007":  "Container đóng gói phần mềm và thư viện phụ thuộc để môi trường nhất quán hơn. Chúng không trực tiếp tăng độ chính xác, tạo đặc trưng hay giảm lượng tính toán huấn luyện; driver và phần cứng máy chủ vẫn có thể khác nhau.",
    "GENL-P03-008":  "Diffusion học đảo ngược quá trình thêm nhiễu để sinh mẫu. Mạng khử nhiễu có thể dùng Transformer (ví dụ DiT); đặc trưng định nghĩa là quá trình diffusion/denoising, không phải kiến trúc backbone.",
    "GENL-P03-009":  "Backpropagation tính gradient của hàm loss bằng quy tắc dây chuyền; optimizer như SGD hoặc Adam thực hiện cập nhật trọng số. Đáp án dự kiến là backpropagation.",
    "GENL-P03-010":  "Quy trình giản lược gồm thu thập, chuẩn bị dữ liệu, huấn luyện và đánh giá. Dự án thực tế có tính lặp và còn gồm xác định bài toán, chia tập dữ liệu, triển khai và giám sát.",
    "GENL-P03-011":  "Sigmoid là hàm kích hoạt phi tuyến ánh xạ đầu vào thực hữu hạn vào khoảng giữa 0 và 1. MSE là hàm loss; K-means là thuật toán phân cụm.",
    "GENL-P03-012":  "Stratified K-Fold duy trì gần đúng tỷ lệ lớp trong mỗi fold. Stratified hold-out cũng có thể hữu ích; cần chọn metric phù hợp và tôn trọng ràng buộc nhóm hoặc thời gian nếu có.",
    "GENL-P03-013":  "ONNX cung cấp biểu diễn mô hình chuẩn hóa để tăng khả năng tương tác. Runtime tương thích được tối ưu có thể giảm độ trễ suy luận, nhưng chỉ export sang ONNX không bảo đảm tăng tốc hay nén mô hình.",
    "GENL-P03-014":  "Nguồn chọn A và B: A/B testing so sánh các biến thể, kể cả cấu hình mô hình. Tuy nhiên, cũng có thể so sánh pipeline tiền xử lý và cấu hình phần cứng với thiết kế phù hợp; A/B testing không bảo đảm tìm được siêu tham số tối ưu toàn cục. Câu hỏi chưa chặt chẽ.",
    "GENL-P03-015":  "ONNX là định dạng mở để trao đổi mô hình. Tốc độ và khả năng nén phụ thuộc kỹ thuật tối ưu và runtime thực thi, không chỉ định dạng.",
    "GENL-P03-016":  "BLEU là metric dịch máy truyền thống sử dụng độ chính xác n-gram đã điều chỉnh và hệ số phạt bản dịch quá ngắn. Nó không phản ánh đầy đủ ngữ nghĩa hoặc độ trôi chảy; có thể kết hợp metric khác và đánh giá con người.",
    "GENL-P03-017":  "N-gram biểu diễn chuỗi token liền kề, giúp phát hiện cụm từ phổ biến và mẫu cục bộ ngoài tần suất từ đơn. Chúng không biểu diễn đầy đủ quan hệ ngữ nghĩa dài hạn.",
    "GENL-P03-018":  "Đánh giá dựa trên tham chiếu so sánh bản dịch sinh ra với bản dịch của con người bằng metric như BLEU. Đánh giá con người và các metric khác có thể bổ sung kết quả benchmark.",
    "GENL-P03-019":  "Mô hình tự hồi quy ước lượng phân phối xác suất có điều kiện của token tiếp theo dựa trên token trước đó. Sampling là một cách chọn từ phân phối đó, không phải lấy mẫu trực tiếp từ các token lịch sử; cũng có thể dùng greedy decoding.",
    "GENL-P03-020":  "t-SNE và UMAP là phương pháp giảm chiều thường dùng để trực quan hóa embedding nhiều chiều. Chúng không trực tiếp gán nhãn cụm; các cụm quan sát được cần được kiểm chứng.",
    "GENL-P03-021":  "EDA phát hiện mất cân bằng lớp, dữ liệu thiếu, trùng lặp, nhiễu và mẫu phân phối. Kết quả hỗ trợ chuẩn bị dữ liệu và thiết kế thí nghiệm thay vì trực tiếp quyết định siêu tham số.",
    "GENL-P03-022":  "TensorRT tối ưu và thực thi inference trên GPU NVIDIA được hỗ trợ; ONNX chuẩn hóa trao đổi mô hình. ONNX cũng thường nằm trong pipeline triển khai, dù bản thân nó không phải inference engine.",
    "GENL-P03-023":  "Layer Fusion hợp nhất phép toán tương thích để giảm overhead. Multi-Stream Execution cho phép thực thi đồng thời khi tài nguyên GPU và lập lịch cho phép. Các lựa chọn còn lại thuộc dữ liệu, huấn luyện hoặc kiến trúc.",
    "GENL-P03-024":  "Subword tokenization biểu diễn từ hiếm bằng các đơn vị tái sử dụng, giảm vấn đề OOV đồng thời cân bằng vocabulary và độ dài chuỗi. Tokenizer đã huấn luyện thường có vocabulary cố định; khả năng bao phủ hoàn toàn tùy thiết kế.",
    "GENL-P03-025":  "Layer Normalization chuẩn hóa activation theo chiều đặc trưng của mỗi mẫu/token trong Transformer điển hình, giúp huấn luyện ổn định. Nó không mã hóa vị trí token hay bảo đảm loại bỏ mọi vấn đề gradient."
};

// Vietnamese explanations for Practice Exam 05, keyed by stable source ID.
const PRACTICE_05_EXPLANATIONS_VI = {
  "GENL-P05-001": "NFS cung cấp hệ thống tệp dùng chung giữa các node, phù hợp chia sẻ cấu hình và script nhỏ. NVMe cục bộ không tự chia sẻ tệp; HBM là bộ nhớ GPU; TensorRT engine là artifact chứ không phải hệ thống tệp. Không suy rộng rằng NFS luôn tốt nhất cho dữ liệu huấn luyện lớn.",
  "GENL-P05-002": "Dùng trọng số đã học để dự đoán trên dữ liệu mới là inference. Training cập nhật tham số, labeling tạo nhãn, còn phát triển thuật toán xây dựng phương pháp xử lý.",
  "GENL-P05-003": "Foundation model được tiền huấn luyện trên dữ liệu rộng và có thể thích nghi với nhiều tác vụ hạ nguồn. Hệ thống luật, bộ kiểm tra đầu vào và điều phối lưu trữ không có đặc trưng học này.",
  "GENL-P05-004": "Positional encoding đưa thông tin vị trí/thứ tự vào Transformer. BLEU đánh giá văn bản, distillation truyền tri thức giữa mô hình, còn cross-validation đánh giá khả năng tổng quát hóa.",
  "GENL-P05-005": "Chia ngẫu nhiên người dùng thật vào hai biến thể là A/B testing. Cross-validation đánh giá các fold dữ liệu; cosine similarity đo độ tương đồng vector; BLEU đo mức khớp bản dịch. Cần xác định trước chỉ số và đơn vị phân nhóm để so sánh công bằng.",
  "GENL-P05-006": "Knowledge distillation huấn luyện student từ đầu ra teacher, thường dùng phân phối xác suất mềm. Prompting và RAG cung cấp ngữ cảnh khi suy luận; A/B testing so sánh các biến thể.",
  "GENL-P05-007": "ONNX là định dạng trao đổi mô hình giữa framework và runtime tương thích. Cần kiểm tra hỗ trợ operator; chỉ export ONNX không bảo đảm tăng tốc. ROUGE là chỉ số, NFS là hệ thống tệp, ReLU là hàm kích hoạt.",
  "GENL-P05-008": "Dynamic batching của Triton gom các request suy luận tương thích thành batch. Có thể tăng thông lượng nhưng thời gian chờ gom batch phải được cân đối với mục tiêu độ trễ. Các lựa chọn khác không thực hiện chức năng gom request.",
  "GENL-P05-009": "Data lineage ghi nguồn gốc và quá trình biến đổi dữ liệu để truy vết, kiểm toán. Nó không tự chứng minh nội dung AI sinh ra là đúng. Tuning, batching và quantization giải quyết các mục tiêu khác.",
  "GENL-P05-010": "Vanishing gradients xảy ra khi gradient rất nhỏ trong quá trình lan truyền ngược, làm các tầng trước khó học. Over-sampling, augmentation và forward diffusion không mô tả hiện tượng này.",
  "GENL-P05-011": "GPU chờ dữ liệu do thiếu thông lượng đọc thì cần cải thiện I/O hoặc caching. Thêm GPU hay layer không trực tiếp sửa nút thắt; temperature điều khiển tính ngẫu nhiên khi sinh văn bản. Cần đo lại throughput và mức sử dụng GPU sau tối ưu.",
  "GENL-P05-012": "Mô hình học từ dữ liệu khách hàng/giao dịch có thể tìm quy luật khó duy trì bằng luật thủ công. Chỉ lưu dữ liệu không tạo ra việc học; thêm luật cố định vẫn giữ gánh nặng bảo trì. Cần chọn mục tiêu học và cách đánh giá phù hợp.",
  "GENL-P05-013": "Word2Vec học vector từ dày đặc qua ngữ cảnh đồng xuất hiện, nên các từ liên quan có thể gần nhau. One-hot không tự học độ gần ngữ nghĩa; tăng từ vựng hay regex không thay thế việc học embedding. Độ gần còn phụ thuộc dữ liệu và thước đo.",
  "GENL-P05-014": "Multi-head attention dùng nhiều phép chiếu và attention head để học các quan hệ token khác nhau trong cùng tầng. Các head không được bảo đảm luôn có vai trò ngữ nghĩa tách biệt. Ba lựa chọn còn lại không triển khai cơ chế này.",
  "GENL-P05-015": "Chọn mô hình phải cân bằng chất lượng tác vụ, chi phí, khả năng triển khai và độ tin cậy. Với giả định B đáp ứng yêu cầu, điểm benchmark cao hơn không đủ để chọn A khi A vi phạm ràng buộc.",
  "GENL-P05-016": "RAG truy xuất chính sách hiện hành vào ngữ cảnh mà không phải liên tục train lại trọng số nền. Cần cập nhật chỉ mục và kiểm soát quyền truy cập; RAG không tự bảo đảm đúng. Zero-shot thiếu tài liệu và tăng temperature không cung cấp chính sách mới.",
  "GENL-P05-017": "Quantization giảm độ chính xác số của trọng số và/hoặc activation để tiết kiệm bộ nhớ. Hiệu năng và chất lượng phụ thuộc phần cứng, cách lượng tử hóa và cần được đo lại. Labeling, cross-validation, đếm từ không thực hiện việc này.",
  "GENL-P05-018": "TensorRT tối ưu mạng đã huấn luyện và cung cấp runtime suy luận cho GPU NVIDIA được hỗ trợ. NGC phân phối artifact; DGX là nền tảng tính toán; LangChain điều phối thành phần ứng dụng. Tối ưu thực thi cần phân biệt với điều phối request.",
  "GENL-P05-019": "NeMo Guardrails hỗ trợ kiểm soát đầu vào, đầu ra và luồng hội thoại ứng dụng LLM. Cần cấu hình chính sách và đánh giá bộ phát hiện; không bảo đảm lọc tuyệt đối. RAPIDS, NGC và TensorRT có chức năng khác.",
  "GENL-P05-020": "Forward diffusion thêm nhiễu dần; quá trình reverse dùng mô hình đã học để khử nhiễu khi sinh mẫu. Trong huấn luyện, mô hình học khử nhiễu từ mẫu bị làm nhiễu, không phải chỉ thêm nhiễu. A, B và C đảo sai vai trò hai quá trình.",
  "GENL-P05-021": "Nhiệt độ GPU tăng kèm xung giảm gợi ý thermal throttling; nên kiểm tra làm mát, luồng khí và quản lý nhiệt trước, rồi xác nhận bằng telemetry. Đây là chẩn đoán theo dấu hiệu, không khẳng định mọi trường hợp giảm xung đều do nhiệt.",
  "GENL-P05-022": "Hệ số và bias được học khi fit hồi quy tuyến tính là tham số mô hình. Chúng khác các bước thuật toán, hyperparameter được chọn trước và nhãn validation.",
  "GENL-P05-023": "Tạo câu trả lời ngôn ngữ tự nhiên mới theo ngữ cảnh cần khả năng sinh nội dung của Generative AI. Phân loại/định tuyến chọn nhóm; phân cụm và tối ưu lưu trữ không trực tiếp sinh câu trả lời.",
  "GENL-P05-024": "Transformer encoder-decoder mã hóa chuỗi nguồn và dùng biểu diễn đó để điều kiện hóa việc sinh chuỗi đích, thường qua cross-attention. BERT chỉ có encoder; decoder-only không có encoder riêng như mô tả; K-means là phân cụm.",
  "GENL-P05-025": "BLEU thường dùng cho dịch máy, dựa trên modified n-gram precision và brevity penalty. ROUGE thường dùng cho tóm tắt và độ bao phủ tham chiếu, nhưng cũng có biến thể precision/F-score. Không nên coi mọi ROUGE là recall thuần hoặc hai chỉ số là đánh giá đầy đủ ngữ nghĩa.",
  "GENL-P05-026": "Đưa vài cặp ví dụ input-output vào prompt mà không cập nhật trọng số là few-shot prompting. Fine-tuning và distillation huấn luyện trọng số; đặc trưng của RAG là truy xuất tài liệu, không phải số ví dụ trong prompt.",
  "GENL-P05-027": "Training loss giảm trong khi validation xấu đi là dấu hiệu có thể overfit. Cân nhắc early stopping/regularization, kiểm tra tập validation và giữ riêng test cuối. Train thêm vô hạn hay thay storage không trực tiếp xử lý vấn đề này.",
  "GENL-P05-028": "cuDF cung cấp thao tác DataFrame trên GPU như lọc, join và group-by. cuML phục vụ ML, cuGraph phân tích đồ thị, TensorRT tối ưu suy luận. Cần kiểm tra hỗ trợ API và dung lượng bộ nhớ GPU.",
  "GENL-P05-029": "Confidential Computing bảo vệ dữ liệu đang xử lý trong môi trường thực thi tin cậy trên nền tảng hỗ trợ. Cần cấu hình, attestation và quản lý khóa đúng; không thay thế phân quyền ứng dụng hay Guardrails. Data lineage và augmentation không cung cấp môi trường thực thi bảo vệ.",
  "GENL-P05-030": "Layer Normalization chuẩn hóa activation theo các chiều đặc trưng của từng mẫu/token trong Transformer điển hình để hỗ trợ ổn định huấn luyện. Sigmoid/ReLU là hàm kích hoạt; reverse diffusion là quá trình khử nhiễu sinh mẫu.",
  "GENL-P05-031": "Cấp phát trước và tái sử dụng buffer bằng memory pooling giảm overhead cấp phát/giải phóng lặp lại. Cách này không tự giảm số byte truyền hay tăng băng thông host-GPU. Thêm compute, đổi mạng hoặc chuyển tensor qua object storage không trực tiếp sửa overhead nêu trong câu.",
  "GENL-P05-032": "Agent học qua state, action và reward/penalty là reinforcement learning; Q-learning học giá trị hành động. Hồi quy cần mục tiêu giám sát; K-means phân cụm chứ không học chính sách tối đa hóa phần thưởng.",
  "GENL-P05-033": "Hình học không gian vector học được có thể phản ánh quan hệ ngữ nghĩa. Độ gần phụ thuộc mục tiêu huấn luyện và thước đo, không bảo đảm đồng nghĩa. Từ khác nhau không bắt buộc trực giao; độ gần không chỉ là thứ tự chữ cái hay luật ký hiệu.",
  "GENL-P05-034": "Self-attention tổng hợp có trọng số biểu diễn token dựa trên mức liên quan trong cùng chuỗi. Với decoder causal, mask không cho nhìn token tương lai. Positional encoding, LayerNorm và quantization không thay thế cơ chế tổng hợp thông tin này.",
  "GENL-P05-035": "K-fold luân phiên fold validation để mỗi mẫu trong tập phát triển được dùng validation một lần mỗi lượt chạy. Fit tiền xử lý chỉ trên training fold, giữ test cuối độc lập; dữ liệu nhóm/thời gian cần cách chia phù hợp. A/B, ROUGE và distillation không phải quy trình này.",
  "GENL-P05-036": "Cập nhật một số layer của mô hình pretrained trên dữ liệu miền có nhãn là partial fine-tuning, thuộc transfer learning; các layer khác được đóng băng. Khác với train từ khởi tạo ngẫu nhiên, zero-shot không cập nhật trọng số và RAG chỉ truy xuất tài liệu.",
  "GENL-P05-037": "EDA rà soát missing values, phân phối, trùng lặp, lệch lớp và tính nhất quán đặc trưng trước xây dựng mô hình. Chỉ đếm từ hay regex quá hẹp; triển khai ngay bỏ qua kiểm tra. Chia dữ liệu trước các bước fit biến đổi và không dùng test cuối để tuning.",
  "GENL-P05-038": "NGC Catalog là nguồn tập trung cho container tối ưu GPU, mô hình pretrained và tài nguyên SDK. Triton phục vụ request suy luận; TensorRT tối ưu thực thi; NeMo Guardrails kiểm soát hành vi ứng dụng LLM. Catalog là nơi phân phối tài nguyên, không phải runtime phục vụ request.",
  "GENL-P05-039": "Bộ phân loại dùng embedding có thể nhận diện ngữ nghĩa vượt ngoài keyword chính xác, rồi chuyển trường hợp chưa chắc sang LLM. Đây là phương án thiết kế, không bảo đảm an toàn; cần hiệu chỉnh ngưỡng, đo bỏ sót, báo sai, độ trễ và chi phí. Lineage không phải semantic classifier; bỏ lọc làm mất lớp kiểm soát.",
  "GENL-P05-040": "NER nhận diện span thực thể và gán loại như người, tổ chức, địa điểm, ngày tháng theo bộ nhãn. Sentiment cấp tài liệu, tóm tắt và dịch máy không trực tiếp đáp ứng yêu cầu trích xuất span kèm loại. Cần đánh giá theo schema và miền dữ liệu."
};
