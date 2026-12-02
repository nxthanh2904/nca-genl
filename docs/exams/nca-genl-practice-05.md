# NCA-GENL Practice Exam 05

Tài liệu luyện tập độc lập từ PDF được cung cấp; chưa được xác minh là câu hỏi thi chính thức của NVIDIA.

40 questions | 48 minutes (thời gian luyện thử đề xuất) | English–Vietnamese

40 câu chọn một đáp án tốt nhất. Giữ nguyên câu hỏi Anh–Việt, thứ tự lựa chọn và đáp án từ PDF; chỉ chuẩn hóa xuống dòng. Lời giải Anh–Việt được bổ sung để ôn tập.

Nguồn: [NCA-GENL_Bo_2-5_40_Cau_Hoi_Song_Ngu.pdf](../../NCA-GENL_Bo_2-5_40_Cau_Hoi_Song_Ngu.pdf), 7 trang. Đề này gộp toàn bộ Bộ 2–5 thành Practice Exam 05; số câu liên tục 1–40 tương ứng Bộ 2: 1–10, Bộ 3: 11–20, Bộ 4: 21–30, Bộ 5: 31–40. Nhãn độ khó lấy từ PDF, không phải đánh giá độ khó chính thức.

## Questions

## Bộ 2 — INTERMEDIATE

### Question 1: Shared configuration storage

A multi-node AI cluster must share small configuration files and scripts. Which storage is most appropriate?

**VI:** Cụm AI nhiều node cần chia sẻ file cấu hình và script nhỏ. Loại lưu trữ nào phù hợp nhất?

- A. Local NVMe per node — NVMe riêng từng node
- B. Network File System (NFS) — Hệ thống tệp qua mạng
- C. GPU HBM — Bộ nhớ HBM trên GPU
- D. TensorRT engine storage — Lưu TensorRT engine

### Question 2: Inference

A trained recommender produces suggestions for new purchase data without updating weights. What process is this?

**VI:** Mô hình gợi ý đã train tạo đề xuất từ dữ liệu mua hàng mới mà không cập nhật weights. Đây là quá trình gì?

- A. Training — Huấn luyện
- B. Data labeling — Gán nhãn dữ liệu
- C. Inference — Suy luận
- D. Algorithm development — Phát triển thuật toán

### Question 3: Foundation models

A model pretrained on broad data can be adapted to summarization and question answering. What is it?

**VI:** Mô hình pretrain trên dữ liệu rộng có thể thích nghi với tóm tắt và hỏi đáp. Đó là gì?

- A. Foundation model — Mô hình nền tảng
- B. Rule engine — Hệ thống luật
- C. Input validator — Bộ kiểm tra input
- D. Storage orchestrator — Điều phối lưu trữ

### Question 4: Positional encoding

Which Transformer mechanism provides token order or position information?

**VI:** Cơ chế Transformer nào cung cấp thông tin thứ tự/vị trí token?

- A. BLEU
- B. Knowledge distillation — Chưng cất tri thức
- C. Cross-validation — Kiểm định chéo
- D. Positional encoding — Mã hóa vị trí

### Question 5: A/B testing

Users are randomly assigned to Model A or B to compare live production performance. Which method?

**VI:** Người dùng được chia ngẫu nhiên cho Model A hoặc B để so sánh hiệu năng production. Phương pháp nào?

- A. K-fold cross-validation
- B. A/B testing — Thử nghiệm A/B
- C. Cosine similarity
- D. BLEU evaluation

### Question 6: Knowledge distillation

A student learns from a larger teacher model's predictions and confidence information. Which technique?

**VI:** Student model học từ dự đoán và confidence của teacher model lớn hơn. Kỹ thuật nào?

- A. Prompt engineering
- B. RAG
- C. Knowledge distillation — Chưng cất tri thức
- D. A/B testing

### Question 7: ONNX interoperability

Which standard supports model interchange from PyTorch to compatible inference environments?

**VI:** Chuẩn nào hỗ trợ trao đổi model từ PyTorch sang môi trường inference tương thích?

- A. ONNX
- B. ROUGE
- C. NFS
- D. ReLU

### Question 8: Triton dynamic batching

Which Triton feature combines compatible inference requests into batches automatically?

**VI:** Tính năng Triton nào tự động gom các inference request tương thích thành batch?

- A. NGC Catalog
- B. Positional encoding
- C. Confidential Computing
- D. Dynamic batching — Gom batch động

### Question 9: Data lineage

Which concept tracks data origin and processing history for traceability?

**VI:** Khái niệm nào theo dõi nguồn gốc và lịch sử xử lý dữ liệu?

- A. Hyperparameter tuning
- B. Data lineage — Truy vết nguồn gốc dữ liệu
- C. Dynamic batching
- D. Quantization

### Question 10: Vanishing gradients

Gradients become extremely small during backpropagation in a deep network. What is this?

**VI:** Gradient trở nên cực nhỏ khi backpropagation trong mạng sâu. Hiện tượng gì?

- A. Over-sampling
- B. Data augmentation
- C. Vanishing gradients — Tiêu biến gradient
- D. Forward diffusion

## Bộ 3 — ADVANCED

### Question 11: Storage bottlenecks

A multi-node GPU cluster has enough compute, but GPUs wait for data because shared storage read throughput is insufficient. What should be prioritized?

**VI:** Cụm GPU đủ compute nhưng GPU phải chờ dữ liệu vì shared storage thiếu read throughput. Ưu tiên gì?

- A. Add GPUs — Thêm GPU
- B. Increase model layers — Tăng layer
- C. Improve storage I/O or caching — Cải thiện I/O hoặc cache
- D. Increase temperature — Tăng temperature

### Question 12: Learning recommendation patterns

Thousands of manually written recommendation rules are difficult to maintain as customer behavior changes. What ML alternative fits?

**VI:** Hàng nghìn luật gợi ý thủ công khó bảo trì khi hành vi khách hàng đổi. Cách tiếp cận ML nào phù hợp?

- A. Train a model on customer and purchase data — Train model từ dữ liệu khách hàng/giao dịch
- B. Write more rules — Viết thêm luật
- C. Store records on GPUs without training — Lưu record trên GPU không train
- D. Use a fixed alphabetical list — Dùng danh sách alphabet cố định

### Question 13: Word2Vec embeddings

Which technique learns word vectors where semantically related words can have similar representations?

**VI:** Kỹ thuật nào học vector từ để các từ liên quan ngữ nghĩa có biểu diễn gần nhau?

- A. One-hot only — Chỉ one-hot
- B. Expand vocabulary only — Chỉ tăng vocabulary
- C. Fixed regex — Regex cố định
- D. Word2Vec embedding

### Question 14: Multi-head attention

A Transformer learns different token relationships in multiple representation subspaces within one attention layer. Which mechanism?

**VI:** Transformer học các quan hệ token khác nhau trong nhiều không gian biểu diễn ở cùng attention layer. Cơ chế nào?

- A. Linear regression instead of attention
- B. Multi-head attention
- C. Remove attention and retain positions only
- D. Increase storage bandwidth

### Question 15: Model selection trade-offs

Model A scores highest but is costly and unreliable; Model B is slightly less accurate but meets cost, deployment and reliability constraints. Best decision?

**VI:** Model A điểm cao nhất nhưng đắt và thiếu ổn định; Model B accuracy thấp hơn chút nhưng đáp ứng chi phí, triển khai, độ tin cậy. Chọn thế nào?

- A. Always choose highest benchmark
- B. Choose largest model
- C. Balance performance, cost, deployment and reliability
- D. Choose newest regardless of needs

### Question 16: RAG for current policies

A financial assistant needs current internal policies without continual base-model retraining. Which approach?

**VI:** Trợ lý tài chính cần chính sách nội bộ mới nhất mà không train lại base model liên tục. Cách nào?

- A. Train from scratch after every update
- B. Zero-shot without documents
- C. Increase temperature
- D. RAG retrieving current documents

### Question 17: Quantization

A model is too large for deployment; reduce numerical precision of weights/activations to save memory. Which technique?

**VI:** Model quá lớn để triển khai; giảm độ chính xác số của weights/activations để tiết kiệm memory. Kỹ thuật nào?

- A. Quantization
- B. Data labeling
- C. Cross-validation
- D. Word-frequency analysis

### Question 18: TensorRT inference optimization

A serving system exists; optimize neural-network execution on NVIDIA GPUs, not API routing. Which technology?

**VI:** Đã có serving; cần tối ưu thực thi neural network trên NVIDIA GPU, không phải API routing. Công nghệ nào?

- A. NGC Catalog
- B. TensorRT
- C. DGX hardware
- D. LangChain

### Question 19: NeMo Guardrails

A chatbot must enforce denied-topic policies and filter sensitive input/output. Which NVIDIA solution?

**VI:** Chatbot phải thực thi chính sách chủ đề cấm và lọc thông tin nhạy cảm input/output. Giải pháp NVIDIA nào?

- A. RAPIDS
- B. NGC Catalog
- C. NeMo Guardrails
- D. TensorRT

### Question 20: Diffusion processes

A diffusion model adds noise during training and denoises from noise during generation. Which statement is correct?

**VI:** Diffusion model thêm nhiễu khi train và khử nhiễu từ noise khi sinh. Nhận định nào đúng?

- A. Both are forward diffusion
- B. Training reverse, generation forward
- C. Forward removes noise; reverse adds noise
- D. Forward adds noise; reverse denoises

## Bộ 4 — ADVANCED

### Question 21: Thermal throttling

GPU temperatures rise and clock speeds fall during long training; network and storage are normal. What should be checked first?

**VI:** Nhiệt độ GPU tăng và clock giảm khi train dài; network/storage bình thường. Kiểm tra gì trước?

- A. Object storage capacity
- B. Model parameter count
- C. Cooling and thermal management — Làm mát/quản lý nhiệt
- D. Embedding dimensions

### Question 22: Learned parameters

After linear regression training, learned coefficients and bias are stored. What do they represent?

**VI:** Sau train linear regression, coefficients và bias được lưu. Chúng đại diện cho gì?

- A. Learned model parameters — Tham số model đã học
- B. Algorithm procedural steps — Các bước thuật toán
- C. Only preselected hyperparameters — Chỉ hyperparameter chọn trước
- D. Validation labels — Nhãn validation

### Question 23: Generative AI

A system classifies tickets into fixed categories; now it must create original context-specific natural-language responses. What capability is needed?

**VI:** Hệ thống phân ticket vào nhóm cố định; nay cần tạo câu trả lời ngôn ngữ tự nhiên mới theo ngữ cảnh. Năng lực nào?

- A. Only unsupervised clustering
- B. Storage optimization
- C. Only rule-based routing
- D. Generative AI content creation

### Question 24: Encoder-decoder Transformers

A translation architecture has a source-sequence encoder and a decoder generating target tokens sequentially. Which Transformer type?

**VI:** Kiến trúc dịch có encoder cho chuỗi nguồn và decoder sinh token đích tuần tự. Loại Transformer nào?

- A. Encoder-only (BERT)
- B. Encoder–Decoder (T5/BART)
- C. Decoder-only without separate encoder
- D. K-Means

### Question 25: BLEU and ROUGE

For translation use precision-oriented n-gram overlap; for summarization use recall-oriented reference coverage. Which metric pairing?

**VI:** Dịch máy dùng n-gram overlap thiên precision; tóm tắt dùng độ bao phủ thiên recall. Cặp metric nào?

- A. Translation ROUGE; summary BLEU
- B. Translation BLEU; summary ROUGE
- C. Translation cosine; summary accuracy
- D. Translation A/B; summary cross-validation

### Question 26: Few-shot prompting

A prompt includes three input-output examples; model follows format without weight updates or retrieval. Which technique?

**VI:** Prompt có ba cặp input-output; model theo format mà không cập nhật weights hay retrieval. Kỹ thuật nào?

- A. Full fine-tuning
- B. RAG
- C. Knowledge distillation
- D. Few-shot prompting

### Question 27: Overfitting

Training loss decreases but validation loss rises and validation performance worsens. Diagnosis/action?

**VI:** Training loss giảm nhưng validation loss tăng và hiệu năng validation xấu đi. Chẩn đoán/hành động?

- A. Continue because training loss is lower
- B. Possible overfitting; consider early stopping/regularization
- C. Replace storage
- D. Increase epochs indefinitely

### Question 28: cuDF DataFrames

A pandas user needs GPU DataFrame filtering, joins and group-by. Which RAPIDS library?

**VI:** Người dùng pandas cần GPU DataFrame filtering, join, group-by. Thư viện RAPIDS nào?

- A. cuDF
- B. cuML
- C. cuGraph
- D. TensorRT

### Question 29: Confidential Computing

A company needs protected execution and workload isolation on remote infrastructure. Which approach?

**VI:** Công ty cần môi trường thực thi được bảo vệ và cô lập workload trên hạ tầng từ xa. Giải pháp nào?

- A. NeMo Guardrails
- B. Data lineage
- C. NVIDIA Confidential Computing
- D. Data augmentation

### Question 30: Layer normalization

A deep network needs feature activations normalized within a layer to stabilize training. Which technique?

**VI:** Mạng sâu cần chuẩn hóa feature activation trong layer để ổn định training. Kỹ thuật nào?

- A. Sigmoid
- B. ReLU
- C. Reverse diffusion
- D. Layer Normalization

## Bộ 5 — ADVANCED+

### Question 31: Memory pooling

Repeated host-to-GPU tensor transfers incur allocation/release overhead. Hardware and model cannot change. What optimization directly addresses this?

**VI:** Truyền tensor host-to-GPU liên tục tốn overhead cấp phát/giải phóng. Không đổi được phần cứng/model. Tối ưu nào trực tiếp giải quyết?

- A. Increase GPU compute throughput
- B. Preallocate reusable buffers using memory pooling — Cấp phát trước buffer tái sử dụng
- C. Move tensors to object storage between requests
- D. Replace network with InfiniBand without changing memory management

### Question 32: Reinforcement learning

A warehouse robot acts, observes new states and receives rewards/penalties; no correct action labels are supplied. Which paradigm and algorithm?

**VI:** Robot kho hàng thực hiện action, quan sát state và nhận reward/penalty; không có nhãn hành động đúng. Paradigm/algorithm nào?

- A. Supervised learning with linear regression
- B. Unsupervised learning with K-Means
- C. Supervised learning with logistic regression
- D. Reinforcement learning with Q-Learning

### Question 33: Embedding geometry

Learned embeddings place dog and cat close, dog and bus farther apart. Best interpretation?

**VI:** Embedding học được đặt dog/cat gần nhau, dog/bus xa nhau. Diễn giải nào đúng?

- A. Embeddings encode semantic relationships in vector geometry
- B. All different words must be orthogonal
- C. Embeddings store sentences as fixed symbolic rules
- D. Proximity indicates alphabetical similarity

### Question 34: Self-attention

Which Transformer mechanism lets a token incorporate information from contextually relevant tokens in the same input?

**VI:** Cơ chế Transformer nào cho phép token kết hợp thông tin từ token liên quan trong cùng input?

- A. Positional encoding alone
- B. Layer normalization
- C. Self-attention
- D. Model quantization

### Question 35: K-fold cross-validation

Validation folds rotate so each sample serves as validation once; a separate final test set is reserved. Which procedure?

**VI:** Validation fold luân phiên để mỗi mẫu làm validation một lần; giữ riêng final test set. Phương pháp nào?

- A. Online A/B testing
- B. K-fold cross-validation
- C. ROUGE on final test at every tuning step
- D. Knowledge distillation

### Question 36: Partial fine-tuning

A pretrained model is adapted to classify domain tickets; only selected upper layers are updated on a small labeled dataset. What is this?

**VI:** Pretrained model được thích nghi để phân loại ticket; chỉ cập nhật một số layer trên bằng dataset gán nhãn nhỏ. Đây là gì?

- A. Train from random initialization
- B. Zero-shot prompting
- C. RAG using only external documents
- D. Partial fine-tuning as transfer learning

### Question 37: Exploratory data analysis

Before training, data may have missing values, unusual distributions, duplicates, class imbalance and inconsistent features. What should be prioritized?

**VI:** Trước train, data có thể missing, phân phối bất thường, duplicate, class imbalance, feature không nhất quán. Ưu tiên gì?

- A. Exploratory Data Analysis — Phân tích khám phá dữ liệu
- B. Word-frequency analysis alone
- C. Deploy immediately and inspect outputs
- D. Regex matching alone

### Question 38: NGC Catalog

A team needs a central NVIDIA resource for GPU-optimized containers, pretrained models and SDKs, not a request-serving runtime. Which offering?

**VI:** Nhóm cần nguồn NVIDIA tập trung chứa container GPU-optimized, pretrained model, SDK; không phải runtime serving request. Sản phẩm nào?

- A. Triton Inference Server
- B. TensorRT
- C. NGC Catalog
- D. NeMo Guardrails

### Question 39: Semantic moderation cascade

Keyword-only moderation misses prohibited intent expressed with synonyms. The team wants low-cost semantic prefiltering and LLM escalation for uncertain cases. Which approach?

**VI:** Moderation chỉ keyword bỏ sót ý định cấm diễn đạt bằng từ đồng nghĩa. Cần semantic prefilter rẻ và chuyển lên LLM khi chưa chắc. Cách nào?

- A. Expand exact keyword list indefinitely
- B. Embedding classifier with LLM escalation
- C. Use data lineage as semantic classifier
- D. Remove input filtering

### Question 40: Named entity recognition

A compliance system must identify exact spans for people, organizations, places and dates and label each entity type. Which NLP task?

**VI:** Hệ thống compliance cần nhận diện span người, tổ chức, địa điểm, ngày tháng và gán nhãn loại thực thể. NLP task nào?

- A. Document-level sentiment classification
- B. Text summarization
- C. Machine translation
- D. Named Entity Recognition (NER)

## Answer key / Đáp án nhanh

Chỉ xem sau khi hoàn thành bài. Đáp án đối chiếu trang 7 của PDF.

| Câu | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1–10 (Bộ 2) | B | C | A | D | B | C | A | D | B | C |
| 11–20 (Bộ 3) | C | A | D | B | C | D | A | B | C | D |
| 21–30 (Bộ 4) | C | A | D | B | B | D | B | A | C | D |
| 31–40 (Bộ 5) | B | D | A | C | B | D | A | C | B | D |

## Answers and explanations / Đáp án và giải thích

### Question 1 — B

**Domain:** Software Development | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 1

**Overall:** NFS provides a shared file namespace accessible by multiple nodes, suitable for small configuration files and scripts. Local NVMe is node-local; GPU HBM is device memory; a TensorRT engine is an artifact, not a shared filesystem.

**Giải thích:** NFS cung cấp hệ thống tệp dùng chung giữa các node, phù hợp chia sẻ cấu hình và script nhỏ. NVMe cục bộ không tự chia sẻ tệp; HBM là bộ nhớ GPU; TensorRT engine là artifact chứ không phải hệ thống tệp. Không suy rộng rằng NFS luôn tốt nhất cho dữ liệu huấn luyện lớn.

### Question 2 — C

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 2

**Overall:** Using learned weights to produce predictions on new inputs is inference. Training updates parameters; labeling supplies targets; algorithm development defines the method.

**Giải thích:** Dùng trọng số đã học để dự đoán trên dữ liệu mới là inference. Training cập nhật tham số, labeling tạo nhãn, còn phát triển thuật toán xây dựng phương pháp xử lý.

### Question 3 — A

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 3

**Overall:** A foundation model is pretrained on broad data and can be adapted to multiple downstream tasks. Rule engines, validators and storage orchestrators do not have that defining learning capability.

**Giải thích:** Foundation model được tiền huấn luyện trên dữ liệu rộng và có thể thích nghi với nhiều tác vụ hạ nguồn. Hệ thống luật, bộ kiểm tra đầu vào và điều phối lưu trữ không có đặc trưng học này.

### Question 4 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 4

**Overall:** Positional information lets a Transformer account for token order. BLEU evaluates text, distillation transfers model behavior, and cross-validation estimates generalization.

**Giải thích:** Positional encoding đưa thông tin vị trí/thứ tự vào Transformer. BLEU đánh giá văn bản, distillation truyền tri thức giữa mô hình, còn cross-validation đánh giá khả năng tổng quát hóa.

### Question 5 — B

**Domain:** Experimentation | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 5

**Overall:** Randomly assigning live users to variants is an online A/B test. Cross-validation evaluates data folds offline; cosine similarity measures vector similarity; BLEU evaluates translation overlap.

**Giải thích:** Chia ngẫu nhiên người dùng thật vào hai biến thể là A/B testing. Cross-validation đánh giá các fold dữ liệu; cosine similarity đo độ tương đồng vector; BLEU đo mức khớp bản dịch. Cần xác định trước chỉ số và đơn vị phân nhóm để so sánh công bằng.

### Question 6 — C

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 6

**Overall:** Distillation trains a student using a teacher's outputs, often soft probability targets. Prompting and RAG supply context at inference; A/B testing compares variants.

**Giải thích:** Knowledge distillation huấn luyện student từ đầu ra teacher, thường dùng phân phối xác suất mềm. Prompting và RAG cung cấp ngữ cảnh khi suy luận; A/B testing so sánh các biến thể.

### Question 7 — A

**Domain:** Software Development | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 7

**Overall:** ONNX is a model interchange format supported by compatible frameworks and runtimes. Operator support must still be checked; export alone does not guarantee faster inference. ROUGE is a metric, NFS a filesystem, and ReLU an activation.

**Giải thích:** ONNX là định dạng trao đổi mô hình giữa framework và runtime tương thích. Cần kiểm tra hỗ trợ operator; chỉ export ONNX không bảo đảm tăng tốc. ROUGE là chỉ số, NFS là hệ thống tệp, ReLU là hàm kích hoạt.

### Question 8 — D

**Domain:** Software Development | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 8

**Overall:** Triton dynamic batching combines compatible inference requests into batches. It can improve throughput, while queue delay must be measured against latency goals. The other options are not request batchers.

**Giải thích:** Dynamic batching của Triton gom các request suy luận tương thích thành batch. Có thể tăng thông lượng nhưng thời gian chờ gom batch phải được cân đối với mục tiêu độ trễ. Các lựa chọn khác không thực hiện chức năng gom request.

### Question 9 — B

**Domain:** Trustworthy AI | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 9

**Overall:** Data lineage records data origins and transformations for traceability and auditing. It does not by itself prove that generated content is true. Tuning, batching and quantization serve different purposes.

**Giải thích:** Data lineage ghi nguồn gốc và quá trình biến đổi dữ liệu để truy vết, kiểm toán. Nó không tự chứng minh nội dung AI sinh ra là đúng. Tuning, batching và quantization giải quyết các mục tiêu khác.

### Question 10 — C

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** intermediate | **Nguồn:** Bộ 2, câu 10

**Overall:** Vanishing gradients are gradients that become very small as they propagate backward, making learning in earlier layers difficult. Sampling, augmentation and forward diffusion describe different processes.

**Giải thích:** Vanishing gradients xảy ra khi gradient rất nhỏ trong quá trình lan truyền ngược, làm các tầng trước khó học. Over-sampling, augmentation và forward diffusion không mô tả hiện tượng này.

### Question 11 — C

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 1

**Overall:** When GPUs wait for input and storage throughput is insufficient, improving storage I/O or caching targets the measured bottleneck. More compute or layers does not fix data starvation; temperature controls decoding randomness.

**Giải thích:** GPU chờ dữ liệu do thiếu thông lượng đọc thì cần cải thiện I/O hoặc caching. Thêm GPU hay layer không trực tiếp sửa nút thắt; temperature điều khiển tính ngẫu nhiên khi sinh văn bản. Cần đo lại throughput và mức sử dụng GPU sau tối ưu.

### Question 12 — A

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 2

**Overall:** Training on customer and purchase data can learn patterns that are hard to maintain as manual rules. Data storage alone does not learn; more fixed rules retain the maintenance problem. Training still needs suitable targets and evaluation.

**Giải thích:** Mô hình học từ dữ liệu khách hàng/giao dịch có thể tìm quy luật khó duy trì bằng luật thủ công. Chỉ lưu dữ liệu không tạo ra việc học; thêm luật cố định vẫn giữ gánh nặng bảo trì. Cần chọn mục tiêu học và cách đánh giá phù hợp.

### Question 13 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 3

**Overall:** Word2Vec learns dense word vectors from contextual co-occurrence, so related words can have similar representations. One-hot vectors do not learn semantic proximity; vocabulary expansion and regex alone do not learn embeddings.

**Giải thích:** Word2Vec học vector từ dày đặc qua ngữ cảnh đồng xuất hiện, nên các từ liên quan có thể gần nhau. One-hot không tự học độ gần ngữ nghĩa; tăng từ vựng hay regex không thay thế việc học embedding. Độ gần còn phụ thuộc dữ liệu và thước đo.

### Question 14 — B

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 4

**Overall:** Multiple attention heads learn different projections and can capture different token relationships within one layer. Replacing attention, retaining positions alone or increasing storage bandwidth does not implement this mechanism.

**Giải thích:** Multi-head attention dùng nhiều phép chiếu và attention head để học các quan hệ token khác nhau trong cùng tầng. Các head không được bảo đảm luôn có vai trò ngữ nghĩa tách biệt. Ba lựa chọn còn lại không triển khai cơ chế này.

### Question 15 — C

**Domain:** Experimentation | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 5

**Overall:** Model selection must balance task quality with cost, deployability and reliability constraints. A model that fails required constraints is unsuitable even if its benchmark score is higher.

**Giải thích:** Chọn mô hình phải cân bằng chất lượng tác vụ, chi phí, khả năng triển khai và độ tin cậy. Với giả định B đáp ứng yêu cầu, điểm benchmark cao hơn không đủ để chọn A khi A vi phạm ràng buộc.

### Question 16 — D

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 6

**Overall:** RAG retrieves current documents into the model context without repeatedly retraining base weights. The index must be refreshed and access controlled. Prompting without documents or higher temperature does not supply current policies.

**Giải thích:** RAG truy xuất chính sách hiện hành vào ngữ cảnh mà không phải liên tục train lại trọng số nền. Cần cập nhật chỉ mục và kiểm soát quyền truy cập; RAG không tự bảo đảm đúng. Zero-shot thiếu tài liệu và tăng temperature không cung cấp chính sách mới.

### Question 17 — A

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 7

**Overall:** Quantization reduces numerical precision of weights and/or activations to reduce memory use. Speed and quality depend on hardware and quantization choices and must be evaluated. The other options do not reduce numerical precision.

**Giải thích:** Quantization giảm độ chính xác số của trọng số và/hoặc activation để tiết kiệm bộ nhớ. Hiệu năng và chất lượng phụ thuộc phần cứng, cách lượng tử hóa và cần được đo lại. Labeling, cross-validation, đếm từ không thực hiện việc này.

### Question 18 — B

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 8

**Overall:** TensorRT optimizes trained neural networks and provides an inference runtime for supported NVIDIA GPUs. NGC distributes artifacts, DGX is a computing platform, and LangChain orchestrates application components.

**Giải thích:** TensorRT tối ưu mạng đã huấn luyện và cung cấp runtime suy luận cho GPU NVIDIA được hỗ trợ. NGC phân phối artifact; DGX là nền tảng tính toán; LangChain điều phối thành phần ứng dụng. Tối ưu thực thi cần phân biệt với điều phối request.

### Question 19 — C

**Domain:** Trustworthy AI | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 9

**Overall:** NeMo Guardrails supports programmable controls for LLM application inputs, outputs and dialog behavior. Policies and detectors require configuration and evaluation; they do not guarantee perfect filtering. The other tools address analytics, distribution or inference execution.

**Giải thích:** NeMo Guardrails hỗ trợ kiểm soát đầu vào, đầu ra và luồng hội thoại ứng dụng LLM. Cần cấu hình chính sách và đánh giá bộ phát hiện; không bảo đảm lọc tuyệt đối. RAPIDS, NGC và TensorRT có chức năng khác.

### Question 20 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 3, câu 10

**Overall:** Forward diffusion progressively adds noise; generation uses a learned reverse denoising process. Training learns that reverse process from noisy examples, so it is incomplete to describe training as only adding noise.

**Giải thích:** Forward diffusion thêm nhiễu dần; quá trình reverse dùng mô hình đã học để khử nhiễu khi sinh mẫu. Trong huấn luyện, mô hình học khử nhiễu từ mẫu bị làm nhiễu, không phải chỉ thêm nhiễu. A, B và C đảo sai vai trò hai quá trình.

### Question 21 — C

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 1

**Overall:** Rising GPU temperature together with falling clocks suggests thermal throttling. Check cooling, airflow and thermal management first, while confirming with telemetry. Storage capacity and embedding size do not directly explain this evidence.

**Giải thích:** Nhiệt độ GPU tăng kèm xung giảm gợi ý thermal throttling; nên kiểm tra làm mát, luồng khí và quản lý nhiệt trước, rồi xác nhận bằng telemetry. Đây là chẩn đoán theo dấu hiệu, không khẳng định mọi trường hợp giảm xung đều do nhiệt.

### Question 22 — A

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 2

**Overall:** Linear regression coefficients and bias are fitted model parameters. They differ from procedural algorithm steps, preselected hyperparameters and validation labels.

**Giải thích:** Hệ số và bias được học khi fit hồi quy tuyến tính là tham số mô hình. Chúng khác các bước thuật toán, hyperparameter được chọn trước và nhãn validation.

### Question 23 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 3

**Overall:** Creating new context-dependent natural-language responses requires generative capability. Classification and routing choose categories; clustering and storage optimization do not directly generate responses.

**Giải thích:** Tạo câu trả lời ngôn ngữ tự nhiên mới theo ngữ cảnh cần khả năng sinh nội dung của Generative AI. Phân loại/định tuyến chọn nhóm; phân cụm và tối ưu lưu trữ không trực tiếp sinh câu trả lời.

### Question 24 — B

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 4

**Overall:** An encoder-decoder Transformer encodes the source and conditions target generation on that representation, typically through cross-attention. BERT is encoder-only; a decoder-only model lacks the separate encoder described.

**Giải thích:** Transformer encoder-decoder mã hóa chuỗi nguồn và dùng biểu diễn đó để điều kiện hóa việc sinh chuỗi đích, thường qua cross-attention. BERT chỉ có encoder; decoder-only không có encoder riêng như mô tả; K-means là phân cụm.

### Question 25 — B

**Domain:** Experimentation | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 5

**Overall:** BLEU is conventionally used for translation with modified n-gram precision and a brevity penalty. ROUGE is commonly used for summarization overlap/coverage. ROUGE also has precision and F-score variants; neither metric fully measures semantic quality.

**Giải thích:** BLEU thường dùng cho dịch máy, dựa trên modified n-gram precision và brevity penalty. ROUGE thường dùng cho tóm tắt và độ bao phủ tham chiếu, nhưng cũng có biến thể precision/F-score. Không nên coi mọi ROUGE là recall thuần hoặc hai chỉ số là đánh giá đầy đủ ngữ nghĩa.

### Question 26 — D

**Domain:** Software Development | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 6

**Overall:** Providing a few input-output demonstrations in the prompt without weight updates is few-shot prompting. Fine-tuning and distillation update weights; RAG retrieves external context rather than being defined by demonstrations.

**Giải thích:** Đưa vài cặp ví dụ input-output vào prompt mà không cập nhật trọng số là few-shot prompting. Fine-tuning và distillation huấn luyện trọng số; đặc trưng của RAG là truy xuất tài liệu, không phải số ví dụ trong prompt.

### Question 27 — B

**Domain:** Experimentation | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 7

**Overall:** Lower training loss with worsening validation performance suggests overfitting. Early stopping or regularization may help; verify validation quality and preserve the final test set. More epochs can worsen the problem.

**Giải thích:** Training loss giảm trong khi validation xấu đi là dấu hiệu có thể overfit. Cân nhắc early stopping/regularization, kiểm tra tập validation và giữ riêng test cuối. Train thêm vô hạn hay thay storage không trực tiếp xử lý vấn đề này.

### Question 28 — A

**Domain:** Data Analysis and Visualization | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 8

**Overall:** cuDF provides GPU DataFrame operations such as filtering, joins and group-by. cuML provides machine learning, cuGraph graph analytics, and TensorRT inference optimization. Check operation support and available device memory.

**Giải thích:** cuDF cung cấp thao tác DataFrame trên GPU như lọc, join và group-by. cuML phục vụ ML, cuGraph phân tích đồ thị, TensorRT tối ưu suy luận. Cần kiểm tra hỗ trợ API và dung lượng bộ nhớ GPU.

### Question 29 — C

**Domain:** Trustworthy AI | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 9

**Overall:** Confidential Computing protects data in use within a trusted execution environment on supported platforms. Correct configuration, attestation and key management matter. It does not replace application authorization or semantic safeguards.

**Giải thích:** Confidential Computing bảo vệ dữ liệu đang xử lý trong môi trường thực thi tin cậy trên nền tảng hỗ trợ. Cần cấu hình, attestation và quản lý khóa đúng; không thay thế phân quyền ứng dụng hay Guardrails. Data lineage và augmentation không cung cấp môi trường thực thi bảo vệ.

### Question 30 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced | **Nguồn:** Bộ 4, câu 10

**Overall:** Layer normalization normalizes activations across feature dimensions within each example/token in typical Transformers, helping stabilize training. Sigmoid and ReLU are activations; reverse diffusion is a generative denoising process.

**Giải thích:** Layer Normalization chuẩn hóa activation theo các chiều đặc trưng của từng mẫu/token trong Transformer điển hình để hỗ trợ ổn định huấn luyện. Sigmoid/ReLU là hàm kích hoạt; reverse diffusion là quá trình khử nhiễu sinh mẫu.

### Question 31 — B

**Domain:** Software Development | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 1

**Overall:** Preallocating and reusing buffers avoids repeated allocation/free overhead. It does not eliminate transfer volume or increase interconnect bandwidth. More GPU compute or a different network does not directly fix the stated memory-management overhead.

**Giải thích:** Cấp phát trước và tái sử dụng buffer bằng memory pooling giảm overhead cấp phát/giải phóng lặp lại. Cách này không tự giảm số byte truyền hay tăng băng thông host-GPU. Thêm compute, đổi mạng hoặc chuyển tensor qua object storage không trực tiếp sửa overhead nêu trong câu.

### Question 32 — D

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 2

**Overall:** Learning actions from rewards and state transitions is reinforcement learning; Q-learning estimates action values. Regression requires targets, while K-means clusters data without learning a reward-maximizing policy.

**Giải thích:** Agent học qua state, action và reward/penalty là reinforcement learning; Q-learning học giá trị hành động. Hồi quy cần mục tiêu giám sát; K-means phân cụm chứ không học chính sách tối đa hóa phần thưởng.

### Question 33 — A

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 3

**Overall:** Learned vector geometry can reflect semantic relationships. Similarity depends on the training objective and distance measure, and does not guarantee synonymy. Different words need not be orthogonal or alphabetically close.

**Giải thích:** Hình học không gian vector học được có thể phản ánh quan hệ ngữ nghĩa. Độ gần phụ thuộc mục tiêu huấn luyện và thước đo, không bảo đảm đồng nghĩa. Từ khác nhau không bắt buộc trực giao; độ gần không chỉ là thứ tự chữ cái hay luật ký hiệu.

### Question 34 — C

**Domain:** Core Machine Learning and AI Knowledge | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 4

**Overall:** Self-attention forms weighted combinations of token representations using relevance scores within the same sequence. In causal decoders, the attention mask restricts access to future tokens. Positions, normalization and quantization do not implement this information aggregation.

**Giải thích:** Self-attention tổng hợp có trọng số biểu diễn token dựa trên mức liên quan trong cùng chuỗi. Với decoder causal, mask không cho nhìn token tương lai. Positional encoding, LayerNorm và quantization không thay thế cơ chế tổng hợp thông tin này.

### Question 35 — B

**Domain:** Experimentation | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 5

**Overall:** K-fold cross-validation rotates the held-out validation fold so each development sample is validated once per run. Fit preprocessing only within training folds and reserve the separate test set for final evaluation; respect group/time constraints.

**Giải thích:** K-fold luân phiên fold validation để mỗi mẫu trong tập phát triển được dùng validation một lần mỗi lượt chạy. Fit tiền xử lý chỉ trên training fold, giữ test cuối độc lập; dữ liệu nhóm/thời gian cần cách chia phù hợp. A/B, ROUGE và distillation không phải quy trình này.

### Question 36 — D

**Domain:** Software Development | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 6

**Overall:** Updating selected pretrained layers on labeled domain data is partial fine-tuning, a form of transfer learning. Other layers remain frozen. It differs from random initialization, prompting without updates and document retrieval.

**Giải thích:** Cập nhật một số layer của mô hình pretrained trên dữ liệu miền có nhãn là partial fine-tuning, thuộc transfer learning; các layer khác được đóng băng. Khác với train từ khởi tạo ngẫu nhiên, zero-shot không cập nhật trọng số và RAG chỉ truy xuất tài liệu.

### Question 37 — A

**Domain:** Data Analysis and Visualization | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 7

**Overall:** EDA examines missing values, distributions, duplicates, class balance and feature consistency before modeling. Word counts or regex alone are too narrow. Split safely before fitting transformations and keep the final test set out of tuning.

**Giải thích:** EDA rà soát missing values, phân phối, trùng lặp, lệch lớp và tính nhất quán đặc trưng trước xây dựng mô hình. Chỉ đếm từ hay regex quá hẹp; triển khai ngay bỏ qua kiểm tra. Chia dữ liệu trước các bước fit biến đổi và không dùng test cuối để tuning.

### Question 38 — C

**Domain:** Software Development | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 8

**Overall:** NGC Catalog is a central resource for GPU-optimized containers, pretrained models and SDK-related resources. Triton serves inference, TensorRT optimizes execution, and NeMo Guardrails controls LLM application behavior.

**Giải thích:** NGC Catalog là nguồn tập trung cho container tối ưu GPU, mô hình pretrained và tài nguyên SDK. Triton phục vụ request suy luận; TensorRT tối ưu thực thi; NeMo Guardrails kiểm soát hành vi ứng dụng LLM. Catalog là nơi phân phối tài nguyên, không phải runtime phục vụ request.

### Question 39 — B

**Domain:** Trustworthy AI | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 9

**Overall:** An embedding-based classifier can detect semantic similarity beyond exact keywords, with uncertain cases escalated to an LLM. This is a design choice, not a safety guarantee: calibrate thresholds and measure misses, false positives, latency and cost.

**Giải thích:** Bộ phân loại dùng embedding có thể nhận diện ngữ nghĩa vượt ngoài keyword chính xác, rồi chuyển trường hợp chưa chắc sang LLM. Đây là phương án thiết kế, không bảo đảm an toàn; cần hiệu chỉnh ngưỡng, đo bỏ sót, báo sai, độ trễ và chi phí. Lineage không phải semantic classifier; bỏ lọc làm mất lớp kiểm soát.

### Question 40 — D

**Domain:** Data Analysis and Visualization | **Difficulty:** advanced+ | **Nguồn:** Bộ 5, câu 10

**Overall:** NER identifies entity spans and assigns types such as person, organization, location and date, depending on the label schema. Document sentiment, summarization and translation do not directly perform typed span extraction.

**Giải thích:** NER nhận diện span thực thể và gán loại như người, tổ chức, địa điểm, ngày tháng theo bộ nhãn. Sentiment cấp tài liệu, tóm tắt và dịch máy không trực tiếp đáp ứng yêu cầu trích xuất span kèm loại. Cần đánh giá theo schema và miền dữ liệu.

## Nguồn đối chiếu cho lời giải

Các nguồn dưới đây hỗ trợ phần giải thích bổ sung; không chứng thực PDF là đề thi chính thức. Đối chiếu ngày 02/12/2026.

- [CUDA Best Practices — Memory Optimizations](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations): pooling và chi phí cấp phát (câu 31).
- [Triton — Dynamic Batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html): câu 8.
- [TensorRT — Overview](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/overview.html): câu 18.
- [cuDF — Comparison with pandas](https://docs.nvidia.com/cudf/latest/cudf/pandas-comparison/): câu 28.
- [NVIDIA Confidential Computing — Deployment Guide](https://docs.nvidia.com/cc-deployment-guide-snp.pdf): câu 29.
- [NGC Catalog User Guide](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html): câu 38.
- [NeMo Guardrails — Supported LLMs and Embedding Models](https://docs.nvidia.com/nemo/guardrails/latest/about-nemo-guardrails-library/supported-llms): cơ chế embedding/intent liên quan câu 39; mô hình hai tầng trong lời giải là phương án thiết kế theo giả định đề bài.
- [scikit-learn — Common Pitfalls](https://scikit-learn.org/stable/common_pitfalls.html): tránh leakage khi đánh giá và cross-validation (câu 35, 37).
