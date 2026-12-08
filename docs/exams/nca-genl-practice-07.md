# NCA-GENL Practice Exam 07 — Composite Mock Exam

Independent practice material — not official NVIDIA exam questions.

**50 questions · 60 minutes · English questions · English/Vietnamese explanations after submission.**

Đề tổng hợp tuyển chọn từ Practice Exam 01–04. Giữ nguyên nội dung câu hỏi, lựa chọn và đáp án nguồn; chuẩn hóa tên miền kiến thức và trộn thứ tự bằng seed cố định. Hai đề 06–07 không dùng chung ID câu nguồn, nhưng có thể cùng kiểm tra một khái niệm. Các câu này đã có trong đề 01–04 nên không được cộng lại vào ngân hàng luyện tập chung.

## Exam format and instructions

- Choose one answer unless the question explicitly requests multiple answers.
- For multiple-answer questions, select the stated number of options. This mock uses exact-match scoring with no partial credit.
- Each question is worth one point. Review answers only after finishing all 50 questions or reaching 60 minutes.
- A 70% practice target is a local study convention, not a claim about NVIDIA scoring or the official passing threshold.

Theo [trang chứng chỉ NVIDIA](https://www.nvidia.com/en-us/learn/certification/generative-ai-llm-associate/) (đối chiếu 2026-12-02), kỳ thi NCA-GENL có 50–60 câu trắc nghiệm, thời lượng 1 giờ và ngôn ngữ tiếng Anh. Đề này chọn 50 câu để quy đổi chính xác tỷ trọng dưới đây. Cách chấm, tỷ lệ câu nhiều đáp án và thứ tự câu là thiết kế luyện tập của repository; không khẳng định tái hiện giao diện hoặc thuật toán chấm thi NVIDIA.

| Domain | Weight | Questions |
| :--- | ---: | ---: |
| Core Machine Learning and AI Knowledge | 30% | 15 |
| Data Analysis | 14% | 7 |
| Experimentation | 22% | 11 |
| Software Development | 24% | 12 |
| Trustworthy AI | 10% | 5 |

## Questions

### 1. Which technique can TensorRT use to reduce inference overhead on supported NVIDIA GPUs?

- **A.** Operator fusion
- **B.** Human preference annotation
- **C.** Randomly discarding training examples
- **D.** Increasing dropout during inference

### 2. When building an LLM orchestration for chat functions how can you reduce time and compute for protecting against unsuitable inputs?

- **A.** Using an embedding classifier
- **B.** Using structured output to call tools
- **C.** Using a well-refined text generation prompt
- **D.** Using chain-of-thought reasoning

### 3. A company encrypts stored files and network traffic but also wants to protect sensitive inputs while an AI workload processes them. Which technology addresses this additional requirement?

- **A.** Model pruning
- **B.** Dynamic batching
- **C.** Data augmentation
- **D.** Confidential computing using a trusted execution environment

### 4. Which architecture is most directly designed for autoregressive next-token generation?

- **A.** K-means model
- **B.** Principal component analysis
- **C.** Decoder-only Transformer with causal self-attention
- **D.** Encoder-only Transformer with bidirectional attention

### 5. What is the core function of LangChain within an LLM workflow?

- **A.** To act as a replacement for traditional programming languages.
- **B.** To reduce the size of AI foundation models.
- **C.** To orchestrate LLM components into complex workflows.
- **D.** To directly manage the hardware resources used by LLMs.

### 6. In what scenarios are clustering and visualization methods like t-SNE or UMAP most useful?

- **A.** Dealing with and filling in missing data values
- **B.** Conducting regression for numerical predictions
- **C.** Lowering data dimensions and plotting clusters visually
- **D.** Extracting and prioritizing key features

### 7. You're developing an app to classify animal images and need to train a neural model but labeled data is scarce. Which method can leverage pre-trained model knowledge to boost your new model's performance?

- **A.** Dropout
- **B.** Random initialization
- **C.** Transfer learning
- **D.** Early stopping

### 8. What does the term 'hallucinations' refer to in the outputs of large language models?

- **A.** Generating images from text prompts
- **B.** Outputs that mimic input data closely
- **C.** Responses with grammatical errors
- **D.** Plausible-sounding but factually wrong results

### 9. Which pretrained Transformer architecture is suitable for bidirectional contextual representations with a classification head for text emotion classification?

- **A.** Autoencoder for input reconstruction.
- **B.** Siamese model for pairwise similarity.
- **C.** Encoder-only Transformer.
- **D.** SVM with TF-IDF features.

### 10. What is the main objective of the NLP method known as Named Entity Recognition (NER)?

- **A.** To generate natural language responses.
- **B.** To identify and classify entity spans in text.
- **C.** To analyze sentiment and emotions in text.
- **D.** To perform language translation.

### 11. A developer wants a packaged NVIDIA inference microservice for a supported LLM rather than building the serving stack from scratch. Which offering is most relevant?

- **A.** spaCy
- **B.** cuGraph
- **C.** NVIDIA NIM
- **D.** cuDF

### 12. Why is performing EDA on the dataset crucial when adapting an LLM to a particular task?

- **A.** To identify data patterns and irregularities
- **B.** To choose the right learning rate
- **C.** To estimate fine-tuning compute needs
- **D.** To set the ideal layer count

### 13. A model must generate a response using four specified JSON fields. Which prompt change is most useful?

- **A.** Increase the training batch size
- **B.** Remove field names from instructions
- **C.** Increase temperature to maximum
- **D.** Specify the schema and show a valid output example

### 14. Which practice helps users verify factual claims produced by a RAG assistant?

- **A.** Increase randomness to maximize factuality
- **B.** Provide source references and abstain when supporting evidence is insufficient
- **C.** Always answer confidently
- **D.** Hide all retrieved sources

### 15. A RAG system retrieves the correct source passage, but the answer ignores it. Which component should be investigated first?

- **A.** Generation prompt and grounding behavior
- **B.** Replace the embedding model immediately
- **C.** Increase embedding dimensionality only
- **D.** Delete the vector index

### 16. A developer wants to load a pretrained Transformer, tokenize a dataset, and fine-tune the model using a Python library. Which library is designed for these tasks?

- **A.** Pandas
- **B.** Hugging Face Transformers
- **C.** cuGraph
- **D.** TensorRT

### 17. What is the appropriate role of guardrails in an LLM application?

- **A.** Eliminate the need to monitor failures
- **B.** Guarantee every response is safe
- **C.** Replace backend authorization
- **D.** Apply defined input/output policies as one layer of a broader safety system

### 18. What is a common trade-off when increasing inference batch size?

- **A.** GPU memory use always decreases
- **B.** Model accuracy necessarily doubles
- **C.** Throughput and latency always improve together
- **D.** Higher throughput may come with increased waiting time or memory usage

### 19. Why is k-fold cross-validation useful when comparing models on a limited labeled dataset?

- **A.** It evaluates models across multiple train-validation partitions
- **B.** It removes the need for training
- **C.** It guarantees zero overfitting
- **D.** It makes the final test set part of every training fold

### 20. What sets BLEU scores apart from ROUGE scores in assessing natural language processing models?

- **A.** BLEU scores determine the fluency of text generation, while ROUGE scores rate the uniqueness of generated text.
- **B.** BLEU scores analyze syntactic structures, while ROUGE scores evaluate semantic accuracy.
- **C.** BLEU scores evaluate the 'precision' of translations, while ROUGE scores focus on the 'recall' of summarized text.
- **D.** BLEU scores measure model efficiency, whereas ROUGE scores assess computational complexity.

### 21. Which procedure can help mitigate overfitting during fine-tuning?

- **A.** Use test data for every checkpoint decision
- **B.** Stop based on a monitored validation metric
- **C.** Remove validation monitoring
- **D.** Select the checkpoint with lowest training loss only

### 22. An analysis finds a positive correlation between prompt length and latency. Which conclusion is justified?

- **A.** The relationship must hold in every deployment
- **B.** Longer prompts tend to be associated with higher latency in this sample
- **C.** Latency must cause prompts to become longer
- **D.** Prompt length is the sole cause of latency

### 23. A retailer wants to discover customer groups without predefined segment labels. Which technique is most appropriate?

- **A.** Supervised classification
- **B.** Linear regression
- **C.** K-means clustering
- **D.** Logistic regression

### 24. What is the goal of hyperparameter tuning?

- **A.** To achieve the fastest training time possible.
- **B.** To find the most performant model settings for a task.
- **C.** To generate more features.
- **D.** To implement dropout.

### 25. A developer wants to accelerate a compatible scikit-learn-style clustering workload on an NVIDIA GPU. Which library is most relevant?

- **A.** cuDF
- **B.** Triton Inference Server
- **C.** ONNX
- **D.** cuML

### 26. Which practice most directly improves reproducibility of model-comparison experiments?

- **A.** Keep only the best score
- **B.** Record dataset versions, configuration, seeds and model checkpoints
- **C.** Overwrite all previous checkpoints
- **D.** Change random seeds without recording them

### 27. Which evaluation is most appropriate for assessing whether generated summaries preserve meaning and remain coherent?

- **A.** GPU temperature only
- **B.** Training epoch count
- **C.** Exact character count alone
- **D.** Human review using a predefined rubric

### 28. Two chatbot versions are evaluated on live traffic. Which design reduces time-related confounding?

- **A.** Run one version this month and the other next month
- **B.** Compare only the best responses from each variant
- **C.** Randomly assign eligible users to concurrent variants
- **D.** Give the new version only to expert users

### 29. A retriever returns ten passages, of which only two are relevant. Which metric directly measures the fraction of relevant retrieved passages?

- **A.** Perplexity
- **B.** Time to first token
- **C.** Recall@10
- **D.** Precision@10

### 30. A detector flags 100 responses, of which 80 truly violate policy. What is its precision?

- **A.** 0.20
- **B.** 0.80
- **C.** Recall cannot be computed, so precision cannot either
- **D.** 1.25

### 31. What is the main goal of using different image transformation methods (like flipping, rotation, zooming) on a dataset?

- **A.** To artificially expand the dataset's size and improve the model's ability to generalize.
- **B.** To reduce the computational resources required for training deep learning models.
- **C.** To simplify the model's architecture, making it easier to interpret the results.
- **D.** To ensure perfect alignment and uniformity across all images in the dataset.

### 32. A stateless inference service receives independent requests at irregular intervals. Which Triton capability combines compatible requests to improve GPU utilization?

- **A.** Gradient accumulation
- **B.** Weight pruning
- **C.** Prompt tuning
- **D.** Dynamic batching

### 33. For fine-tuning an LLM for text classification, which metric is commonly used to assess predictive quality?

- **A.** Accuracy on a validation set
- **B.** Model size
- **C.** Number of layers
- **D.** Training duration

### 34. A team enables dynamic batching and observes higher requests per second but worse p95 latency. What is the best next step?

- **A.** Tune batch size and queue delay against the latency target
- **B.** Declare the change successful based only on throughput
- **C.** Increase the queue delay without measuring again
- **D.** Retrain the model to reduce classification loss

### 35. A numerical feature has missing values. To avoid leaking validation information, how should median imputation be performed?

- **A.** Use validation labels to choose replacements
- **B.** Fit the median on all data before splitting
- **C.** Fit the median on training data and apply it to validation data
- **D.** Replace missing values with test set statistics

### 36. Two GPUs have different compute performance but use the same effective host-device link bandwidth. A workload is limited by host-to-device copies. Which two changes directly target this bottleneck? (Select two.)

- **A.** Increase the training epoch count
- **B.** Upgrade compute cores alone while keeping the same link
- **C.** Increase the number of generated tokens
- **D.** Keep reusable intermediate tensors resident on the GPU
- **E.** Use a faster supported host-device interconnect

### 37. What makes layer normalization vital in Transformer-based architectures?

- **A.** Improving generalization to unseen data
- **B.** Reducing model size for storage
- **C.** Stabilizing training by normalizing feature inputs
- **D.** Adding sequence position details

### 38. What is the key distinction between forward diffusion and reverse diffusion in diffusion models for Generative AI?

- **A.** Forward diffusion focuses on generating a sample from a given noise vector, while reverse diffusion reverses the process by estimating the latent space representation of a given sample.
- **B.** Forward diffusion uses feed-forward networks, while reverse diffusion uses recurrent networks.
- **C.** Forward diffusion uses bottom-up processing, while reverse diffusion uses top-down processing to generate samples from noise vectors.
- **D.** Forward diffusion focuses on progressively injecting noise into data, while reverse diffusion focuses on generating new samples from the given noise vectors.

### 39. A team trains a model using customer messages paired with manually assigned intent labels. Which learning paradigm is being used?

- **A.** Reinforcement learning
- **B.** Unsupervised learning
- **C.** Self-supervised learning
- **D.** Supervised learning

### 40. After preprocessing a dataset on a GPU, a data scientist wants to run GPU-accelerated K-means clustering. Which library is most appropriate?

- **A.** NeMo Guardrails
- **B.** NGC Catalog
- **C.** cuDF
- **D.** cuML

### 41. A GPU preprocessing pipeline repeatedly allocates and frees temporary device buffers. Which technique most directly reduces allocation overhead?

- **A.** Use a larger language model
- **B.** Convert all arrays into Python strings
- **C.** Reuse allocations through a device memory pool
- **D.** Increase the CPU clock rate

### 42. Which metrics best reveal whether an LLM service is meeting interactive performance requirements?

- **A.** Training dataset size only
- **B.** Number of source code files
- **C.** Time to first token, request latency and error rate
- **D.** Vocabulary size only

### 43. A training workflow works on one GPU server but fails on another because Python dependencies differ. Which action best improves environment consistency?

- **A.** Remove GPU drivers from both hosts
- **B.** Increase batch size on the second server
- **C.** Pin the container image version or digest and verify host compatibility
- **D.** Use the same floating latest tag without recording versions

### 44. In neural networks what does the vanishing gradient problem describe?

- **A.** The problem of overfitting in neural networks where the model performs well on the training data but poorly on new unseen data.
- **B.** The issue of gradients becoming too large during backpropagation, leading to unstable training.
- **C.** The problem of underfitting in neural networks, where the model fails to capture the underlying patterns in the data.
- **D.** The issue of gradients becoming too small during backpropagation

### 45. For assessing a fine-tuned LLM on a text classification task which experimental method provides reliable performance estimates with imbalanced datasets?

- **A.** Single hold-out validation with a fixed test set.
- **B.** Stratified k-fold cross-validation.
- **C.** Bootstrapping with random sampling.
- **D.** Grid search for hyperparameter tuning.

### 46. Which option represents an activation function commonly applied in neural networks?

- **A.** Sigmoid function
- **B.** K-means clustering function
- **C.** Mean Squared Error function
- **D.** Diffusion function

### 47. A team wants to train gradient-boosted decision trees using supported GPU acceleration. Which tool is most appropriate?

- **A.** cuGraph
- **B.** TensorRT
- **C.** A text tokenizer
- **D.** XGBoost

### 48. A team converts an LLM to a lower-precision representation. Which evaluation is needed before deployment? Select TWO answers.

- **A.** Compare quality, latency and memory under representative workloads
- **B.** Check file size only
- **C.** Assume accuracy is identical
- **D.** Use the same prompts and decoding settings when comparing quality
- **E.** Compare different tasks for each precision

### 49. What should a vector database store to support semantic document retrieval with source attribution?

- **A.** Only raw GPU utilization measurements
- **B.** Only the generator vocabulary
- **C.** Embeddings linked to document text or source metadata
- **D.** Only model training loss values

### 50. For an NLP application, which strategy best enables zero-shot classification into classes without task-specific training examples?

- **A.** Use a pre-trained language model with semantic embeddings.
- **B.** Use rule-based systems to manually define the characteristics of each category.
- **C.** Train the new model from scratch for each new category encountered.
- **D.** Use a large labeled dataset for each possible category.

## Answer key and explanations

<details>
<summary>Open after completing the exam / Mở sau khi hoàn thành bài thi</summary>

### 1. TensorRT — A

**EN:** Combining compatible operations can reduce intermediate overhead.

**VI:** Operator fusion gộp các phép toán tương thích, giảm lưu tensor trung gian và chi phí thực thi. Gán nhãn sở thích và bỏ mẫu ngẫu nhiên liên quan dữ liệu/huấn luyện; tăng dropout khi suy luận không phải tối ưu này.

- **A:** Combining compatible operations can reduce intermediate overhead.
- **B:** This is data collection.
- **C:** This is not engine optimization.
- **D:** Dropout is normally disabled for inference.

**Source:** [GENL-P01-019](./nca-genl-practice-01.md) · Software Development · intermediate

### 2. Input screening — A

**EN:** A lightweight classifier can screen before expensive generation.

**VI:** Classifier nhẹ lọc trước khi sinh tốn tài nguyên.

- **A:** A lightweight classifier can screen before expensive generation
- **B:** Tool schemas do not classify input safety
- **C:** Generation prompts still invoke the model
- **D:** Reasoning does not directly provide cheap screening

**Source:** [GENL-P04-023](./nca-genl-practice-04.md) · Trustworthy AI · intermediate

### 3. Confidential computing — D

**EN:** Protects data in use within an isolated execution environment under its threat model.

**VI:** Confidential computing dùng môi trường thực thi đáng tin cậy (TEE) để bảo vệ dữ liệu đang xử lý theo mô hình mối đe dọa xác định, bổ sung cho mã hóa khi lưu và truyền. Pruning giảm kích thước/tính toán; batching gom yêu cầu; augmentation tạo biến thể dữ liệu.

- **A:** Reduces model size or computation.
- **B:** Groups inference requests.
- **C:** Creates training data variations.
- **D:** Protects data in use within an isolated execution environment under its threat model.

**Source:** [GENL-P02-008](./nca-genl-practice-02.md) · Trustworthy AI · intermediate

### 4. Architecture — C

**EN:** It predicts subsequent tokens using preceding context.

**VI:** Decoder-only Transformer với causal self-attention sinh token tiếp theo dựa trên các token trước. Encoder hai chiều phù hợp biểu diễn/đọc hiểu; K-means và PCA không phải kiến trúc sinh văn bản tự hồi quy.

- **A:** It clusters vectors.
- **B:** It reduces dimensions.
- **C:** It predicts subsequent tokens using preceding context.
- **D:** It is commonly used for representation tasks.

**Source:** [GENL-P01-010](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 5. LangChain — C

**EN:** It connects models, tools and data.

**VI:** Kết nối model, tool và dữ liệu.

- **A:** It is a software framework
- **B:** It is not compression
- **C:** It connects models, tools and data
- **D:** It is not a hardware resource manager

**Source:** [GENL-P04-012](./nca-genl-practice-04.md) · Software Development · fundamental

### 6. Embedding visualization — C

**EN:** t-SNE and UMAP are dimensionality-reduction methods commonly used for visualization of high-dimensional embeddings. They do not directly assign cluster labels; apparent clusters need validation.

**VI:** t-SNE và UMAP là phương pháp giảm chiều thường dùng để trực quan hóa embedding nhiều chiều. Chúng không trực tiếp gán nhãn cụm; các cụm quan sát được cần được kiểm chứng.


**Source:** [GENL-P03-020](./nca-genl-practice-03.md) · Data Analysis and Visualization · fundamental

### 7. Transfer learning — C

**EN:** Transfer learning reuses learned representations.

**VI:** Transfer learning tái sử dụng biểu diễn đã học.

- **A:** Regularization does not transfer knowledge
- **B:** Random initialization discards pretrained weights
- **C:** Transfer learning reuses learned representations
- **D:** Early stopping controls overfitting

**Source:** [GENL-P04-008](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · fundamental

### 8. Hallucinations — D

**EN:** Hallucination refers to fabricated, factually incorrect or unsupported output. It need not be grammatically correct and can also occur in multimodal systems.

**VI:** Hallucination là đầu ra bịa đặt, sai sự thật hoặc không được bằng chứng hỗ trợ. Đầu ra không nhất thiết đúng ngữ pháp; hiện tượng này cũng có thể xảy ra trong hệ thống đa phương thức.


**Source:** [GENL-P03-005](./nca-genl-practice-03.md) · Trustworthy AI · fundamental

### 9. Emotion classification — C

**EN:** An encoder provides bidirectional contextual features.

**VI:** Encoder tạo đặc trưng ngữ cảnh hai chiều.

- **A:** Reconstruction is not the specified classification architecture
- **B:** Pairwise similarity is not the stated goal
- **C:** An encoder provides bidirectional contextual features
- **D:** SVM can classify but is not a contextual Transformer encoder

**Source:** [GENL-P04-017](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · fundamental

### 10. NER — B

**EN:** NER finds entity spans and types.

**VI:** NER tìm đoạn thực thể và loại thực thể.

- **A:** Text generation is different
- **B:** NER finds entity spans and types
- **C:** Sentiment classifies opinions or emotions
- **D:** Translation converts languages

**Source:** [GENL-P04-025](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · fundamental

### 11. NIM — C

**EN:** It packages supported models for inference deployment.

**VI:** NVIDIA NIM đóng gói mô hình được hỗ trợ cùng ngăn xếp suy luận để triển khai dịch vụ. spaCy, cuGraph và cuDF lần lượt phục vụ NLP, phân tích đồ thị và xử lý bảng.

- **A:** It is an NLP library.
- **B:** It provides graph analytics.
- **C:** It packages supported models for inference deployment.
- **D:** It processes tabular data.

**Source:** [GENL-P01-021](./nca-genl-practice-01.md) · Software Development · fundamental

### 12. Exploratory data analysis — A

**EN:** EDA reveals class imbalance, missing values, duplicates, noise and distribution patterns. These findings inform data preparation and experimental design rather than directly determine model hyperparameters.

**VI:** EDA phát hiện mất cân bằng lớp, dữ liệu thiếu, trùng lặp, nhiễu và mẫu phân phối. Kết quả hỗ trợ chuẩn bị dữ liệu và thiết kế thí nghiệm thay vì trực tiếp quyết định siêu tham số.


**Source:** [GENL-P03-021](./nca-genl-practice-03.md) · Data Analysis and Visualization · fundamental

### 13. Prompt design — D

**EN:** Clear constraints and demonstrations guide formatting.

**VI:** Schema với bốn trường cụ thể và ví dụ JSON hợp lệ giúp mô hình hiểu định dạng mong muốn. Tăng batch size không sửa prompt; bỏ tên trường hoặc tăng temperature làm giảm khả năng tuân thủ. Khi triển khai vẫn cần kiểm tra schema.

- **A:** This is unrelated to inference-time prompting.
- **B:** This removes needed constraints.
- **C:** This may increase variability.
- **D:** Clear constraints and demonstrations guide formatting.

**Source:** [GENL-P01-012](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 14. Hallucinations — B

**EN:** Traceable evidence and uncertainty improve verifiability.

**VI:** Dẫn nguồn và từ chối kết luận khi thiếu bằng chứng giúp người dùng kiểm chứng phát biểu. Tăng ngẫu nhiên, luôn trả lời tự tin hay giấu nguồn đều không tăng khả năng xác minh.

- **A:** Randomness does not ensure factual accuracy.
- **B:** Traceable evidence and uncertainty improve verifiability.
- **C:** Confidence does not establish correctness.
- **D:** This reduces transparency.

**Source:** [GENL-P01-049](./nca-genl-practice-01.md) · Trustworthy AI · intermediate

### 15. Retrieval — A

**EN:** Retrieval succeeded; the generator may not use its evidence.

**VI:** Retriever đã tìm đúng nguồn, nên cần kiểm tra prompt sinh và khả năng bám sát bằng chứng của generator. Đổi embedding, tăng số chiều hoặc xóa chỉ mục không trực tiếp giải quyết việc bỏ qua nguồn đã truy xuất.

- **A:** Retrieval succeeded; the generator may not use its evidence.
- **B:** The correct passage was already found.
- **C:** It does not directly address evidence use.
- **D:** This would remove retrieval capability.

**Source:** [GENL-P01-015](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · advanced

### 16. Hugging Face Transformers — B

**EN:** Provides pretrained models, tokenizers and training utilities.

**VI:** Hugging Face Transformers cung cấp mô hình pretrained, tokenizer và tiện ích huấn luyện/fine-tuning. Pandas xử lý bảng; cuGraph phân tích đồ thị; TensorRT tập trung tối ưu suy luận.

- **A:** Pandas provides tabular data manipulation.
- **B:** Provides pretrained models, tokenizers and training utilities.
- **C:** cuGraph provides graph analytics.
- **D:** TensorRT is an inference optimization SDK.

**Source:** [GENL-P02-003](./nca-genl-practice-02.md) · Software Development · fundamental

### 17. Guardrails — D

**EN:** Guardrails reduce risk but need evaluation and complementary controls.

**VI:** Guardrails áp dụng chính sách đầu vào/đầu ra như một lớp trong hệ thống an toàn rộng hơn. Chúng giảm rủi ro nhưng không bảo đảm mọi phản hồi an toàn, không thay thế phân quyền backend và vẫn cần đánh giá, giám sát.

- **A:** Monitoring remains necessary.
- **B:** No guardrail guarantees perfect safety.
- **C:** Authorization must be enforced independently.
- **D:** Guardrails reduce risk but need evaluation and complementary controls.

**Source:** [GENL-P01-050](./nca-genl-practice-01.md) · Trustworthy AI · intermediate

### 18. Batching — D

**EN:** Batching can improve utilization but has latency and memory costs.

**VI:** Batch lớn có thể tăng hiệu suất sử dụng GPU và thông lượng nhưng tăng thời gian chờ gom lô hoặc bộ nhớ. Không có bảo đảm bộ nhớ giảm, độ chính xác tăng gấp đôi hay thông lượng và độ trễ luôn cùng cải thiện.

- **A:** Larger batches can require more memory.
- **B:** Batch size does not guarantee accuracy changes.
- **C:** The metrics can trade off.
- **D:** Batching can improve utilization but has latency and memory costs.

**Source:** [GENL-P01-026](./nca-genl-practice-01.md) · Software Development · intermediate

### 19. Cross-validation — A

**EN:** This reduces dependence on a single split.

**VI:** K-fold đánh giá qua nhiều cách chia train/validation, giảm phụ thuộc vào một lần chia. Mỗi fold vẫn phải huấn luyện, không đảm bảo hết overfitting, và tập test cuối cùng phải được giữ riêng.

- **A:** This reduces dependence on a single split.
- **B:** Each fold requires fitting a model.
- **C:** No validation method guarantees this.
- **D:** A held-out test set should remain separate.

**Source:** [GENL-P01-009](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · intermediate

### 20. BLEU and ROUGE — C

**EN:** BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented.

**VI:** BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall.

- **A:** Neither directly measures these properties
- **B:** Both primarily use lexical overlap
- **C:** BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented
- **D:** Neither measures compute efficiency

**Source:** [GENL-P04-009](./nca-genl-practice-04.md) · Experimentation · intermediate

### 21. Early stopping — B

**EN:** Early stopping limits training beyond the best validation point.

**VI:** Early stopping dựa trên chỉ số validation giúp dừng ở thời điểm tổng quát hóa tốt. Chọn theo training loss thấp nhất hoặc bỏ giám sát dễ học quá mức; dùng test cho mọi quyết định checkpoint gây rò rỉ thông tin đánh giá.

- **A:** This compromises independent evaluation.
- **B:** Early stopping limits training beyond the best validation point.
- **C:** This removes evidence of generalization.
- **D:** This may favor overfitting.

**Source:** [GENL-P01-030](./nca-genl-practice-01.md) · Experimentation · intermediate

### 22. Correlation — B

**EN:** Correlation describes association, not proof of causation.

**VI:** Tương quan dương cho phép nói prompt dài hơn thường đi cùng độ trễ cao hơn trong mẫu này. Nó không chứng minh prompt là nguyên nhân duy nhất, chiều nhân quả ngược hay quy luật đúng trong mọi triển khai.

- **A:** Generalization requires additional evidence.
- **B:** Correlation describes association, not proof of causation.
- **C:** Direction of causality is not established.
- **D:** Other factors may contribute.

**Source:** [GENL-P01-045](./nca-genl-practice-01.md) · Data Analysis and Visualization · intermediate

### 23. Clustering — C

**EN:** It groups observations by similarity without labels.

**VI:** K-means nhóm các khách hàng tương đồng mà không cần nhãn có sẵn. Phân loại có giám sát và Logistic Regression cần nhãn; Linear Regression dự đoán giá trị liên tục.

- **A:** It requires predefined classes.
- **B:** It predicts continuous targets.
- **C:** It groups observations by similarity without labels.
- **D:** It learns from labeled targets.

**Source:** [GENL-P01-002](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 24. Hyperparameter tuning — B

**EN:** Select settings using validation or cross-validation.

**VI:** Chọn cấu hình bằng validation hoặc cross-validation.

- **A:** Speed may be one objective but not the only one
- **B:** Select settings using validation or cross-validation
- **C:** Feature generation is separate
- **D:** Dropout is one possible hyperparameter

**Source:** [GENL-P04-021](./nca-genl-practice-04.md) · Experimentation · fundamental

### 25. NVIDIA cuML — D

**EN:** It provides GPU-accelerated ML algorithms.

**VI:** cuML cung cấp các thuật toán ML tăng tốc GPU, gồm các tác vụ phân cụm tương thích. cuDF xử lý bảng, Triton phục vụ suy luận, ONNX là định dạng trao đổi mô hình.

- **A:** It primarily manipulates tabular data.
- **B:** It serves models.
- **C:** It represents models for exchange.
- **D:** It provides GPU-accelerated ML algorithms.

**Source:** [GENL-P01-017](./nca-genl-practice-01.md) · Software Development · fundamental

### 26. Reproducibility — B

**EN:** These preserve key experimental conditions.

**VI:** Ghi phiên bản dữ liệu, cấu hình, seed và checkpoint giúp tái lập điều kiện so sánh. Chỉ giữ điểm cao nhất, ghi đè checkpoint hay đổi seed không ghi lại làm mất thông tin thực nghiệm.

- **A:** This loses experimental context.
- **B:** These preserve key experimental conditions.
- **C:** This removes comparison artifacts.
- **D:** This prevents tracing variability.

**Source:** [GENL-P01-038](./nca-genl-practice-01.md) · Experimentation · intermediate

### 27. Human evaluation — D

**EN:** Reviewers can judge semantic fidelity and coherence.

**VI:** Người đánh giá dùng rubric định trước có thể xem xét độ trung thành ngữ nghĩa và tính mạch lạc của bản tóm tắt. Nhiệt độ GPU, số epoch hay số ký tự riêng lẻ không phản ánh đầy đủ các tiêu chí này.

- **A:** This measures hardware state.
- **B:** This is a training configuration.
- **C:** Length does not establish quality.
- **D:** Reviewers can judge semantic fidelity and coherence.

**Source:** [GENL-P01-035](./nca-genl-practice-01.md) · Experimentation · fundamental

### 28. A/B testing — C

**EN:** Concurrent random assignment supports fair comparison.

**VI:** Phân người dùng đủ điều kiện ngẫu nhiên vào các phiên bản chạy đồng thời giúp giảm nhiễu do thời gian và khác biệt nhóm. Chạy hai tháng khác nhau, chỉ chọn câu trả lời tốt hoặc chỉ cấp bản mới cho chuyên gia đều làm so sánh lệch.

- **A:** Temporal changes can bias comparison.
- **B:** Selective sampling biases results.
- **C:** Concurrent random assignment supports fair comparison.
- **D:** User differences confound results.

**Source:** [GENL-P01-033](./nca-genl-practice-01.md) · Experimentation · intermediate

### 29. Retrieval precision — D

**EN:** Precision is relevant retrieved items divided by retrieved items.

**VI:** Precision@10 = số đoạn liên quan trong 10 đoạn truy xuất / 10 = 2 / 10 = 0,20. Recall@10 đo mức bao phủ so với toàn bộ đoạn liên quan, không phải tỷ lệ trong kết quả trả về; perplexity đo dự đoán token, TTFT đo thời gian phản hồi.

- **A:** Perplexity evaluates token prediction likelihood.
- **B:** TTFT measures response timing.
- **C:** Recall measures coverage of relevant items, not their fraction among retrieved items.
- **D:** Precision is relevant retrieved items divided by retrieved items.

**Source:** [GENL-P02-024](./nca-genl-practice-02.md) · Experimentation · intermediate

### 30. Precision — B

**EN:** Precision is true positives divided by predicted positives.

**VI:** Precision = TP / (TP + FP) = 80 / 100 = 0,80. Đây là tỷ lệ vi phạm thật trong các phản hồi bị gắn cờ; không cần biết recall để tính precision khi đã có các số này.

- **A:** This is the false discovery proportion here.
- **B:** Precision is true positives divided by predicted positives.
- **C:** Precision is computable from the provided counts.
- **D:** This reverses the ratio.

**Source:** [GENL-P01-044](./nca-genl-practice-01.md) · Data Analysis and Visualization · intermediate

### 31. Data augmentation — A

**EN:** Label-preserving augmentation increases diversity.

**VI:** Augmentation giữ đúng nhãn làm tăng đa dạng.

- **A:** Label-preserving augmentation increases diversity
- **B:** Compute can increase
- **C:** Architecture is unchanged
- **D:** Augmentation deliberately introduces variation

**Source:** [GENL-P04-015](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · fundamental

### 32. Triton dynamic batching — D

**EN:** Forms batches from queued compatible inference requests.

**VI:** Dynamic batching gom các yêu cầu suy luận tương thích đang chờ thành batch để cải thiện mức sử dụng GPU. Gradient accumulation tích lũy gradient khi huấn luyện; pruning loại bớt tham số/cấu trúc; prompt tuning học biểu diễn prompt.

- **A:** Accumulates gradients during training.
- **B:** Removes model parameters or structures.
- **C:** Learns prompt representations.
- **D:** Forms batches from queued compatible inference requests.

**Source:** [GENL-P02-004](./nca-genl-practice-02.md) · Software Development · intermediate

### 33. Fine-tuning evaluation — A

**EN:** Accuracy measures classification quality, subject to class balance.

**VI:** Accuracy đo chất lượng phân loại, cần xét cân bằng lớp.

- **A:** Accuracy measures classification quality, subject to class balance
- **B:** Size measures resource footprint
- **C:** Layer count describes architecture
- **D:** Duration measures training cost

**Source:** [GENL-P04-014](./nca-genl-practice-04.md) · Experimentation · fundamental

### 34. Inference benchmarking — A

**EN:** Benchmarking the trade-off helps meet the service objective.

**VI:** Cần benchmark và điều chỉnh batch size cùng queue delay theo mục tiêu độ trễ, cân bằng thông lượng với p95. Chỉ nhìn requests/second bỏ qua yêu cầu phản hồi; tăng thời gian chờ mà không đo lại có thể làm xấu hơn; giảm training loss không trực tiếp xử lý hàng đợi.

- **A:** Benchmarking the trade-off helps meet the service objective.
- **B:** This ignores latency requirements.
- **C:** Further delay may violate the target.
- **D:** Training loss does not directly address queue delay.

**Source:** [GENL-P02-025](./nca-genl-practice-02.md) · Experimentation · intermediate

### 35. Missing values — C

**EN:** Preprocessing statistics must be learned without validation leakage.

**VI:** Tính median trên tập train rồi dùng giá trị đó điền cho validation. Tính trên toàn bộ dữ liệu trước khi chia hoặc dùng thống kê/nhãn validation, test sẽ làm rò rỉ thông tin vào tiền xử lý.

- **A:** This leaks target information.
- **B:** This uses validation information.
- **C:** Preprocessing statistics must be learned without validation leakage.
- **D:** This compromises test independence.

**Source:** [GENL-P01-041](./nca-genl-practice-01.md) · Data Analysis and Visualization · intermediate

### 36. CPU–GPU transfer bottleneck — D, E

**EN:** Avoids redundant transfers. Can increase available transfer bandwidth.

**VI:** Giữ tensor có thể tái sử dụng trên GPU tránh truyền lặp; dùng kết nối host-device nhanh hơn được hỗ trợ có thể tăng băng thông truyền. Chỉ nâng năng lực tính toán khi đường truyền không đổi không khắc phục trực tiếp nút thắt này; tăng epoch hay token chỉ thêm công việc.

- **A:** Adds training passes.
- **B:** Compute capacity alone does not increase transfer bandwidth.
- **C:** Adds generation work.
- **D:** Avoids redundant transfers.
- **E:** Can increase available transfer bandwidth.

**Source:** [GENL-P02-007](./nca-genl-practice-02.md) · Software Development · advanced

### 37. Layer normalization — C

**EN:** Layer normalization normalizes activations across feature dimensions for each example/token in typical Transformers, improving training stability. It does not encode token position or guarantee elimination of gradient problems.

**VI:** Layer Normalization chuẩn hóa activation theo chiều đặc trưng của mỗi mẫu/token trong Transformer điển hình, giúp huấn luyện ổn định. Nó không mã hóa vị trí token hay bảo đảm loại bỏ mọi vấn đề gradient.


**Source:** [GENL-P03-025](./nca-genl-practice-03.md) · Core Machine Learning and AI Knowledge · fundamental

### 38. Diffusion — D

**EN:** Forward corrupts data and reverse learns denoising.

**VI:** Forward làm nhiễu dữ liệu, reverse học khử nhiễu.

- **A:** The directions are reversed
- **B:** Architecture type does not define diffusion direction
- **C:** These processing labels do not define diffusion
- **D:** Forward corrupts data and reverse learns denoising

**Source:** [GENL-P04-004](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · intermediate

### 39. Supervised learning — D

**EN:** The target labels guide training.

**VI:** Đây là học có giám sát vì mỗi tin nhắn có nhãn ý định do con người gán. Học tăng cường dùng phần thưởng; học không giám sát tìm cấu trúc không cần nhãn; học tự giám sát tạo mục tiêu từ chính dữ liệu.

- **A:** Learning is driven by rewards from interactions.
- **B:** No target labels are required.
- **C:** Targets are derived from the data itself.
- **D:** The target labels guide training.

**Source:** [GENL-P01-001](./nca-genl-practice-01.md) · Core Machine Learning and AI Knowledge · fundamental

### 40. cuML — D

**EN:** Provides GPU-accelerated classical ML including clustering.

**VI:** cuML cung cấp thuật toán ML cổ điển trên GPU, trong đó có K-means. cuDF chuẩn bị dữ liệu bảng nhưng không phải thư viện phân cụm; NeMo Guardrails kiểm soát hành vi, NGC Catalog phân phối phần mềm.

- **A:** Controls application behavior.
- **B:** Distributes software artifacts.
- **C:** Prepares tabular data but is not the clustering library.
- **D:** Provides GPU-accelerated classical ML including clustering.

**Source:** [GENL-P02-023](./nca-genl-practice-02.md) · Data Analysis and Visualization · fundamental

### 41. Memory pooling — C

**EN:** Reuses allocated memory and reduces allocation overhead.

**VI:** Memory pool tái sử dụng vùng nhớ device đã cấp phát, giảm số lần cấp phát/giải phóng tốn kém. Mô hình lớn hơn hay chuyển mảng thành chuỗi làm thêm việc; tăng xung CPU không trực tiếp loại bỏ các phép cấp phát device.

- **A:** Increases resource demand.
- **B:** Adds conversion overhead.
- **C:** Reuses allocated memory and reduces allocation overhead.
- **D:** Does not directly eliminate device allocations.

**Source:** [GENL-P02-022](./nca-genl-practice-02.md) · Software Development · intermediate

### 42. Monitoring — C

**EN:** These capture responsiveness and reliability.

**VI:** Time to first token, độ trễ yêu cầu và tỷ lệ lỗi phản ánh khả năng phản hồi và độ tin cậy của dịch vụ. Số mẫu huấn luyện, số file mã nguồn hay kích thước từ vựng không trực tiếp đo trải nghiệm tương tác.

- **A:** It does not measure live service behavior.
- **B:** It does not measure user experience.
- **C:** These capture responsiveness and reliability.
- **D:** It does not measure response performance.

**Source:** [GENL-P01-025](./nca-genl-practice-01.md) · Software Development · intermediate

### 43. Container reproducibility — C

**EN:** A pinned image fixes packaged dependencies; host compatibility remains necessary.

**VI:** Cố định phiên bản hoặc digest của image giúp giữ nhất quán các dependency đóng gói; vẫn cần kiểm tra driver và khả năng tương thích host. Tag latest có thể thay đổi; tăng batch size hay xóa driver không giải quyết đúng lệch môi trường.

- **A:** GPU workloads still need compatible drivers.
- **B:** Does not resolve dependency mismatches.
- **C:** A pinned image fixes packaged dependencies; host compatibility remains necessary.
- **D:** The tag can change over time.

**Source:** [GENL-P02-017](./nca-genl-practice-02.md) · Software Development · intermediate

### 44. Vanishing gradient — D

**EN:** Tiny gradients hinder weight updates.

**VI:** Gradient quá nhỏ cản trở cập nhật trọng số.

- **A:** Overfitting is a generalization issue
- **B:** This is exploding gradient
- **C:** Underfitting is a fit-quality issue
- **D:** Tiny gradients hinder weight updates

**Source:** [GENL-P04-018](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · fundamental

### 45. Stratified cross-validation — B

**EN:** Stratification approximately preserves class ratios.

**VI:** Stratification giữ gần đúng tỷ lệ lớp.

- **A:** A single split may be sensitive to sampling
- **B:** Stratification approximately preserves class ratios
- **C:** Bootstrap estimates uncertainty and can be stratified
- **D:** Grid search selects settings rather than independently evaluating them

**Source:** [GENL-P04-007](./nca-genl-practice-04.md) · Experimentation · intermediate

### 46. Sigmoid — A

**EN:** Sigmoid is a nonlinear activation mapping finite real inputs to values between zero and one. MSE is a loss; K-means is a clustering algorithm.

**VI:** Sigmoid là hàm kích hoạt phi tuyến ánh xạ đầu vào thực hữu hạn vào khoảng giữa 0 và 1. MSE là hàm loss; K-means là thuật toán phân cụm.


**Source:** [GENL-P03-011](./nca-genl-practice-03.md) · Core Machine Learning and AI Knowledge · fundamental

### 47. XGBoost — D

**EN:** Supports gradient-boosted trees with GPU acceleration.

**VI:** XGBoost hỗ trợ gradient-boosted decision trees với khả năng tăng tốc GPU trên cấu hình được hỗ trợ. cuGraph tập trung đồ thị; TensorRT tối ưu suy luận mạng nơ-ron; tokenizer chỉ tách văn bản thành token.

- **A:** Focuses on graph analytics.
- **B:** Optimizes neural network inference.
- **C:** Splits text into tokens.
- **D:** Supports gradient-boosted trees with GPU acceleration.

**Source:** [GENL-P02-016](./nca-genl-practice-02.md) · Data Analysis and Visualization · fundamental

### 48. Quantization evaluation — A, D

**EN:** Quantization can change both quality and resource use. Controlled comparisons isolate precision effects.

**VI:** Cần đánh giá chất lượng, độ trễ và bộ nhớ trên tải đại diện, đồng thời giữ cùng prompt và cấu hình giải mã khi so chất lượng. Lượng tử hóa có thể ảnh hưởng chất lượng lẫn tài nguyên; chỉ xem kích thước file hoặc đổi tác vụ giữa hai bản không đủ.

- **A:** Quantization can change both quality and resource use.
- **B:** Size alone does not establish quality or speed.
- **C:** Reduced precision may affect outputs.
- **D:** Controlled comparisons isolate precision effects.
- **E:** Different workloads confound comparison.

**Source:** [GENL-P01-037](./nca-genl-practice-01.md) · Experimentation · advanced

### 49. Vector databases — C

**EN:** Vector search locates relevant records and metadata identifies sources.

**VI:** Cần liên kết embedding với nội dung tài liệu hoặc metadata nguồn: vector giúp tìm bản ghi liên quan, metadata giúp dẫn nguồn. Chỉ lưu mức sử dụng GPU, từ vựng hay training loss không đáp ứng truy xuất có nguồn.

- **A:** These are operational metrics.
- **B:** Vocabulary is not the document index.
- **C:** Vector search locates relevant records and metadata identifies sources.
- **D:** Loss does not identify document content.

**Source:** [GENL-P01-023](./nca-genl-practice-01.md) · Software Development · intermediate

### 50. Zero-shot learning — A

**EN:** Use label descriptions with similarity, NLI or prompting.

**VI:** Kết hợp mô tả nhãn với similarity, NLI hoặc prompting.

- **A:** Use label descriptions with similarity, NLI or prompting
- **B:** Rules are not learned zero-shot generalization
- **C:** Retraining defeats zero-shot adaptation
- **D:** Task-specific labeled examples contradict zero-shot evaluation

**Source:** [GENL-P04-010](./nca-genl-practice-04.md) · Core Machine Learning and AI Knowledge · intermediate

</details>
