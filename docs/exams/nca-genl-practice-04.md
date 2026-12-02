# NCA-GENL Practice Exam 04 — English / Tiếng Việt
Independent practice material — not official NVIDIA exam questions.
25 questions | Suggested time: 30 minutes | Bilingual

Based on the supplied question set. Q2 and Q17 revised to remove ambiguity; Q10, Q14, Q16, Q20, Q22 and Q25 clarified. Answer letters preserved. Domain and difficulty labels are editorial.

## Questions

### 1. You've created a deep learning model for recommendations and want to assess its performance with A/B testing. What's the rationale for this approach?
*Experimentation · fundamental · single*

**VI:** Bạn xây dựng mô hình học sâu gợi ý và muốn đánh giá bằng A/B testing. Vì sao nên dùng phương pháp này?

- **A.** A/B testing allows for a controlled comparison between two versions of the model, helping to identify the version that performs better.
  - VI: So sánh có kiểm soát hai phiên bản để xác định phiên bản tốt hơn
- **B.** A/B testing methodologies integrate rationale and technical commentary from the designers of the deep learning model.
  - VI: Tích hợp lý do và nhận xét kỹ thuật của người thiết kế
- **C.** A/B testing ensures that the deep learning model is robust and can handle different variations of input data.
  - VI: Bảo đảm mô hình chịu được mọi biến thể đầu vào
- **D.** A/B testing helps in collecting comparative latency data to evaluate the performance of the deep learning model.
  - VI: Thu thập dữ liệu độ trễ so sánh

### 2. Compared with traditional task-specific small language models (under 300M parameters), which are common advantages of instruction-tuned LLMs? Select TWO.
*Core Machine Learning and AI Knowledge · intermediate · multiple*

**VI:** So với mô hình ngôn ngữ nhỏ chuyên biệt dưới 300 triệu tham số, lợi thế thường gặp của LLM instruction-tuned là gì? Chọn HAI.

- **A.** Require no labeled data at any training stage.
  - VI: Không cần dữ liệu gán nhãn trong mọi giai đoạn
- **B.** Always have lower latency and higher throughput.
  - VI: Luôn có độ trễ thấp và throughput cao
- **C.** Always make predictions easier to explain.
  - VI: Luôn dễ giải thích dự đoán hơn
- **D.** Can perform new tasks from instructions without task-specific fine-tuning.
  - VI: Có thể thực hiện tác vụ mới từ hướng dẫn mà không cần fine-tune riêng
- **E.** Single generic model can do more than one task.
  - VI: Một mô hình tổng quát có thể thực hiện nhiều tác vụ

### 3. Which option represents a core feature of Rapid Application Development (RAD)?
*Software Development · fundamental · single*

**VI:** Đâu là đặc điểm cốt lõi của RAD?

- **A.** Minimal user feedback during the development process.
  - VI: Ít phản hồi người dùng
- **B.** Linear progression through predefined project phases.
  - VI: Tiến triển tuyến tính qua các giai đoạn định trước
- **C.** Extensive upfront planning before any development.
  - VI: Lập kế hoạch chi tiết trước khi phát triển
- **D.** Iterative prototyping with active user involvement.
  - VI: Lặp lại việc tạo prototype với người dùng tham gia tích cực

### 4. What is the key distinction between forward diffusion and reverse diffusion in diffusion models for Generative AI?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Khác biệt chính giữa forward diffusion và reverse diffusion là gì?

- **A.** Forward diffusion focuses on generating a sample from a given noise vector, while reverse diffusion reverses the process by estimating the latent space representation of a given sample.
  - VI: Forward sinh mẫu từ nhiễu, reverse ước lượng latent của mẫu
- **B.** Forward diffusion uses feed-forward networks, while reverse diffusion uses recurrent networks.
  - VI: Forward dùng mạng feed-forward, reverse dùng mạng hồi quy
- **C.** Forward diffusion uses bottom-up processing, while reverse diffusion uses top-down processing to generate samples from noise vectors.
  - VI: Forward xử lý bottom-up, reverse xử lý top-down để sinh mẫu từ nhiễu
- **D.** Forward diffusion focuses on progressively injecting noise into data, while reverse diffusion focuses on generating new samples from the given noise vectors.
  - VI: Forward thêm nhiễu dần, reverse sinh mẫu từ nhiễu

### 5. In transformer-based LLMs, how does multi-head attention enhance model performance over single-head attention, especially for intricate NLP tasks?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Multi-head attention cải thiện khả năng biểu diễn so với single-head như thế nào?

- **A.** Multi-head attention reduces the model's memory footprint by sharing weights across heads.
  - VI: Giảm bộ nhớ nhờ chia sẻ trọng số giữa các head
- **B.** Multi-head attention allows the model to focus on multiple aspects of the input sequence simultaneously.
  - VI: Chú ý đồng thời đến nhiều khía cạnh của chuỗi đầu vào
- **C.** Multi-head attention eliminates the need for positional encodings in the input sequence.
  - VI: Loại bỏ nhu cầu thông tin vị trí
- **D.** Multi-head attention simplifies the training process by reducing the number of parameters.
  - VI: Đơn giản hóa training nhờ giảm số tham số

### 6. Which metric is typically employed to gauge the semantic similarity between two text segments?
*Data Analysis and Visualization · intermediate · single*

**VI:** Chỉ số nào thường dùng đo tương đồng ngữ nghĩa giữa hai đoạn văn bản?

- **A.** Hamming distance
  - VI: Khoảng cách Hamming
- **B.** Cosine similarity
  - VI: Cosine similarity
- **C.** Jaccard similarity
  - VI: Jaccard similarity
- **D.** Euclidean distance
  - VI: Khoảng cách Euclidean

### 7. For assessing a fine-tuned LLM on a text classification task which experimental method provides reliable performance estimates with imbalanced datasets?
*Experimentation · intermediate · single*

**VI:** Phương pháp thực nghiệm nào phù hợp đánh giá LLM fine-tune phân loại văn bản mất cân bằng?

- **A.** Single hold-out validation with a fixed test set.
  - VI: Hold-out đơn với tập test cố định
- **B.** Stratified k-fold cross-validation.
  - VI: Stratified k-fold cross-validation
- **C.** Bootstrapping with random sampling.
  - VI: Bootstrap lấy mẫu ngẫu nhiên
- **D.** Grid search for hyperparameter tuning.
  - VI: Grid search tối ưu hyperparameter

### 8. You're developing an app to classify animal images and need to train a neural model but labeled data is scarce. Which method can leverage pre-trained model knowledge to boost your new model's performance?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Bạn thiếu ảnh động vật có nhãn. Phương pháp nào tận dụng kiến thức mô hình pretrained?

- **A.** Dropout
  - VI: Dropout
- **B.** Random initialization
  - VI: Khởi tạo ngẫu nhiên
- **C.** Transfer learning
  - VI: Transfer learning
- **D.** Early stopping
  - VI: Early stopping

### 9. What sets BLEU scores apart from ROUGE scores in assessing natural language processing models?
*Experimentation · intermediate · single*

**VI:** BLEU khác ROUGE như thế nào trong đánh giá NLP?

- **A.** BLEU scores determine the fluency of text generation, while ROUGE scores rate the uniqueness of generated text.
  - VI: BLEU đo độ trôi chảy, ROUGE đo tính độc đáo
- **B.** BLEU scores analyze syntactic structures, while ROUGE scores evaluate semantic accuracy.
  - VI: BLEU phân tích cú pháp, ROUGE đo chính xác ngữ nghĩa
- **C.** BLEU scores evaluate the 'precision' of translations, while ROUGE scores focus on the 'recall' of summarized text.
  - VI: BLEU thiên về precision của bản dịch, ROUGE thiên về recall của bản tóm tắt
- **D.** BLEU scores measure model efficiency, whereas ROUGE scores assess computational complexity.
  - VI: BLEU đo hiệu suất, ROUGE đo độ phức tạp tính toán

### 10. For an NLP application, which strategy best enables zero-shot classification into classes without task-specific training examples?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Chiến lược nào phù hợp phân loại zero-shot vào các lớp chưa có ví dụ huấn luyện theo tác vụ?

- **A.** Use a pre-trained language model with semantic embeddings.
  - VI: Dùng mô hình pretrained với semantic embeddings
- **B.** Use rule-based systems to manually define the characteristics of each category.
  - VI: Dùng luật thủ công mô tả từng lớp
- **C.** Train the new model from scratch for each new category encountered.
  - VI: Huấn luyện lại từ đầu cho từng lớp mới
- **D.** Use a large labeled dataset for each possible category.
  - VI: Dùng tập dữ liệu gán nhãn lớn cho mỗi lớp

### 11. You can access training data but not test data. Which assessment technique can evaluate your AI model's performance?
*Experimentation · fundamental · single*

**VI:** Chỉ có dữ liệu training, không có test riêng. Kỹ thuật nào ước lượng hiệu năng mô hình?

- **A.** Cross-validation
  - VI: Cross-validation
- **B.** Randomized controlled trial
  - VI: Thử nghiệm ngẫu nhiên có đối chứng
- **C.** Average entropy approximation
  - VI: Xấp xỉ entropy trung bình
- **D.** Greedy decoding
  - VI: Greedy decoding

### 12. What is the core function of LangChain within an LLM workflow?
*Software Development · fundamental · single*

**VI:** Chức năng cốt lõi của LangChain trong workflow LLM là gì?

- **A.** To act as a replacement for traditional programming languages.
  - VI: Thay thế ngôn ngữ lập trình
- **B.** To reduce the size of AI foundation models.
  - VI: Giảm kích thước foundation model
- **C.** To orchestrate LLM components into complex workflows.
  - VI: Điều phối các thành phần LLM thành workflow phức tạp
- **D.** To directly manage the hardware resources used by LLMs.
  - VI: Quản lý trực tiếp phần cứng

### 13. Transformers excel in language modeling due to their architecture being well-suited for managing which aspect?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Transformer nổi trội trong language modeling nhờ khả năng xử lý khía cạnh nào?

- **A.** Translations
  - VI: Dịch thuật
- **B.** Long sequences
  - VI: Chuỗi dài
- **C.** Class tokens
  - VI: Class token
- **D.** Embeddings
  - VI: Embedding

### 14. For fine-tuning an LLM for text classification, which metric is commonly used to assess predictive quality?
*Experimentation · fundamental · single*

**VI:** Khi fine-tune LLM cho phân loại văn bản, chỉ số nào thường dùng đánh giá chất lượng?

- **A.** Accuracy on a validation set
  - VI: Accuracy trên validation set
- **B.** Model size
  - VI: Kích thước model
- **C.** Number of layers
  - VI: Số layer
- **D.** Training duration
  - VI: Thời gian training

### 15. What is the main goal of using different image transformation methods (like flipping, rotation, zooming) on a dataset?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Mục tiêu chính của lật, xoay, zoom ảnh trên tập training là gì?

- **A.** To artificially expand the dataset's size and improve the model's ability to generalize.
  - VI: Tăng dữ liệu hiệu dụng và khả năng khái quát
- **B.** To reduce the computational resources required for training deep learning models.
  - VI: Giảm tài nguyên tính toán huấn luyện
- **C.** To simplify the model's architecture, making it easier to interpret the results.
  - VI: Đơn giản hóa kiến trúc
- **D.** To ensure perfect alignment and uniformity across all images in the dataset.
  - VI: Bảo đảm mọi ảnh đồng nhất hoàn hảo

### 16. In transformer-based large language models how does layer normalization address issues in training deep neural networks?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Layer normalization giúp huấn luyện Transformer như thế nào?

- **A.** It reduces the computational complexity by normalizing the input embeddings.
  - VI: Giảm độ phức tạp tính toán bằng chuẩn hóa embedding
- **B.** It stabilizes training by normalizing activations across the feature dimension.
  - VI: Ổn định huấn luyện bằng chuẩn hóa activation theo chiều đặc trưng
- **C.** It increases the model's capacity by adding additional parameters to each layer.
  - VI: Tăng năng lực model chủ yếu bằng thêm tham số
- **D.** It replaces the attention mechanism to improve sequence processing efficiency.
  - VI: Thay attention để xử lý chuỗi hiệu quả

### 17. Which pretrained Transformer architecture is suitable for bidirectional contextual representations with a classification head for text emotion classification?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Kiến trúc Transformer pretrained nào phù hợp để tạo biểu diễn ngữ cảnh hai chiều và gắn classification head cho phân loại cảm xúc văn bản?

- **A.** Autoencoder for input reconstruction.
  - VI: Autoencoder tái tạo đầu vào
- **B.** Siamese model for pairwise similarity.
  - VI: Siamese model so sánh hai đầu vào
- **C.** Encoder-only Transformer.
  - VI: Encoder-only Transformer
- **D.** SVM with TF-IDF features.
  - VI: SVM trên đặc trưng TF-IDF

### 18. In neural networks what does the vanishing gradient problem describe?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Vanishing gradient trong mạng nơ-ron là gì?

- **A.** The problem of overfitting in neural networks where the model performs well on the training data but poorly on new unseen data.
  - VI: Overfitting trên training data
- **B.** The issue of gradients becoming too large during backpropagation, leading to unstable training.
  - VI: Gradient quá lớn khi backpropagation
- **C.** The problem of underfitting in neural networks, where the model fails to capture the underlying patterns in the data.
  - VI: Underfitting do model không học được quy luật
- **D.** The issue of gradients becoming too small during backpropagation
  - VI: Gradient quá nhỏ khi backpropagation

### 19. Which tool is appropriate for choosing training data based on certain keywords?
*Software Development · fundamental · single*

**VI:** Công cụ nào phù hợp lọc dữ liệu huấn luyện theo từ khóa?

- **A.** ActionScript
  - VI: ActionScript
- **B.** Tableau dashboard
  - VI: Tableau dashboard
- **C.** JSON parser
  - VI: JSON parser
- **D.** Regular expression filter
  - VI: Regular expression filter

### 20. In the Transformer architecture which statement accurately describes the Q (query), K (key), and V (value) matrices?
*Core Machine Learning and AI Knowledge · intermediate · single*

**VI:** Phát biểu nào mô tả chính xác Q, K, V trong Transformer?

- **A.** Q, K and V are randomly initialized weight matrices used for positional encoding.
  - VI: Q K V là trọng số khởi tạo ngẫu nhiên để mã hóa vị trí
- **B.** K alone determines attention scores without Q.
  - VI: Chỉ K quyết định attention score, không cần Q
- **C.** Q represents the query vector used to retrieve relevant information from the input sequence.
  - VI: Q biểu diễn truy vấn dùng tìm thông tin liên quan
- **D.** V is used to calculate the positional embeddings for each token in the input sequence.
  - VI: V tính positional embedding cho mỗi token

### 21. What is the goal of hyperparameter tuning?
*Experimentation · fundamental · single*

**VI:** Mục đích của hyperparameter tuning là gì?

- **A.** To achieve the fastest training time possible.
  - VI: Đạt thời gian training nhanh nhất
- **B.** To find the most performant model settings for a task.
  - VI: Tìm cấu hình model tốt nhất theo mục tiêu tác vụ
- **C.** To generate more features.
  - VI: Sinh thêm feature
- **D.** To implement dropout.
  - VI: Áp dụng dropout

### 22. When evaluating ReLU versus sigmoid activation functions which assertion holds true?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Phát biểu đúng khi so sánh ReLU và sigmoid?

- **A.** ReLU is a linear function while sigmoid is non-linear.
  - VI: ReLU tuyến tính, sigmoid phi tuyến
- **B.** ReLU is generally simpler to compute, while sigmoid is suitable for binary probability outputs.
  - VI: ReLU thường tính toán đơn giản hơn, sigmoid phù hợp đầu ra xác suất nhị phân
- **C.** ReLU is less computationally efficient than sigmoid, but it is more accurate than sigmoid.
  - VI: ReLU tính toán kém hiệu quả hơn nhưng chính xác hơn
- **D.** ReLU and sigmoid both have a range of 0 to 1.
  - VI: Cả hai có miền đầu ra 0 đến 1

### 23. When building an LLM orchestration for chat functions how can you reduce time and compute for protecting against unsuitable inputs?
*Trustworthy AI · intermediate · single*

**VI:** Trong orchestration chatbot LLM, cách nào giảm thời gian và tính toán khi lọc đầu vào không phù hợp?

- **A.** Using an embedding classifier
  - VI: Dùng embedding classifier
- **B.** Using structured output to call tools
  - VI: Dùng structured output gọi tool
- **C.** Using a well-refined text generation prompt
  - VI: Tinh chỉnh prompt sinh văn bản
- **D.** Using chain-of-thought reasoning
  - VI: Dùng chain-of-thought

### 24. You're handling a project that requires analyzing and displaying a vast dataset. Which method can reduce its dimensionality and show it in a reduced space?
*Data Analysis and Visualization · fundamental · single*

**VI:** Phương pháp nào giảm chiều tập dữ liệu và biểu diễn trong không gian ít chiều?

- **A.** Support Vector Machines (SVM)
  - VI: SVM
- **B.** T-distributed Stochastic Neighbor Embedding (t-SNE)
  - VI: t-SNE
- **C.** K-means clustering
  - VI: K-means
- **D.** Random Forests
  - VI: Random Forest

### 25. What is the main objective of the NLP method known as Named Entity Recognition (NER)?
*Core Machine Learning and AI Knowledge · fundamental · single*

**VI:** Mục tiêu chính của Named Entity Recognition (NER) là gì?

- **A.** To generate natural language responses.
  - VI: Sinh câu trả lời tự nhiên
- **B.** To identify and classify entity spans in text.
  - VI: Nhận diện và phân loại từ hoặc cụm từ là thực thể trong văn bản
- **C.** To analyze sentiment and emotions in text.
  - VI: Phân tích cảm xúc
- **D.** To perform language translation.
  - VI: Dịch ngôn ngữ

## Answer Key & Explanations

<details>
<summary>Show answers / Hiện đáp án</summary>

| Question | Answer |
|---:|---|
| 1 | A |
| 2 | D, E |
| 3 | D |
| 4 | D |
| 5 | B |
| 6 | B |
| 7 | B |
| 8 | C |
| 9 | C |
| 10 | A |
| 11 | A |
| 12 | C |
| 13 | B |
| 14 | A |
| 15 | A |
| 16 | B |
| 17 | C |
| 18 | D |
| 19 | D |
| 20 | C |
| 21 | B |
| 22 | B |
| 23 | A |
| 24 | B |
| 25 | B |

### 1. A/B testing — A

**EN:** Controlled comparison on predefined metrics is the purpose.
**VI:** So sánh có kiểm soát theo chỉ số định trước là mục tiêu.

- **A — Correct / Đúng:** Controlled comparison on predefined metrics is the purpose.
  - VI: So sánh có kiểm soát theo chỉ số định trước là mục tiêu.
- **B — Incorrect / Sai:** Designer commentary is not essential.
  - VI: Nhận xét của người thiết kế không phải điều kiện cốt lõi.
- **C — Incorrect / Sai:** Robustness requires separate evaluation.
  - VI: Độ bền cần đánh giá riêng.
- **D — Incorrect / Sai:** Latency is only one possible metric.
  - VI: Độ trễ chỉ là một chỉ số có thể đo.

### 2. Instruction-tuned LLM — D, E

**EN:** Instruction following enables zero-shot task adaptation. A general model can support multiple tasks.
**VI:** Làm theo hướng dẫn hỗ trợ thích nghi zero-shot. Một mô hình tổng quát hỗ trợ nhiều tác vụ.

- **A — Incorrect / Sai:** Instruction tuning may use supervised examples.
  - VI: Instruction tuning có thể dùng ví dụ có giám sát.
- **B — Incorrect / Sai:** Latency and throughput depend on workload.
  - VI: Độ trễ và thông lượng phụ thuộc workload.
- **C — Incorrect / Sai:** Interpretability is not guaranteed.
  - VI: Không bảo đảm khả năng giải thích.
- **D — Correct / Đúng:** Instruction following enables zero-shot task adaptation.
  - VI: Làm theo hướng dẫn hỗ trợ thích nghi zero-shot.
- **E — Correct / Đúng:** A general model can support multiple tasks.
  - VI: Một mô hình tổng quát hỗ trợ nhiều tác vụ.

### 3. RAD — D

**EN:** Iterative prototypes and feedback are central.
**VI:** Prototype lặp và phản hồi là cốt lõi.

- **A — Incorrect / Sai:** RAD values feedback.
  - VI: RAD coi trọng phản hồi.
- **B — Incorrect / Sai:** This describes waterfall.
  - VI: Đây là đặc điểm Waterfall.
- **C — Incorrect / Sai:** RAD favors adaptive planning.
  - VI: RAD ưu tiên kế hoạch thích ứng.
- **D — Correct / Đúng:** Iterative prototypes and feedback are central.
  - VI: Prototype lặp và phản hồi là cốt lõi.

### 4. Diffusion — D

**EN:** Forward corrupts data and reverse learns denoising.
**VI:** Forward làm nhiễu dữ liệu, reverse học khử nhiễu.

- **A — Incorrect / Sai:** The directions are reversed.
  - VI: Hai chiều bị đảo ngược.
- **B — Incorrect / Sai:** Architecture type does not define diffusion direction.
  - VI: Kiến trúc mạng không quyết định chiều diffusion.
- **C — Incorrect / Sai:** These processing labels do not define diffusion.
  - VI: Các nhãn xử lý này không định nghĩa diffusion.
- **D — Correct / Đúng:** Forward corrupts data and reverse learns denoising.
  - VI: Forward làm nhiễu dữ liệu, reverse học khử nhiễu.

### 5. Multi-head attention — B

**EN:** Heads can learn different relationships.
**VI:** Các head có thể học quan hệ khác nhau.

- **A — Incorrect / Sai:** Standard heads have distinct projections.
  - VI: Các head chuẩn có phép chiếu riêng.
- **B — Correct / Đúng:** Heads can learn different relationships.
  - VI: Các head có thể học quan hệ khác nhau.
- **C — Incorrect / Sai:** Order still needs positional information.
  - VI: Vẫn cần thông tin thứ tự.
- **D — Incorrect / Sai:** Head count alone does not determine parameter count.
  - VI: Số head không tự quyết định số tham số.

### 6. Cosine similarity — B

**EN:** Cosine compares embedding directions.
**VI:** Cosine so sánh hướng vector nhúng.

- **A — Incorrect / Sai:** Hamming counts differing positions.
  - VI: Hamming đếm vị trí khác nhau.
- **B — Correct / Đúng:** Cosine compares embedding directions.
  - VI: Cosine so sánh hướng vector nhúng.
- **C — Incorrect / Sai:** Jaccard compares set overlap.
  - VI: Jaccard đo giao trên hợp của tập hợp.
- **D — Incorrect / Sai:** Euclidean can also compare embeddings but cosine is a common choice.
  - VI: Euclidean cũng dùng được nhưng cosine là lựa chọn phổ biến.

### 7. Stratified cross-validation — B

**EN:** Stratification approximately preserves class ratios.
**VI:** Stratification giữ gần đúng tỷ lệ lớp.

- **A — Incorrect / Sai:** A single split may be sensitive to sampling.
  - VI: Một lần chia có thể nhạy với lấy mẫu.
- **B — Correct / Đúng:** Stratification approximately preserves class ratios.
  - VI: Stratification giữ gần đúng tỷ lệ lớp.
- **C — Incorrect / Sai:** Bootstrap estimates uncertainty and can be stratified.
  - VI: Bootstrap ước lượng bất định và cũng có thể phân tầng.
- **D — Incorrect / Sai:** Grid search selects settings rather than independently evaluating them.
  - VI: Grid search chọn cấu hình chứ không đánh giá độc lập.

### 8. Transfer learning — C

**EN:** Transfer learning reuses learned representations.
**VI:** Transfer learning tái sử dụng biểu diễn đã học.

- **A — Incorrect / Sai:** Regularization does not transfer knowledge.
  - VI: Regularization không chuyển giao kiến thức.
- **B — Incorrect / Sai:** Random initialization discards pretrained weights.
  - VI: Khởi tạo ngẫu nhiên không tận dụng trọng số cũ.
- **C — Correct / Đúng:** Transfer learning reuses learned representations.
  - VI: Transfer learning tái sử dụng biểu diễn đã học.
- **D — Incorrect / Sai:** Early stopping controls overfitting.
  - VI: Early stopping hạn chế overfitting.

### 9. BLEU and ROUGE — C

**EN:** BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented.
**VI:** BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall.

- **A — Incorrect / Sai:** Neither directly measures these properties.
  - VI: Không chỉ số nào đo trực tiếp hai thuộc tính này.
- **B — Incorrect / Sai:** Both primarily use lexical overlap.
  - VI: Cả hai chủ yếu dựa trên trùng khớp từ.
- **C — Correct / Đúng:** BLEU uses modified n-gram precision and brevity penalty while ROUGE is traditionally recall-oriented.
  - VI: BLEU dùng precision n-gram hiệu chỉnh và phạt quá ngắn, ROUGE truyền thống thiên recall.
- **D — Incorrect / Sai:** Neither measures compute efficiency.
  - VI: Không đo hiệu quả tính toán.

### 10. Zero-shot learning — A

**EN:** Use label descriptions with similarity, NLI or prompting.
**VI:** Kết hợp mô tả nhãn với similarity, NLI hoặc prompting.

- **A — Correct / Đúng:** Use label descriptions with similarity, NLI or prompting.
  - VI: Kết hợp mô tả nhãn với similarity, NLI hoặc prompting.
- **B — Incorrect / Sai:** Rules are not learned zero-shot generalization.
  - VI: Luật không phải khả năng khái quát zero-shot đã học.
- **C — Incorrect / Sai:** Retraining defeats zero-shot adaptation.
  - VI: Huấn luyện lại trái mục tiêu zero-shot.
- **D — Incorrect / Sai:** Task-specific labeled examples contradict zero-shot evaluation.
  - VI: Ví dụ gán nhãn theo tác vụ trái điều kiện zero-shot.

### 11. Cross-validation — A

**EN:** Rotating held-out folds estimates generalization.
**VI:** Luân phiên fold giữ lại để ước lượng khái quát.

- **A — Correct / Đúng:** Rotating held-out folds estimates generalization.
  - VI: Luân phiên fold giữ lại để ước lượng khái quát.
- **B — Incorrect / Sai:** Requires a suitable intervention evaluation setup.
  - VI: Cần thiết kế đánh giá can thiệp phù hợp.
- **C — Incorrect / Sai:** Not a general performance estimation method.
  - VI: Không phải phương pháp đánh giá chung.
- **D — Incorrect / Sai:** A generation method, not validation.
  - VI: Là cách sinh token chứ không phải validation.

### 12. LangChain — C

**EN:** It connects models, tools and data.
**VI:** Kết nối model, tool và dữ liệu.

- **A — Incorrect / Sai:** It is a software framework.
  - VI: Là framework phần mềm.
- **B — Incorrect / Sai:** It is not compression.
  - VI: Không phải công cụ nén.
- **C — Correct / Đúng:** It connects models, tools and data.
  - VI: Kết nối model, tool và dữ liệu.
- **D — Incorrect / Sai:** It is not a hardware resource manager.
  - VI: Không quản lý tài nguyên phần cứng trực tiếp.

### 13. Transformer — B

**EN:** Attention captures long-range dependencies within context limits.
**VI:** Attention học phụ thuộc xa trong giới hạn context.

- **A — Incorrect / Sai:** Translation is an application.
  - VI: Dịch thuật là ứng dụng.
- **B — Correct / Đúng:** Attention captures long-range dependencies within context limits.
  - VI: Attention học phụ thuộc xa trong giới hạn context.
- **C — Incorrect / Sai:** Class tokens are architecture-specific.
  - VI: Class token phụ thuộc kiến trúc.
- **D — Incorrect / Sai:** Embeddings are not unique to Transformers.
  - VI: Embedding không riêng Transformer.

### 14. Fine-tuning evaluation — A

**EN:** Accuracy measures classification quality, subject to class balance.
**VI:** Accuracy đo chất lượng phân loại, cần xét cân bằng lớp.

- **A — Correct / Đúng:** Accuracy measures classification quality, subject to class balance.
  - VI: Accuracy đo chất lượng phân loại, cần xét cân bằng lớp.
- **B — Incorrect / Sai:** Size measures resource footprint.
  - VI: Kích thước đo tài nguyên.
- **C — Incorrect / Sai:** Layer count describes architecture.
  - VI: Số layer mô tả kiến trúc.
- **D — Incorrect / Sai:** Duration measures training cost.
  - VI: Thời gian đo chi phí training.

### 15. Data augmentation — A

**EN:** Label-preserving augmentation increases diversity.
**VI:** Augmentation giữ đúng nhãn làm tăng đa dạng.

- **A — Correct / Đúng:** Label-preserving augmentation increases diversity.
  - VI: Augmentation giữ đúng nhãn làm tăng đa dạng.
- **B — Incorrect / Sai:** Compute can increase.
  - VI: Tính toán có thể tăng.
- **C — Incorrect / Sai:** Architecture is unchanged.
  - VI: Kiến trúc không đổi.
- **D — Incorrect / Sai:** Augmentation deliberately introduces variation.
  - VI: Augmentation chủ động tạo biến thể.

### 16. Layer normalization — B

**EN:** It controls activation scale and supports stable optimization.
**VI:** Kiểm soát thang activation và hỗ trợ tối ưu ổn định.

- **A — Incorrect / Sai:** Normalization adds operations.
  - VI: Chuẩn hóa thêm phép tính.
- **B — Correct / Đúng:** It controls activation scale and supports stable optimization.
  - VI: Kiểm soát thang activation và hỗ trợ tối ưu ổn định.
- **C — Incorrect / Sai:** Affine parameters are not its primary purpose.
  - VI: Tham số affine không phải mục đích chính.
- **D — Incorrect / Sai:** It complements attention.
  - VI: Bổ trợ attention.

### 17. Emotion classification — C

**EN:** An encoder provides bidirectional contextual features.
**VI:** Encoder tạo đặc trưng ngữ cảnh hai chiều.

- **A — Incorrect / Sai:** Reconstruction is not the specified classification architecture.
  - VI: Tái tạo không phải kiến trúc phân loại yêu cầu.
- **B — Incorrect / Sai:** Pairwise similarity is not the stated goal.
  - VI: So sánh cặp không phải mục tiêu.
- **C — Correct / Đúng:** An encoder provides bidirectional contextual features.
  - VI: Encoder tạo đặc trưng ngữ cảnh hai chiều.
- **D — Incorrect / Sai:** SVM can classify but is not a contextual Transformer encoder.
  - VI: SVM có thể phân loại nhưng không phải Transformer encoder.

### 18. Vanishing gradient — D

**EN:** Tiny gradients hinder weight updates.
**VI:** Gradient quá nhỏ cản trở cập nhật trọng số.

- **A — Incorrect / Sai:** Overfitting is a generalization issue.
  - VI: Overfitting là vấn đề khái quát.
- **B — Incorrect / Sai:** This is exploding gradient.
  - VI: Đây là exploding gradient.
- **C — Incorrect / Sai:** Underfitting is a fit-quality issue.
  - VI: Underfitting là vấn đề độ phù hợp.
- **D — Correct / Đúng:** Tiny gradients hinder weight updates.
  - VI: Gradient quá nhỏ cản trở cập nhật trọng số.

### 19. Regex — D

**EN:** Regex matches text patterns.
**VI:** Regex khớp mẫu văn bản.

- **A — Incorrect / Sai:** Multimedia scripting language.
  - VI: Ngôn ngữ script đa phương tiện.
- **B — Incorrect / Sai:** Visualization tool.
  - VI: Công cụ trực quan hóa.
- **C — Incorrect / Sai:** Parses structured data.
  - VI: Phân tích dữ liệu cấu trúc.
- **D — Correct / Đúng:** Regex matches text patterns.
  - VI: Regex khớp mẫu văn bản.

### 20. QKV — C

**EN:** Q expresses what information is sought.
**VI:** Q biểu diễn thông tin cần tìm.

- **A — Incorrect / Sai:** Q K V are projected representations, not position weights.
  - VI: Q K V là biểu diễn qua phép chiếu, không phải trọng số vị trí.
- **B — Incorrect / Sai:** Scores depend jointly on Q and K.
  - VI: Score phụ thuộc cả Q và K.
- **C — Correct / Đúng:** Q expresses what information is sought.
  - VI: Q biểu diễn thông tin cần tìm.
- **D — Incorrect / Sai:** V supplies content for the weighted sum.
  - VI: V cung cấp nội dung cho tổng có trọng số.

### 21. Hyperparameter tuning — B

**EN:** Select settings using validation or cross-validation.
**VI:** Chọn cấu hình bằng validation hoặc cross-validation.

- **A — Incorrect / Sai:** Speed may be one objective but not the only one.
  - VI: Tốc độ có thể là một mục tiêu nhưng không duy nhất.
- **B — Correct / Đúng:** Select settings using validation or cross-validation.
  - VI: Chọn cấu hình bằng validation hoặc cross-validation.
- **C — Incorrect / Sai:** Feature generation is separate.
  - VI: Sinh feature là việc riêng.
- **D — Incorrect / Sai:** Dropout is one possible hyperparameter.
  - VI: Dropout là một hyperparameter có thể điều chỉnh.

### 22. Activation functions — B

**EN:** ReLU is simple and sigmoid maps logits to (0,1).
**VI:** ReLU đơn giản và sigmoid ánh xạ logit vào (0,1).

- **A — Incorrect / Sai:** ReLU is globally nonlinear.
  - VI: ReLU phi tuyến trên toàn miền.
- **B — Correct / Đúng:** ReLU is simple and sigmoid maps logits to (0,1).
  - VI: ReLU đơn giản và sigmoid ánh xạ logit vào (0,1).
- **C — Incorrect / Sai:** Neither guarantees better accuracy.
  - VI: Không hàm nào bảo đảm chính xác hơn.
- **D — Incorrect / Sai:** ReLU is unbounded above.
  - VI: ReLU không bị chặn trên.

### 23. Input screening — A

**EN:** A lightweight classifier can screen before expensive generation.
**VI:** Classifier nhẹ lọc trước khi sinh tốn tài nguyên.

- **A — Correct / Đúng:** A lightweight classifier can screen before expensive generation.
  - VI: Classifier nhẹ lọc trước khi sinh tốn tài nguyên.
- **B — Incorrect / Sai:** Tool schemas do not classify input safety.
  - VI: Schema tool không phân loại an toàn đầu vào.
- **C — Incorrect / Sai:** Generation prompts still invoke the model.
  - VI: Prompt sinh vẫn gọi model.
- **D — Incorrect / Sai:** Reasoning does not directly provide cheap screening.
  - VI: Reasoning không trực tiếp lọc với chi phí thấp.

### 24. t-SNE — B

**EN:** Nonlinear dimensionality reduction for visualization.
**VI:** Giảm chiều phi tuyến để trực quan hóa.

- **A — Incorrect / Sai:** Supervised classification or regression.
  - VI: Phân loại hoặc hồi quy có giám sát.
- **B — Correct / Đúng:** Nonlinear dimensionality reduction for visualization.
  - VI: Giảm chiều phi tuyến để trực quan hóa.
- **C — Incorrect / Sai:** Clustering assigns groups rather than coordinates.
  - VI: Clustering gán nhóm thay vì tọa độ.
- **D — Incorrect / Sai:** Tree ensemble for prediction.
  - VI: Ensemble cây để dự đoán.

### 25. NER — B

**EN:** NER finds entity spans and types.
**VI:** NER tìm đoạn thực thể và loại thực thể.

- **A — Incorrect / Sai:** Text generation is different.
  - VI: Sinh văn bản là tác vụ khác.
- **B — Correct / Đúng:** NER finds entity spans and types.
  - VI: NER tìm đoạn thực thể và loại thực thể.
- **C — Incorrect / Sai:** Sentiment classifies opinions or emotions.
  - VI: Sentiment phân loại quan điểm hoặc cảm xúc.
- **D — Incorrect / Sai:** Translation converts languages.
  - VI: Dịch chuyển đổi ngôn ngữ.

</details>
