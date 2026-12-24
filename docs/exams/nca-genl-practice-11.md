# NCA-GENL Practice Exam 11

Đề luyện tập độc lập gồm 50 câu song ngữ Anh–Việt từ tệp `nca-genl-practice-11.json` do người dùng cung cấp. [Tải dữ liệu JSON](./nca-genl-practice-11.json).

## Hướng dẫn làm bài

- Thời gian làm bài trên trang học tập là **60 phút**.
- **40 câu một đáp án** và **10 câu nhiều đáp án**. Với câu nhiều đáp án, chọn đúng toàn bộ phương án theo số lượng được nêu trong câu hỏi để được điểm.
- Mỗi câu đúng được 1 điểm. Mở mục đáp án sau khi hoàn thành bài. Trên trang học tập, nút dịch từng câu chuyển câu hỏi, lựa chọn và lời giải sang tiếng Việt.

| Miền kiến thức | Câu hỏi | Tỷ lệ |
| :--- | ---: | ---: |
| Core Machine Learning and AI Knowledge | 1–15 (15) | 30% |
| Data Analysis | 16–22 (7) | 14% |
| Experimentation | 23–33 (11) | 22% |
| Software Development | 34–45 (12) | 24% |
| Trustworthy AI | 46–50 (5) | 10% |

## Câu hỏi

### 1. A decision tree scores 99% on training data and 68% on validation data. Both sets come from the same distribution. Which experiment most directly tests whether excessive model complexity is responsible?

**VI** · Cây quyết định đạt 99% trên tập train và 68% trên validation. Hai tập cùng phân phối. Thử nghiệm nào trực tiếp nhất để kiểm tra liệu mô hình quá phức tạp?

- **A.** Switch validation accuracy to training accuracy — Thay accuracy validation bằng accuracy train
- **B.** Increase the size of the test set only — Chỉ tăng kích thước tập test
- **C.** Limit tree depth and compare validation performance — Giới hạn độ sâu cây và so sánh kết quả validation
- **D.** Increase tree depth while keeping the data fixed — Tăng độ sâu cây, giữ nguyên dữ liệu

### 2. An agent learns a sequence of actions in a simulator where only the final outcome produces a reward. What distinguishes this setup from ordinary supervised classification?

**VI** · Agent học chuỗi hành động trong mô phỏng chỉ có phần thưởng ở kết quả cuối. Điều gì phân biệt thiết lập này với phân loại có giám sát thông thường?

- **A.** The model must cluster observations before every action — Model phải phân cụm quan sát trước mỗi hành động
- **B.** Rewards must be available for every intermediate action — Phải có phần thưởng cho mọi hành động trung gian
- **C.** Each input must have a ground-truth action label — Mỗi đầu vào phải có nhãn hành động chuẩn
- **D.** Actions affect subsequent states and the agent optimizes expected cumulative reward — Hành động ảnh hưởng trạng thái tiếp theo và agent tối ưu kỳ vọng tổng phần thưởng

### 3. A small labeled dataset is available for detecting defects in product images. Which approach best exploits a model already trained on millions of general images?

**VI** · Có tập ảnh sản phẩm được gán nhãn nhỏ để phát hiện lỗi. Cách nào tận dụng tốt nhất model đã train trên hàng triệu ảnh phổ thông?

- **A.** Use the pretrained model's original classes as defect labels without checking — Dùng các lớp gốc làm nhãn lỗi mà không kiểm tra
- **B.** Initialize from pretrained weights and adapt on labeled defect examples — Khởi tạo từ trọng số pretrained và thích nghi trên các ảnh lỗi có nhãn
- **C.** Initialize randomly and discard all prior weights — Khởi tạo ngẫu nhiên và bỏ toàn bộ trọng số cũ
- **D.** Train only on unlabeled validation examples using class labels — Chỉ train trên mẫu validation không nhãn bằng nhãn lớp

### 4. Embedding u=(1,2) is compared with v=(2,4) and w=(-1,-2). Which pair has the highest cosine similarity?

**VI** · Embedding u=(1,2) được so với v=(2,4) và w=(-1,-2). Cặp nào có cosine similarity cao nhất?

- **A.** Both pairs have similarity zero — Cả hai cặp có độ tương đồng bằng 0
- **B.** Both have equal similarity because vector magnitudes differ — Cả hai bằng nhau vì độ lớn vector khác nhau
- **C.** u and v — u và v
- **D.** u and w — u và w

### 5. For standard dense self-attention, a sequence length doubles from 1,024 to 2,048 while hidden size stays fixed. Approximately how does the number of attention score entries per head change?

**VI** · Với self-attention dense chuẩn, độ dài chuỗi tăng từ 1.024 lên 2.048, hidden size giữ nguyên. Số phần tử điểm attention mỗi head thay đổi khoảng bao nhiêu?

- **A.** Eight times — Gấp tám
- **B.** Two times — Gấp hai
- **C.** Unchanged — Không đổi
- **D.** Four times — Gấp bốn

### 6. Which TWO properties describe standard multi-head attention?

**VI** · Hai đặc điểm nào mô tả multi-head attention tiêu chuẩn?

- **A.** The number of heads must equal the number of input tokens — Số head phải bằng số token đầu vào
- **B.** Head outputs are combined and typically projected back to model dimension — Đầu ra các head được kết hợp và thường chiếu về chiều model
- **C.** All heads must use identical learned projection weights — Mọi head phải dùng trọng số chiếu giống nhau
- **D.** Different heads can learn distinct query-key-value projections — Các head có thể học phép chiếu query-key-value khác nhau

### 7. A pretraining task hides selected tokens inside a sentence and predicts them using both preceding and following visible tokens. Which objective is this?

**VI** · Tác vụ pretraining che một số token trong câu rồi dự đoán bằng token thấy được trước và sau. Đây là mục tiêu nào?

- **A.** Contrastive image-text alignment — Căn chỉnh ảnh-văn bản tương phản
- **B.** Masked language modeling — Masked language modeling
- **C.** Sequence-level reward maximization — Tối đa phần thưởng cấp chuỗi
- **D.** Causal next-token prediction — Dự đoán token tiếp theo nhân quả

### 8. A finance model understands instruction formats but struggles with specialized terminology. A large unlabeled finance corpus is available. Which adaptation most directly targets domain language knowledge?

**VI** · Model tài chính hiểu định dạng chỉ thị nhưng yếu thuật ngữ chuyên ngành. Có corpus tài chính không nhãn lớn. Phương pháp nào trực tiếp nhắm đến kiến thức ngôn ngữ chuyên ngành?

- **A.** Continued pretraining on the domain corpus — Tiền huấn luyện tiếp trên corpus chuyên ngành
- **B.** Supervised instruction tuning without instruction-response examples — Tinh chỉnh chỉ thị có giám sát mà không có cặp chỉ thị-trả lời
- **C.** Preference optimization on nonexistent ranked responses — Tối ưu sở thích trên câu trả lời xếp hạng không tồn tại
- **D.** Increase top-k at inference — Tăng top-k khi inference

### 9. Human annotators rank two answers to each prompt by helpfulness. Which data signal is most directly provided by these annotations?

**VI** · Người gán nhãn xếp hạng hai câu trả lời cho mỗi prompt theo độ hữu ích. Tín hiệu trực tiếp nhất là gì?

- **A.** Unlabeled document clusters — Cụm tài liệu không nhãn
- **B.** Exact next-token probabilities — Xác suất token tiếp theo chính xác
- **C.** A complete ground-truth answer for every prompt — Đáp án chuẩn đầy đủ cho mọi prompt
- **D.** Relative preferences between candidate responses — Sở thích tương đối giữa các câu trả lời ứng viên

### 10. A support search must find exact error codes as well as paraphrased descriptions of the same error. Which retrieval design best suits both?

**VI** · Tìm kiếm hỗ trợ phải tìm mã lỗi chính xác và mô tả diễn đạt khác nhau của cùng lỗi. Thiết kế truy xuất nào phù hợp cả hai?

- **A.** Use lexical retrieval but discard documents containing rare terms — Dùng từ khóa nhưng bỏ tài liệu chứa thuật ngữ hiếm
- **B.** Use semantic retrieval only and remove all error-code text — Chỉ dùng truy xuất ngữ nghĩa và bỏ mọi mã lỗi
- **C.** Combine lexical retrieval and dense semantic retrieval — Kết hợp truy xuất từ khóa và truy xuất ngữ nghĩa dense
- **D.** Replace retrieval with random sampling — Thay truy xuất bằng lấy mẫu ngẫu nhiên

### 11. A retriever returns 100 candidate passages quickly, but relevant passages often rank near position 30. Only five passages fit the prompt. What is the most targeted change?

**VI** · Retriever trả nhanh 100 đoạn ứng viên, nhưng đoạn liên quan thường ở vị trí khoảng 30. Prompt chỉ chứa được năm đoạn. Thay đổi nào nhắm đúng vấn đề nhất?

- **A.** Fine-tune the tokenizer to reduce vocabulary size — Tinh chỉnh tokenizer để giảm từ vựng
- **B.** Reduce candidate retrieval to five before reranking — Giảm số ứng viên truy xuất còn năm trước rerank
- **C.** Rerank the candidates with a stronger query-passage relevance model — Xếp hạng lại ứng viên bằng model đánh giá liên quan query-passage tốt hơn
- **D.** Increase the generator temperature — Tăng temperature generator

### 12. A model inconsistently extracts invoice fields. Which TWO prompt changes help clarify the task without changing model weights?

**VI** · Model trích xuất trường hóa đơn thiếu nhất quán. Hai thay đổi prompt nào giúp làm rõ tác vụ mà không đổi trọng số?

- **A.** Provide representative examples including missing fields — Đưa ví dụ đại diện kể cả trường bị thiếu
- **B.** Specify field names and the expected output format — Chỉ định tên trường và định dạng đầu ra mong muốn
- **C.** Increase optimizer momentum — Tăng momentum optimizer
- **D.** Add contradictory instructions for ambiguous invoices — Thêm chỉ thị mâu thuẫn cho hóa đơn nhập nhằng

### 13. A RAG system indexes long technical manuals. Which THREE considerations are relevant when selecting chunk size and overlap?

**VI** · Hệ thống RAG lập chỉ mục tài liệu kỹ thuật dài. Ba yếu tố nào liên quan khi chọn kích thước chunk và overlap?

- **A.** Respect the embedding model's input limit — Tôn trọng giới hạn đầu vào model embedding
- **B.** Set overlap equal to the full chunk length for all documents — Đặt overlap bằng toàn bộ chiều dài chunk cho mọi tài liệu
- **C.** Preserve enough neighboring context to interpret a passage — Giữ đủ context lân cận để hiểu đoạn
- **D.** Force every chunk to be identical in meaning — Buộc mọi chunk có cùng ý nghĩa
- **E.** Measure retrieval quality and index redundancy on representative queries — Đo chất lượng truy xuất và độ dư thừa chỉ mục trên truy vấn đại diện

### 14. In sequence generation, which strategy maintains several high-scoring partial sequences and expands them across decoding steps?

**VI** · Trong sinh chuỗi, chiến lược nào duy trì nhiều chuỗi chưa hoàn chỉnh điểm cao và mở rộng qua các bước decoding?

- **A.** Beam search — Beam search
- **B.** Teacher forcing — Teacher forcing
- **C.** Greedy decoding — Greedy decoding
- **D.** Single-sample nucleus decoding — Nucleus decoding lấy một mẫu

### 15. A text model learns p(x) and can sample new text x. A sentiment classifier learns p(y given x). What best describes the distinction?

**VI** · Model văn bản học p(x) và có thể sinh văn bản x mới. Bộ phân loại cảm xúc học p(y given x). Khác biệt nào đúng nhất?

- **A.** The first models the data distribution; the second models labels conditional on inputs — Model đầu mô hình hóa phân phối dữ liệu; model sau mô hình hóa nhãn có điều kiện theo đầu vào
- **B.** The generative model must have labeled sentiment examples — Model sinh bắt buộc có ví dụ cảm xúc gán nhãn
- **C.** The classifier cannot use neural networks — Bộ phân loại không thể dùng mạng neural
- **D.** Both must generate images — Cả hai phải sinh ảnh

### 16. A standard scaler is used before model training. When should its means and standard deviations be computed?

**VI** · Standard scaler được dùng trước huấn luyện. Nên tính trung bình và độ lệch chuẩn khi nào?

- **A.** Fit independently on the final test set before deployment — Fit riêng trên test cuối trước triển khai
- **B.** Fit on all samples before splitting — Fit trên mọi mẫu trước chia tập
- **C.** Fit using only positive test examples — Fit chỉ trên mẫu test dương
- **D.** Fit on training data only, then transform validation and test using those statistics — Fit chỉ trên train, sau đó transform validation và test bằng thống kê đó

### 17. A feature matrix has 100 correlated numeric columns. Which method creates orthogonal linear components ordered by explained variance?

**VI** · Ma trận đặc trưng có 100 cột số tương quan. Phương pháp nào tạo thành phần tuyến tính trực giao sắp theo phương sai giải thích?

- **A.** Random oversampling — Lấy mẫu tăng ngẫu nhiên
- **B.** Principal component analysis — Phân tích thành phần chính
- **C.** K-nearest-neighbor classification — Phân loại KNN
- **D.** One-hot encoding — Mã hóa one-hot

### 18. A NumPy matrix X has shape (64, 128), with rows representing documents. What is the shape of X.mean(axis=0) with default keepdims?

**VI** · Ma trận NumPy X shape (64,128), mỗi hàng là tài liệu. Shape của X.mean(axis=0) với keepdims mặc định là gì?

- **A.** (128,) — (128,)
- **B.** (64,) — (64,)
- **C.** (64,128) — (64,128)
- **D.** (1,128) — (1,128)

### 19. An evaluation table contains model_id, query_id and latency_ms. Which operation yields one mean latency per model?

**VI** · Bảng đánh giá có model_id, query_id và latency_ms. Phép toán nào cho một độ trễ trung bình mỗi model?

- **A.** df['latency_ms'].mean() — df['latency_ms'].mean()
- **B.** df.sort_values('latency_ms') — df.sort_values('latency_ms')
- **C.** df.groupby('query_id')['latency_ms'].mean() — df.groupby('query_id')['latency_ms'].mean()
- **D.** df.groupby('model_id')['latency_ms'].mean() — df.groupby('model_id')['latency_ms'].mean()

### 20. A latency dataset contains a small number of extreme high values. Which TWO statistics are less sensitive to those extremes than the mean or standard deviation?

**VI** · Dữ liệu latency có ít giá trị cực cao. Hai thống kê nào ít nhạy với cực trị hơn mean hoặc độ lệch chuẩn?

- **A.** Variance — Phương sai
- **B.** Median — Trung vị
- **C.** Maximum — Giá trị lớn nhất
- **D.** Interquartile range (IQR) — Khoảng tứ phân vị (IQR)

### 21. An analyst wants to inspect whether prompt length and response latency have a nonlinear relationship. Which plot should be used first?

**VI** · Nhà phân tích muốn xem độ dài prompt và latency có quan hệ phi tuyến không. Nên dùng biểu đồ nào trước?

- **A.** Separate pie charts of each variable — Hai biểu đồ tròn riêng cho từng biến
- **B.** Scatter plot of paired prompt lengths and latencies — Biểu đồ phân tán các cặp độ dài prompt và latency
- **C.** Histogram of latency with prompt length discarded — Histogram latency bỏ thông tin độ dài prompt
- **D.** Bar chart of the total number of requests only — Biểu đồ cột chỉ tổng số request

### 22. A dataset contains several messages from each customer. The intended evaluation measures performance on entirely new customers. How should splits be formed?

**VI** · Dataset có nhiều tin nhắn mỗi khách hàng. Đánh giá nhằm đo hiệu năng trên khách hàng hoàn toàn mới. Nên chia tập thế nào?

- **A.** Randomly split every message without considering customer identity — Chia ngẫu nhiên từng tin nhắn bỏ qua ID khách hàng
- **B.** Duplicate rare customers across all splits — Nhân bản khách hàng hiếm sang mọi tập
- **C.** Use every customer's first message in training and remaining messages in test — Dùng tin nhắn đầu mỗi khách vào train và còn lại vào test
- **D.** Assign each customer to exactly one split — Gán mỗi khách hàng vào đúng một tập

### 23. A binary dataset has 4% positive labels. Records are independent and identically distributed. Which five-fold method best preserves the positive proportion in each validation fold?

**VI** · Dataset nhị phân có 4% nhãn dương, bản ghi độc lập và cùng phân phối. Cách chia 5 fold nào giữ tỷ lệ dương từng fold validation tốt nhất?

- **A.** Stratified K-fold — Stratified K-fold
- **B.** Train-test split repeated without stratification — Chia train-test lặp không phân tầng
- **C.** Ordinary K-fold with rows sorted by label — K-fold thường với hàng sắp theo nhãn
- **D.** Leave-one-out validation — Validation leave-one-out

### 24. A detector has precision 0.8 and recall 0.5. Approximately what is its F1 score?

**VI** · Detector có precision 0,8 và recall 0,5. F1 xấp xỉ bao nhiêu?

- **A.** 0.800 — 0,800
- **B.** 0.400 — 0,400
- **C.** 0.615 — 0,615
- **D.** 0.650 — 0,650

### 25. Two regression models have identical MAE, but model B makes several unusually large errors. Which metric is especially useful for exposing those large errors?

**VI** · Hai model hồi quy có cùng MAE, nhưng B có vài sai số rất lớn. Metric nào hữu ích để bộc lộ các sai số lớn?

- **A.** BLEU — BLEU
- **B.** RMSE — RMSE
- **C.** Recall@k — Recall@k
- **D.** Accuracy — Accuracy

### 26. An automatic translation system improves BLEU but humans find some translations less faithful. What is the best interpretation?

**VI** · Hệ thống dịch tự động tăng BLEU nhưng người đánh giá thấy một số bản dịch kém trung thành hơn. Diễn giải nào tốt nhất?

- **A.** Human judgment must be invalid whenever BLEU rises — Đánh giá người luôn sai khi BLEU tăng
- **B.** N-gram overlap improved, but semantic fidelity requires additional evaluation — Độ trùng n-gram tăng, nhưng độ trung thành ngữ nghĩa cần đánh giá thêm
- **C.** BLEU directly guarantees factual equivalence — BLEU trực tiếp đảm bảo tương đương sự thật
- **D.** BLEU measures inference throughput rather than quality — BLEU đo throughput inference thay vì chất lượng

### 27. The first relevant result is at rank 4 for query A and rank 2 for query B. With one relevant hit considered per query, what is the mean reciprocal rank (MRR)?

**VI** · Kết quả liên quan đầu tiên ở hạng 4 cho query A và hạng 2 cho query B. Xét hit liên quan đầu mỗi query, MRR bằng bao nhiêu?

- **A.** 0.375 — 0,375
- **B.** 0.750 — 0,750
- **C.** 0.333 — 0,333
- **D.** 3.000 — 3,000

### 28. A team tunes learning rate and weight decay across 40 trials. Which TWO practices preserve a credible estimate of generalization?

**VI** · Nhóm tinh chỉnh learning rate và weight decay qua 40 thử nghiệm. Hai thực hành nào giữ ước lượng khả năng khái quát đáng tin?

- **A.** Select hyperparameters using validation performance — Chọn siêu tham số bằng kết quả validation
- **B.** Evaluate the selected configuration on an untouched test set — Đánh giá cấu hình đã chọn trên test chưa sử dụng
- **C.** Report training loss as the only generalization metric — Chỉ báo training loss làm metric khái quát
- **D.** Select the trial with highest final test score — Chọn thử nghiệm có điểm test cuối cao nhất

### 29. A RAG pipeline uses query rewriting, hybrid retrieval and reranking. Which experimental design best estimates the incremental effect of reranking in the full system?

**VI** · Pipeline RAG dùng query rewriting, hybrid retrieval và rerank. Thiết kế nào ước lượng tốt nhất tác dụng tăng thêm của rerank trong hệ đầy đủ?

- **A.** Compare the full system to the same system with reranking disabled — So hệ đầy đủ với chính hệ đó nhưng tắt rerank
- **B.** Compare against a different model on a different test set — So với model khác trên test khác
- **C.** Change the retriever whenever reranking is removed — Đổi retriever mỗi khi bỏ rerank
- **D.** Disable all three components at once — Tắt cả ba thành phần cùng lúc

### 30. An online assistant rolls out a new prompt to randomly assigned users. Each user may submit multiple requests. Which assignment is best if consistent user experience matters?

**VI** · Trợ lý online triển khai prompt mới cho người dùng được phân ngẫu nhiên. Mỗi user có nhiều request. Nên phân nhóm thế nào nếu cần trải nghiệm nhất quán?

- **A.** Assign users persistently to one variant — Gán cố định mỗi user vào một biến thể
- **B.** Move users to the new variant after they rate the old one poorly — Chuyển user sang biến thể mới sau khi chấm biến thể cũ kém
- **C.** Send easier questions to the new variant — Gửi câu dễ cho biến thể mới
- **D.** Select the variant separately for each token — Chọn biến thể riêng từng token

### 31. A customer-support LLM is being compared with a baseline before release. Which THREE metrics directly assess the stated goals of answer correctness, responsiveness and operational affordability?

**VI** · LLM hỗ trợ khách hàng được so với baseline trước release. Ba metric nào trực tiếp đánh giá các mục tiêu đúng câu trả lời, phản hồi nhanh và chi phí vận hành hợp lý?

- **A.** Cost per completed request — Chi phí mỗi request hoàn thành
- **B.** Accuracy against a representative answer rubric — Độ đúng theo rubric câu trả lời đại diện
- **C.** End-to-end request latency percentiles — Các phân vị độ trễ request đầu-cuối
- **D.** Number of repository commits — Số commit repository
- **E.** Number of characters in the model name — Số ký tự tên model

### 32. Training with batch size 32 exceeds GPU memory. The team wants an effective batch size of 32 on one GPU without storing activations for all 32 examples simultaneously. Which technique fits?

**VI** · Train batch size 32 vượt bộ nhớ GPU. Nhóm muốn effective batch size 32 trên một GPU mà không lưu activation cả 32 mẫu đồng thời. Kỹ thuật nào phù hợp?

- **A.** Accumulate gradients over smaller microbatches before the optimizer step — Tích lũy gradient qua microbatch nhỏ trước bước optimizer
- **B.** Use beam search during training — Dùng beam search khi train
- **C.** Increase maximum input length — Tăng độ dài đầu vào tối đa
- **D.** Perform an optimizer step after each token regardless of batch size — Thực hiện optimizer step sau mỗi token bất kể batch size

### 33. A classifier's decision threshold is raised from 0.3 to 0.7 with unchanged prediction scores. Which result is guaranteed for the set of predicted positives?

**VI** · Threshold quyết định tăng từ 0,3 lên 0,7 với điểm dự đoán không đổi. Điều gì chắc chắn với tập dự đoán dương?

- **A.** Recall must increase — Recall phải tăng
- **B.** Precision must strictly increase — Precision phải tăng nghiêm ngặt
- **C.** ROC-AUC must decrease — ROC-AUC phải giảm
- **D.** It cannot contain more examples than before — Không thể chứa nhiều mẫu hơn trước

### 34. A workload applies the same independent arithmetic operation to millions of array elements. Why can a GPU be a good fit?

**VI** · Workload áp dụng cùng phép toán độc lập lên hàng triệu phần tử mảng. Vì sao GPU phù hợp?

- **A.** A GPU eliminates all memory access — GPU loại bỏ mọi truy cập bộ nhớ
- **B.** A GPU executes every individual instruction faster than any CPU — GPU chạy từng lệnh luôn nhanh hơn mọi CPU
- **C.** Many independent operations can run in parallel — Nhiều phép toán độc lập có thể chạy song song
- **D.** The workload must use a recurrent neural network — Workload bắt buộc dùng mạng recurrent

### 35. A Python loop copies a tiny tensor from CPU to GPU, runs one small operation, and copies it back thousands of times. What change most directly reduces transfer overhead?

**VI** · Vòng lặp Python chép tensor nhỏ CPU sang GPU, chạy một phép toán nhỏ rồi chép ngược hàng nghìn lần. Thay đổi nào trực tiếp giảm overhead truyền?

- **A.** Copy every intermediate tensor to CPU for all operations — Chép mọi tensor trung gian về CPU cho mọi phép toán
- **B.** Increase the number of logging statements per iteration — Tăng số log mỗi vòng
- **C.** Batch operations and keep intermediate tensors on the GPU — Gom phép toán và giữ tensor trung gian trên GPU
- **D.** Use smaller transfers more frequently — Truyền nhỏ hơn nhưng thường xuyên hơn

### 36. Ignoring metadata, caches and runtime overhead, approximately how much memory do 7 billion FP16 parameters require in decimal GB?

**VI** · Bỏ qua metadata, cache và overhead runtime, 7 tỷ tham số FP16 cần khoảng bao nhiêu GB thập phân?

- **A.** 14 GB — 14 GB
- **B.** 7 GB — 7 GB
- **C.** 28 GB — 28 GB
- **D.** 3.5 GB — 3,5 GB

### 37. Which TWO approaches can reduce a deployed model's computational burden through model compression?

**VI** · Hai phương pháp nào có thể giảm tải tính toán của model triển khai thông qua nén model?

- **A.** Prune weights or structures when supported by efficient execution — Cắt tỉa trọng số hoặc cấu trúc khi thực thi hiệu quả được hỗ trợ
- **B.** Train a smaller student using a larger teacher's outputs — Train student nhỏ hơn bằng đầu ra teacher lớn
- **C.** Duplicate every layer in the network — Nhân đôi mọi layer trong mạng
- **D.** Increase hidden size without changing architecture efficiency — Tăng hidden size mà không thay hiệu quả kiến trúc

### 38. A team has PyTorch and ONNX models and wants one standardized inference-serving layer for models from multiple frameworks. Which component is best suited among these options?

**VI** · Nhóm có model PyTorch và ONNX, muốn một lớp phục vụ inference chuẩn hóa cho nhiều framework. Thành phần nào phù hợp nhất?

- **A.** A notebook used as a training log — Notebook làm log train
- **B.** NVIDIA Triton Inference Server — NVIDIA Triton Inference Server
- **C.** RAPIDS cuML as an HTTP gateway — RAPIDS cuML làm HTTP gateway
- **D.** CUDA compiler alone — Chỉ trình biên dịch CUDA

### 39. A research team wants a NVIDIA toolkit for developing and customizing large language models rather than a ready-to-call inference API alone. Which choice is closest to that goal?

**VI** · Nhóm nghiên cứu muốn toolkit NVIDIA để phát triển và tùy chỉnh LLM thay vì chỉ API inference có sẵn. Lựa chọn nào gần mục tiêu nhất?

- **A.** NumPy — NumPy
- **B.** NVIDIA NIM alone — Chỉ NVIDIA NIM
- **C.** RAPIDS cuDF — RAPIDS cuDF
- **D.** NVIDIA NeMo — NVIDIA NeMo

### 40. A chatbot takes 10 seconds to generate an answer, but the product team wants users to see the initial text sooner without changing model weights. Which technique directly improves perceived responsiveness?

**VI** · Chatbot mất 10 giây sinh câu trả lời, nhóm muốn user thấy văn bản đầu tiên sớm hơn mà không đổi trọng số. Kỹ thuật nào trực tiếp tăng cảm nhận phản hồi?

- **A.** Buffer all generated tokens before sending any — Đệm toàn bộ token trước khi gửi
- **B.** Increase the maximum response length — Tăng độ dài phản hồi tối đa
- **C.** Run a larger model without streaming — Chạy model lớn hơn không streaming
- **D.** Stream generated tokens as they become available — Stream token được sinh ngay khi có

### 41. A server receives and starts processing a request at t=0, emits its first token at t=0.8 s and its final token at t=4.8 s. What is time to first token measured from server receipt?

**VI** · Server nhận và bắt đầu xử lý request ở t=0, phát token đầu tại t=0,8 giây và token cuối tại t=4,8 giây. TTFT tính từ lúc server nhận bằng bao nhiêu?

- **A.** 4.0 s — 4,0 giây
- **B.** 0.8 s — 0,8 giây
- **C.** 5.6 s — 5,6 giây
- **D.** 4.8 s — 4,8 giây

### 42. An application calls a remote inference API under variable load. Which THREE controls improve resilience while avoiding retry storms?

**VI** · Ứng dụng gọi API inference từ xa dưới tải biến động. Ba biện pháp nào tăng khả năng phục hồi đồng thời tránh bão retry?

- **A.** Disable all client and server rate limits — Tắt mọi giới hạn tốc độ client và server
- **B.** Limit concurrent requests and apply backpressure — Giới hạn request đồng thời và áp dụng backpressure
- **C.** Set bounded request timeouts — Đặt timeout request có giới hạn
- **D.** Retry all errors infinitely without delay — Retry vô hạn mọi lỗi không chờ
- **E.** Use capped exponential backoff with jitter for transient failures — Dùng exponential backoff có giới hạn và jitter cho lỗi tạm thời

### 43. A PyTorch model contains dropout and batch normalization. Which step changes these layers to evaluation behavior before inference?

**VI** · Model PyTorch có dropout và batch normalization. Bước nào chuyển các layer này sang hành vi đánh giá trước inference?

- **A.** model.train() — model.train()
- **B.** model.eval() — model.eval()
- **C.** torch.no_grad() alone — Chỉ torch.no_grad()
- **D.** optimizer.zero_grad() — optimizer.zero_grad()

### 44. A full model fits on one GPU, and independent inference requests saturate that GPU. Which TWO statements are correct about horizontal replication?

**VI** · Model đầy đủ vừa một GPU và request inference độc lập làm bão hòa GPU. Hai nhận định nào đúng về nhân bản ngang?

- **A.** Replication automatically doubles the context limit of each request — Nhân bản tự động tăng gấp đôi giới hạn context mỗi request
- **B.** Each replica can serve independent requests in parallel — Mỗi replica có thể phục vụ request độc lập song song
- **C.** Every replica must hold a different subset of the model weights — Mỗi replica bắt buộc giữ tập con trọng số khác nhau
- **D.** A load balancer can distribute requests among replicas — Load balancer có thể phân phối request giữa replica

### 45. Two deployments use identical weights but produce different token sequences for the same text. The team discovers their tokenizer files differ. What should be versioned together to prevent this mismatch?

**VI** · Hai triển khai dùng trọng số giống nhau nhưng cho chuỗi token khác với cùng văn bản. Nhóm phát hiện file tokenizer khác nhau. Nên version chung những gì để tránh sai lệch?

- **A.** Only the HTTP port number — Chỉ cổng HTTP
- **B.** Weights, tokenizer and associated model configuration — Trọng số, tokenizer và cấu hình model liên quan
- **C.** Only the training loss chart — Chỉ biểu đồ training loss
- **D.** Only the model display name — Chỉ tên hiển thị model

### 46. A speech model is trained mostly on recordings from quiet offices. It performs poorly in noisy factories. Which data issue most plausibly explains this gap?

**VI** · Model giọng nói train chủ yếu trên ghi âm văn phòng yên tĩnh. Model hoạt động kém trong nhà máy ồn. Vấn đề dữ liệu nào giải thích hợp lý nhất?

- **A.** The inference server necessarily uses FP32 — Inference server chắc chắn dùng FP32
- **B.** The dataset necessarily contains incorrect labels in every row — Dataset chắc chắn có nhãn sai ở mọi hàng
- **C.** Training data is not representative of deployment conditions — Dữ liệu train không đại diện điều kiện triển khai
- **D.** There are necessarily too many classes — Chắc chắn có quá nhiều lớp

### 47. An organization replaces customer names in a dataset with stable random IDs, retaining a separate mapping table. Which statement is most accurate?

**VI** · Tổ chức thay tên khách hàng trong dataset bằng ID ngẫu nhiên cố định, giữ bảng ánh xạ riêng. Nhận định nào chính xác nhất?

- **A.** This guarantees irreversible anonymization — Đảm bảo ẩn danh không thể đảo ngược
- **B.** All remaining fields are automatically non-sensitive — Mọi trường còn lại tự động không nhạy cảm
- **C.** The mapping can now be shared publicly without risk — Có thể công khai bảng ánh xạ không rủi ro
- **D.** This is pseudonymization; reidentification may remain possible — Đây là giả danh hóa; vẫn có thể tái nhận diện

### 48. A team uses SHAP values to explain a model's prediction for a specific record. Which interpretation is appropriate?

**VI** · Nhóm dùng giá trị SHAP giải thích dự đoán model cho một bản ghi. Diễn giải nào phù hợp?

- **A.** They guarantee the model has no bias — Chúng đảm bảo model không bias
- **B.** They provide the exact training example behind every prediction — Chúng cung cấp mẫu train chính xác phía sau mọi dự đoán
- **C.** They attribute prediction contributions to features relative to a reference under chosen assumptions — Chúng quy đóng góp dự đoán cho đặc trưng so với tham chiếu theo giả định đã chọn
- **D.** They establish that each feature causally changes the real-world outcome — Chúng chứng minh mỗi đặc trưng gây thay đổi kết quả thực tế

### 49. A team plans to collect public web text for commercial model training. Which TWO checks support responsible dataset governance?

**VI** · Nhóm dự định thu thập văn bản web công khai để train model thương mại. Hai kiểm tra nào hỗ trợ quản trị dataset có trách nhiệm?

- **A.** Record source provenance and applicable license or usage conditions — Ghi nguồn gốc và giấy phép hoặc điều kiện sử dụng áp dụng
- **B.** Delete provenance records once tokenization finishes — Xóa thông tin nguồn sau tokenization
- **C.** Assume all publicly visible material has unrestricted training rights — Giả định mọi nội dung công khai đều có quyền train không hạn chế
- **D.** Review data for personal information and applicable collection restrictions — Rà soát thông tin cá nhân và giới hạn thu thập áp dụng

### 50. A deployed assistant passes pre-release evaluations but user complaints about unsupported citations rise after a knowledge-base update. Which response best supports trustworthy operation?

**VI** · Trợ lý đã qua đánh giá trước release nhưng khiếu nại về trích dẫn thiếu căn cứ tăng sau cập nhật kho tri thức. Phản ứng nào hỗ trợ vận hành đáng tin nhất?

- **A.** Replace citation checks with output length monitoring — Thay kiểm tra trích dẫn bằng theo dõi độ dài đầu ra
- **B.** Suppress complaints in the dashboard to preserve reported performance — Ẩn khiếu nại trên dashboard để giữ hiệu năng báo cáo
- **C.** Investigate failing cases, reevaluate grounding, and roll back or mitigate the change if needed — Điều tra ca lỗi, đánh giá lại grounding và rollback hoặc giảm thiểu thay đổi nếu cần
- **D.** Ignore complaints because the model passed the original test — Bỏ qua khiếu nại vì model đã qua test gốc

## Đáp án và giải thích

<details>
<summary>Mở sau khi làm bài</summary>

| Câu | Đáp án nhanh |
| :--- | :--- |
| 1–5 | 1: C · 2: D · 3: B · 4: C · 5: D |
| 6–10 | 6: B, D · 7: B · 8: A · 9: D · 10: C |
| 11–15 | 11: C · 12: A, B · 13: A, C, E · 14: A · 15: A |
| 16–20 | 16: D · 17: B · 18: A · 19: D · 20: B, D |
| 21–25 | 21: B · 22: D · 23: A · 24: C · 25: B |
| 26–30 | 26: B · 27: A · 28: A, B · 29: A · 30: A |
| 31–35 | 31: A, B, C · 32: A · 33: D · 34: C · 35: C |
| 36–40 | 36: A · 37: A, B · 38: B · 39: D · 40: D |
| 41–45 | 41: B · 42: B, C, E · 43: B · 44: B, D · 45: B |
| 46–50 | 46: C · 47: D · 48: C · 49: A, D · 50: C |

### 1. Bias-variance diagnosis — C

**EN** · Reducing tree depth controls complexity and tests high variance. Deeper trees may worsen it; changing the reported metric or test size does not test complexity.

**VI** · Giảm độ sâu kiểm soát độ phức tạp và kiểm tra phương sai cao. Tăng độ sâu có thể làm nặng hơn; đổi metric hay kích thước test không kiểm tra độ phức tạp.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P11-001`

### 2. Reinforcement learning — D

**EN** · Sequential decisions and delayed reward define the RL problem; labeled actions and dense reward are not prerequisites.

**VI** · Quyết định tuần tự và phần thưởng trễ đặc trưng cho RL; nhãn hành động và phần thưởng dày không phải điều kiện bắt buộc.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P11-002`

### 3. Transfer learning — B

**EN** · Transfer learning reuses general features and adapts to the target task; the other options discard useful information or assume invalid labels.

**VI** · Transfer learning tái sử dụng đặc trưng chung và thích nghi với tác vụ đích; các lựa chọn khác bỏ thông tin hữu ích hoặc giả định nhãn không hợp lệ.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P11-003`

### 4. Cosine similarity — C

**EN** · u and v point in the same direction, so cosine is 1; u and w point in opposite directions, so cosine is -1.

**VI** · u và v cùng hướng nên cosine bằng 1; u và w ngược hướng nên cosine bằng -1.

Core Machine Learning and AI Knowledge · Mục tiêu 1.2 · `GENL-P11-004`

### 5. Self-attention complexity — D

**EN** · The score matrix contains L×L entries, so doubling L quadruples the entries; this does not imply every implementation uses four times total memory.

**VI** · Ma trận điểm có L×L phần tử, nên tăng đôi L làm số phần tử gấp bốn; không có nghĩa mọi triển khai dùng tổng bộ nhớ gấp bốn.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P11-005`

### 6. Multi-head attention — B, D

**EN** · Multiple learned projections permit different relationships; their outputs are combined. Neither identical weights nor a head-per-token rule is required.

**VI** · Nhiều phép chiếu học được cho phép nắm bắt quan hệ khác nhau; đầu ra được kết hợp. Không bắt buộc cùng trọng số hay mỗi token một head.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P11-006`

### 7. Masked language modeling — B

**EN** · Masked language modeling predicts hidden tokens from surrounding context; causal prediction cannot use later tokens at the prediction position.

**VI** · MLM dự đoán token bị che từ context xung quanh; dự đoán nhân quả không dùng token phía sau tại vị trí dự đoán.

Core Machine Learning and AI Knowledge · Mục tiêu 1.3 · `GENL-P11-007`

### 8. Continued pretraining vs SFT — A

**EN** · Continued pretraining learns domain language from unlabeled text. SFT and preference methods need different supervision; top-k changes sampling only.

**VI** · Continued pretraining học ngôn ngữ chuyên ngành từ văn bản không nhãn. SFT và phương pháp preference cần dạng giám sát khác; top-k chỉ đổi sampling.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-008`

### 9. Preference alignment — D

**EN** · Rankings express relative preference, not exact probabilities or complete reference responses. They can support preference-based alignment.

**VI** · Xếp hạng biểu thị sở thích tương đối, không phải xác suất chính xác hay đáp án tham chiếu đầy đủ. Chúng có thể hỗ trợ alignment theo sở thích.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-009`

### 10. Hybrid retrieval — C

**EN** · Hybrid retrieval exploits exact token matching and semantic similarity. Removing codes or rare terms undermines exact matching; random sampling is not relevance retrieval.

**VI** · Hybrid retrieval tận dụng khớp token chính xác và tương đồng ngữ nghĩa. Bỏ mã hay từ hiếm làm yếu khớp chính xác; lấy mẫu ngẫu nhiên không truy xuất theo liên quan.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-010`

### 11. Reranking — C

**EN** · Reranking can promote relevant candidates into the limited context. Sampling temperature and tokenizer changes do not repair ranking; cutting candidates may discard relevant items.

**VI** · Rerank có thể đưa ứng viên liên quan vào context giới hạn. Temperature và tokenizer không sửa thứ hạng; cắt ứng viên có thể bỏ mất đoạn liên quan.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-011`

### 12. Prompt engineering — A, B

**EN** · Clear schema instructions and representative demonstrations reduce ambiguity; optimizer settings require training and contradictory instructions add ambiguity.

**VI** · Chỉ thị schema rõ và ví dụ đại diện giảm nhập nhằng; cấu hình optimizer cần train và chỉ thị mâu thuẫn làm tăng nhập nhằng.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-012`

### 13. Chunking trade-offs — A, C, E

**EN** · Context, encoder limits and evaluation guide chunking. Identical meaning is not a goal; full overlap provides no forward progress in ordinary sliding-window chunking.

**VI** · Context, giới hạn encoder và đánh giá định hướng chunking. Cùng ý nghĩa không phải mục tiêu; overlap toàn phần không tiến được trong chia cửa sổ trượt thông thường.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-013`

### 14. Beam search — A

**EN** · Beam search keeps several hypotheses; greedy keeps one best next token, single-sample decoding samples one trajectory, and teacher forcing uses reference prior tokens during training or evaluation.

**VI** · Beam search giữ nhiều giả thuyết; greedy chọn một token tốt nhất, sampling đơn theo một quỹ đạo, teacher forcing dùng token tham chiếu trước đó khi train hoặc đánh giá.

Core Machine Learning and AI Knowledge · Mục tiêu 1.4 · `GENL-P11-014`

### 15. Generative versus discriminative — A

**EN** · The stated generative objective models data; the discriminative conditional objective predicts labels. Architecture and labeled sentiment data are not implied for both.

**VI** · Mục tiêu sinh nêu trên mô hình hóa dữ liệu; mục tiêu phân biệt có điều kiện dự đoán nhãn. Không suy ra kiến trúc hay yêu cầu nhãn cảm xúc cho cả hai.

Core Machine Learning and AI Knowledge · Mục tiêu 1.1 · `GENL-P11-015`

### 16. Scaling without leakage — D

**EN** · Training-only fit prevents evaluation information from influencing preprocessing and maintains a consistent transform.

**VI** · Fit chỉ trên train tránh thông tin đánh giá ảnh hưởng tiền xử lý và giữ phép biến đổi nhất quán.

Data Analysis · Mục tiêu 2.1 · `GENL-P11-016`

### 17. PCA — B

**EN** · PCA finds orthogonal variance-maximizing directions in centered data; other methods encode categories, classify, or resample.

**VI** · PCA tìm hướng trực giao tối đa phương sai trên dữ liệu đã center; các phương pháp khác mã hóa danh mục, phân loại hoặc lấy mẫu lại.

Data Analysis · Mục tiêu 2.2 · `GENL-P11-017`

### 18. Array reductions — A

**EN** · Reducing axis 0 averages across the 64 documents and removes that dimension by default.

**VI** · Giảm trục 0 tính trung bình qua 64 tài liệu và mặc định bỏ chiều đó.

Data Analysis · Mục tiêu 2.2 · `GENL-P11-018`

### 19. DataFrame aggregation — D

**EN** · Grouping by model_id and averaging latency yields per-model means; other options give a global mean, per-query means or sorted rows.

**VI** · Group theo model_id rồi tính mean latency cho trung bình mỗi model; lựa chọn khác cho trung bình chung, theo query hoặc hàng sắp xếp.

Data Analysis · Mục tiêu 2.2 · `GENL-P11-019`

### 20. Outlier analysis — B, D

**EN** · Median and IQR are based on quantiles; maximum and variance respond strongly to extreme values.

**VI** · Median và IQR dựa trên phân vị; maximum và phương sai phản ứng mạnh với cực trị.

Data Analysis · Mục tiêu 2.3 · `GENL-P11-020`

### 21. Scatter plot — B

**EN** · Scatter plots retain paired observations and reveal nonlinear patterns; marginal plots discard the relationship between paired values.

**VI** · Scatter plot giữ cặp quan sát và thể hiện mẫu phi tuyến; biểu đồ biên bỏ quan hệ giữa giá trị ghép cặp.

Data Analysis · Mục tiêu 2.3 · `GENL-P11-021`

### 22. Grouped splitting — D

**EN** · Customer-level grouping makes evaluation reflect unseen customers; message-based splits can expose the same customer during training.

**VI** · Nhóm theo khách hàng giúp đánh giá khách chưa thấy; chia theo tin nhắn có thể để cùng khách xuất hiện trong train.

Data Analysis · Mục tiêu 2.1 · `GENL-P11-022`

### 23. Stratified cross-validation — A

**EN** · Stratification aims to preserve class proportions; sorting by label can create unrepresentative folds and the alternatives do not ensure balanced folds.

**VI** · Phân tầng nhằm giữ tỷ lệ lớp; sắp theo nhãn có thể tạo fold không đại diện và các phương pháp còn lại không đảm bảo cân bằng.

Experimentation · Mục tiêu 3.1 · `GENL-P11-023`

### 24. F1 computation — C

**EN** · F1 is the harmonic mean: 2×0.8×0.5/(0.8+0.5)=0.6154, not the arithmetic mean or product.

**VI** · F1 là trung bình điều hòa: 2×0,8×0,5/(0,8+0,5)=0,6154, không phải trung bình cộng hay tích.

Experimentation · Mục tiêu 3.2 · `GENL-P11-024`

### 25. RMSE sensitivity — B

**EN** · RMSE squares errors before averaging and taking the root, making large errors influential; the other metrics assess different tasks.

**VI** · RMSE bình phương lỗi trước khi lấy trung bình và căn bậc hai nên lỗi lớn có ảnh hưởng mạnh; metric khác dùng cho tác vụ khác.

Experimentation · Mục tiêu 3.2 · `GENL-P11-025`

### 26. BLEU interpretation — B

**EN** · BLEU uses modified n-gram precision and a brevity penalty; higher overlap alone cannot guarantee semantic accuracy.

**VI** · BLEU dùng precision n-gram hiệu chỉnh và phạt bản dịch ngắn; tăng trùng khớp không đảm bảo đúng ngữ nghĩa.

Experimentation · Mục tiêu 3.2 · `GENL-P11-026`

### 27. Retrieval ranking — A

**EN** · MRR averages reciprocal ranks: (1/4+1/2)/2=0.375. Taking the reciprocal of mean rank is a different calculation.

**VI** · MRR lấy trung bình nghịch đảo thứ hạng: (1/4+1/2)/2=0,375. Nghịch đảo của hạng trung bình là phép tính khác.

Experimentation · Mục tiêu 3.2 · `GENL-P11-027`

### 28. Hyperparameter search — A, B

**EN** · Validation guides selection while a separate held-out test assesses the chosen configuration. Repeated test selection and training-only reporting bias the estimate.

**VI** · Validation hướng dẫn lựa chọn còn test giữ riêng đánh giá cấu hình đã chọn. Chọn lặp theo test và chỉ báo training gây lệch ước lượng.

Experimentation · Mục tiêu 3.3 · `GENL-P11-028`

### 29. Ablation study — A

**EN** · A one-component ablation isolates reranking conditional on other components. Multiple simultaneous changes confound the effect.

**VI** · Ablation một thành phần cô lập tác dụng rerank khi giữ thành phần khác. Nhiều thay đổi cùng lúc gây nhiễu tác dụng.

Experimentation · Mục tiêu 3.1 · `GENL-P11-029`

### 30. A/B testing — A

**EN** · Persistent random user assignment reduces cross-variant exposure and selection bias. Outcome analysis should account for correlation within users.

**VI** · Phân ngẫu nhiên cố định theo user giảm tiếp xúc chéo và thiên lệch chọn mẫu. Phân tích kết quả cần tính tương quan trong mỗi user.

Experimentation · Mục tiêu 3.1 · `GENL-P11-030`

### 31. Multi-objective evaluation — A, B, C

**EN** · Rubric accuracy, latency and cost correspond to the three goals. Commit count and name length do not measure these outcomes.

**VI** · Độ đúng theo rubric, độ trễ và chi phí tương ứng ba mục tiêu. Số commit và độ dài tên không đo các kết quả này.

Experimentation · Mục tiêu 3.2 · `GENL-P11-031`

### 32. Batch size — A

**EN** · Gradient accumulation can approximate a larger batch with smaller activation memory if loss scaling and optimizer updates are handled correctly.

**VI** · Gradient accumulation có thể mô phỏng batch lớn bằng ít bộ nhớ activation hơn nếu xử lý đúng scale loss và bước optimizer.

Experimentation · Mục tiêu 3.3 · `GENL-P11-032`

### 33. Precision-recall tradeoff — D

**EN** · The higher threshold selects a subset, so predicted positives cannot increase and recall cannot increase. Precision need not improve; ROC-AUC is based on scores across thresholds.

**VI** · Threshold cao hơn chọn tập con nên số dự đoán dương và recall không thể tăng. Precision không nhất thiết tăng; ROC-AUC dựa trên điểm qua các threshold.

Experimentation · Mục tiêu 3.2 · `GENL-P11-033`

### 34. GPU parallelism — C

**EN** · Data-parallel work can exploit GPU parallel throughput, though transfer costs and memory access patterns affect realized speed.

**VI** · Công việc song song dữ liệu tận dụng throughput GPU, dù chi phí truyền và mẫu truy cập bộ nhớ ảnh hưởng tốc độ thực.

Software Development · Mục tiêu 4.1 · `GENL-P11-034`

### 35. Host-device transfers — C

**EN** · Batching transfers and keeping data resident reduce repeated host-device communication and synchronization overhead.

**VI** · Gom truyền và giữ dữ liệu trên GPU giảm overhead giao tiếp host-device và đồng bộ lặp lại.

Software Development · Mục tiêu 4.1 · `GENL-P11-035`

### 36. Weight memory estimate — A

**EN** · FP16 uses two bytes per parameter: 7×10^9×2=14×10^9 bytes. Actual inference memory is higher.

**VI** · FP16 dùng hai byte mỗi tham số: 7×10^9×2=14×10^9 byte. Bộ nhớ inference thực cao hơn.

Software Development · Mục tiêu 4.2 · `GENL-P11-036`

### 37. Pruning and distillation — A, B

**EN** · Distillation transfers behavior to a smaller model; pruning can reduce work when the runtime exploits sparsity or removed structures. Larger or duplicated layers add work.

**VI** · Distillation chuyển hành vi sang model nhỏ hơn; pruning có thể giảm tính toán nếu runtime tận dụng sparsity hoặc cấu trúc bị bỏ. Layer lớn hay nhân đôi tăng tính toán.

Software Development · Mục tiêu 4.2 · `GENL-P11-037`

### 38. Model serving architecture — B

**EN** · Triton is designed for inference serving with multiple supported backends; compilers, notebooks and ML algorithm libraries do not provide that same serving role.

**VI** · Triton được thiết kế phục vụ inference với nhiều backend hỗ trợ; compiler, notebook và thư viện thuật toán ML không đảm nhận cùng vai trò.

Software Development · Mục tiêu 4.3 · `GENL-P11-038`

### 39. NeMo — D

**EN** · NeMo targets model development and customization workflows; NIM targets packaged inference, cuDF dataframe work and NumPy array computing.

**VI** · NeMo hướng đến workflow phát triển và tùy chỉnh model; NIM hướng đến inference đóng gói, cuDF xử lý dataframe, NumPy tính toán mảng.

Software Development · Mục tiêu 4.3 · `GENL-P11-039`

### 40. Streaming inference — D

**EN** · Streaming exposes partial results before completion; it need not reduce total generation time. Buffering delays visibility.

**VI** · Streaming hiện kết quả từng phần trước khi hoàn tất; không nhất thiết giảm tổng thời gian sinh. Buffering làm chậm hiển thị.

Software Development · Mục tiêu 4.4 · `GENL-P11-040`

### 41. Time to first token — B

**EN** · TTFT is elapsed time from receipt to first token, 0.8 s; four seconds is the subsequent generation interval.

**VI** · TTFT là thời gian từ lúc nhận đến token đầu, 0,8 giây; bốn giây là khoảng sinh sau đó.

Software Development · Mục tiêu 4.4 · `GENL-P11-041`

### 42. API reliability — B, C, E

**EN** · Timeouts bound waiting, backoff spreads retries, and backpressure limits overload; infinite immediate retries and removing limits amplify failure.

**VI** · Timeout giới hạn chờ, backoff phân tán retry và backpressure hạn chế quá tải; retry ngay vô hạn và bỏ giới hạn làm lỗi trầm trọng.

Software Development · Mục tiêu 4.5 · `GENL-P11-042`

### 43. PyTorch evaluation behavior — B

**EN** · model.eval switches relevant modules to evaluation mode. no_grad controls gradient recording, not dropout or batch normalization behavior.

**VI** · model.eval chuyển module liên quan sang chế độ đánh giá. no_grad kiểm soát ghi gradient, không đổi hành vi dropout hoặc batch normalization.

Software Development · Mục tiêu 4.5 · `GENL-P11-043`

### 44. Scaling model servers — B, D

**EN** · Full-model replicas increase aggregate capacity when requests can be distributed. Context limits do not automatically grow, and sharding is a distinct technique.

**VI** · Replica đầy đủ tăng năng lực tổng khi phân phối request được. Giới hạn context không tự tăng, còn sharding là kỹ thuật khác.

Software Development · Mục tiêu 4.3 · `GENL-P11-044`

### 45. Versioning inference artifacts — B

**EN** · Tokenizer mappings and configuration must match the trained weights; names, ports and loss charts do not enforce compatibility.

**VI** · Ánh xạ tokenizer và cấu hình phải tương thích trọng số đã train; tên, cổng và biểu đồ loss không đảm bảo tương thích.

Software Development · Mục tiêu 4.5 · `GENL-P11-045`

### 46. Selection bias — C

**EN** · Environmental differences suggest a representation gap or distribution shift; neither label corruption nor precision can be inferred from the observation.

**VI** · Khác biệt môi trường gợi ý thiếu tính đại diện hoặc dịch chuyển phân phối; không thể suy ra sai nhãn hay kiểu số từ quan sát.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P11-046`

### 47. Pseudonymization — D

**EN** · Replacing identifiers while retaining a mapping reduces direct identification but does not guarantee anonymity; linkage and other attributes can expose identity.

**VI** · Thay định danh nhưng giữ ánh xạ giảm nhận diện trực tiếp chứ không đảm bảo ẩn danh; liên kết và thuộc tính khác có thể lộ danh tính.

Trustworthy AI · Mục tiêu 5.2 · `GENL-P11-047`

### 48. Explainability — C

**EN** · SHAP explains model behavior via feature attribution under a specified formulation; it is not proof of real-world causal effects, fairness or training provenance.

**VI** · SHAP giải thích hành vi model qua quy đóng góp đặc trưng theo công thức xác định; không chứng minh nhân quả thực tế, công bằng hay nguồn mẫu train.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P11-048`

### 49. Data provenance and licensing — A, D

**EN** · Provenance, usage conditions and privacy review support accountability; public access does not itself establish permission, and deletion impairs auditing.

**VI** · Nguồn gốc, điều kiện sử dụng và rà soát riêng tư hỗ trợ trách nhiệm giải trình; truy cập công khai không tự xác lập quyền, còn xóa nguồn làm giảm audit.

Trustworthy AI · Mục tiêu 5.2 · `GENL-P11-049`

### 50. Post-deployment monitoring — C

**EN** · Post-release monitoring detects regressions following updates; investigation and mitigation address the problem, unlike ignoring or hiding evidence.

**VI** · Giám sát sau release phát hiện suy giảm do cập nhật; điều tra và giảm thiểu xử lý vấn đề, khác với bỏ qua hay che giấu bằng chứng.

Trustworthy AI · Mục tiêu 5.1 · `GENL-P11-050`

</details>
