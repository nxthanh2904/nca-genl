# NCA-GENL Practice Exam 03

Independent practice material derived from the supplied quiz. Not verified as official NVIDIA exam questions.

25 questions | 30 minutes | English

21 single-answer questions and 4 multiple-answer questions. Question order and answer keys are retained. Questions 6, 9, 12, 13 and 14 were edited on 2026-12-07 to clarify lineage, gradient computation, validation, ONNX/runtime behavior and A/B-testing assumptions; this is an adapted practice set.

## Questions

### Question 1: Red-teaming

For building trustworthy AI, what is the main goal of conducting red-teaming during the alignment phase of large language models?

- A. Optimizing inference speed for deployment
- B. Detecting and addressing biases, risks and harmful responses
- C. Expanding the model's parameters for improved results
- D. Automating data gathering for model fine-tuning

### Question 2: Accountability

Which Trustworthy AI principle focuses on the ethical effects of AI on society, including risks of misuse and unexpected outcomes?

- A. Certification
- B. Data Privacy
- C. Accountability
- D. Legal Responsibility

### Question 3: Explainability

Which element in ethical AI development helps ensure systems conform to societal standards and values?

- A. Achieving maximum predictive accuracy
- B. Using advanced algorithms for better problem-solving
- C. Creating AI independent of human oversight
- D. Providing explainable decision processes

### Question 4: Trustworthy AI principles

Select two commonly accepted principles for developing trustworthy AI systems. (Select two.)

- A. Conversational
- B. Low latency
- C. Privacy
- D. Scalability
- E. Non-discrimination

### Question 5: Hallucinations

What does the term 'hallucinations' refer to in the outputs of large language models?

- A. Generating images from text prompts
- B. Outputs that mimic input data closely
- C. Responses with grammatical errors
- D. Plausible-sounding but factually wrong results

### Question 6: Data lineage

Which approach records the origins and transformation history of datasets used by an AI model to support traceability?

- A. Model interpretability
- B. Data lineage tracking
- C. Data augmentation techniques
- D. Adversarial training

### Question 7: Docker containers

How does Docker support the deployment of machine learning models effectively?

- A. Generating new features automatically
- B. Ensuring uniform environments for training and inference
- C. Lowering resource demands for model training
- D. Boosting model accuracy directly

### Question 8: Diffusion models

Which description accurately captures diffusion models in the field of generative AI?

- A. Probabilistic models that add noise gradually and learn to reverse it for generation
- B. Discriminative models optimizing gradients for classification
- C. Unsupervised models clustering similar points
- D. Generative models using transformers to model distributions

### Question 9: Backpropagation

Which algorithm computes gradients of a neural network loss with respect to its parameters by applying the chain rule backward through the computation graph?

- A. Gradient Boosting
- B. Principal Component Analysis
- C. K-means Clustering
- D. Back Propagation

### Question 10: ML lifecycle

What is the standard sequence of phases in a machine learning project?

- A. Model evaluation, Data preprocessing, Model training, Data collection
- B. Model evaluation, Data collection, Data preprocessing, Model training
- C. Data preprocessing, Data collection, Model training, Model evaluation
- D. Data collection, Data preprocessing, Model training, Model evaluation

### Question 11: Sigmoid

Which option represents an activation function commonly applied in neural networks?

- A. Sigmoid function
- B. K-means clustering function
- C. Mean Squared Error function
- D. Diffusion function

### Question 12: Model evaluation

A labeled classification dataset has independent examples and imbalanced classes. Which validation procedure rotates held-out folds so each development example is validated once while approximately preserving class proportions in each fold?

- A. Simple hold-out with a static test set
- B. Stratified k-fold cross-validation
- C. Bootstrapping via random samples
- D. Grid search for parameter optimization

### Question 13: ONNX interoperability

A team exports a supported model to ONNX and uses a compatible optimized runtime. Which TWO statements describe potential benefits without treating faster inference or compression as automatic results of export? (Select two.)

- A. Exporting to ONNX alone reduces the completed training time
- B. Runtime optimizations may reduce inference latency, which must be measured
- C. ONNX serialization alone guarantees compression of model weights
- D. A standardized graph enables model exchange between compatible tools

### Question 14: A/B testing

An online A/B test randomly assigns independent users to two model variants, with a prespecified primary metric and analysis plan. Which TWO capabilities does this design provide? (Select two.)

- A. Compare the two variants on the prespecified metric in the tested population
- B. Estimate the effect of the assigned variant, with uncertainty under the analysis assumptions
- C. Guarantee the globally best preprocessing method without testing alternatives
- D. Eliminate the need for random assignment and control of confounding factors

### Question 15: ONNX format

What is the main function of ONNX in deep learning ecosystems?

- A. Standardizing models for cross-framework compatibility
- B. Shortening model training periods
- C. Shrinking model sizes
- D. Distributing research papers

### Question 16: BLEU

Which evaluation measure is typically applied to machine translation systems?

- A. F1 Score
- B. BLEU score
- C. ROUGE score
- D. Perplexity

### Question 17: N-grams

For EDA in Natural Language Understanding, which technique is key for examining word relationships in text?

- A. Counting individual word occurrences
- B. Conducting sentiment analysis
- C. Producing word clouds for visualization
- D. Building n-gram models for sequence patterns

### Question 18: Translation evaluation

How is the performance of a Transformer model typically measured in translation applications?

- A. Examining lexical variety in translations vs. sources
- B. Matching model outputs against human translations on benchmarks
- C. Checking consistency of style across text types
- D. Assessing syntactic depth vs. professional corpora

### Question 19: Autoregressive generation

What does an autoregressive language model forecast in sequence generation?

- A. Next token's probability based on prior tokens
- B. Next token via sampling from historical ones
- C. Next token with recurrent or LSTM units only
- D. Next token considering both past and future

### Question 20: Embedding visualization

In what scenarios are clustering and visualization methods like t-SNE or UMAP most useful?

- A. Dealing with and filling in missing data values
- B. Conducting regression for numerical predictions
- C. Lowering data dimensions and plotting clusters visually
- D. Extracting and prioritizing key features

### Question 21: Exploratory data analysis

Why is performing EDA on the dataset crucial when adapting an LLM to a particular task?

- A. To identify data patterns and irregularities
- B. To choose the right learning rate
- C. To estimate fine-tuning compute needs
- D. To set the ideal layer count

### Question 22: TensorRT and ONNX

Which statement correctly characterizes TensorRT and ONNX?

- A. TensorRT for deployment, ONNX for model exchange
- B. TensorRT for deployment, ONNX for creation
- C. TensorRT for creation, ONNX for exchange
- D. TensorRT for creation, ONNX for deployment

### Question 23: TensorRT optimization

Select two optimization features offered by NVIDIA's TensorRT. (Select two.)

- A. Data augmentation
- B. Variable learning rate
- C. Multi-Stream Execution
- D. Layer Fusion
- E. Residual connections

### Question 24: Subword tokenization

Why is subword tokenization (like BPE) preferred over word-based methods when preparing text for LLM fine-tuning, especially for uncommon words?

- A. Eliminating punctuation to streamline inputs
- B. Splitting words into sub-units for better generalization
- C. Fixing vocabulary size to avoid overflow
- D. Simplifying computation by removing embeddings

### Question 25: Layer normalization

What makes layer normalization vital in Transformer-based architectures?

- A. Improving generalization to unseen data
- B. Reducing model size for storage
- C. Stabilizing training by normalizing feature inputs
- D. Adding sequence position details

## Answer Key and Explanations

### Question 1 — B

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Red-teaming probes the model with adversarial inputs to reveal safety weaknesses and inform mitigation. It is not primarily a performance or model-scaling method; findings can also inform safety training data.

### Question 2 — C

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Accountability concerns responsibility for AI decisions and their impacts, including oversight and corrective action. Privacy concerns protection of personal information; legal responsibility is narrower in this context.

### Question 3 — D

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Explainability helps stakeholders understand and scrutinize AI decisions. Accuracy, complexity and autonomy alone do not establish ethical alignment; explainability alone is also insufficient.

### Question 4 — C, E

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Privacy protects personal information, and non-discrimination seeks to prevent unjust differential treatment. Conversational ability, latency and scalability are functionality or performance considerations.

### Question 5 — D

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Hallucination refers to fabricated, factually incorrect or unsupported output. It need not be grammatically correct and can also occur in multimodal systems.

### Question 6 — B

**Domain:** Trustworthy AI | **Difficulty:** fundamental

**Overall:** Data lineage records data origins and transformations for traceability and auditing. It does not independently establish the truth or authenticity of generated content.

### Question 7 — B

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** Containers package software and dependencies for more consistent environments. They do not directly improve accuracy, create features or reduce required training computation. Host drivers and hardware may still differ.

### Question 8 — A

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** Diffusion models learn to reverse a noise-adding process to generate samples. Transformer-based denoisers are possible (e.g., DiT); the defining characteristic is diffusion/denoising, not the backbone architecture.

### Question 9 — D

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** Backpropagation computes loss gradients using the chain rule. A separate optimizer such as SGD or Adam applies parameter updates; computing gradients is distinct from updating weights.

### Question 10 — D

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** The simplified workflow collects data, prepares it, trains the model and evaluates it. Real projects iterate and also include problem definition, splitting, deployment and monitoring.

### Question 11 — A

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** Sigmoid is a nonlinear activation mapping finite real inputs to values between zero and one. MSE is a loss; K-means is a clustering algorithm.

### Question 12 — B

**Domain:** Experimentation | **Difficulty:** fundamental

**Overall:** Stratified k-fold approximately preserves class proportions in each fold. Stratified hold-out can also be useful; select appropriate metrics and respect group/time constraints where applicable.

### Question 13 — B, D

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** ONNX provides a standardized model representation for interoperability. Compatible optimized runtimes may reduce inference latency, but exporting to ONNX alone guarantees neither faster inference nor compression.

### Question 14 — A, B

**Domain:** Experimentation | **Difficulty:** fundamental

**Overall:** A and B follow from the randomized comparison under its assumptions: compare the tested variants and estimate their effect with uncertainty. This does not guarantee a global optimum across untested models, hyperparameters, preprocessing or hardware. Randomization and an appropriate analysis remain essential.

### Question 15 — A

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** ONNX is an open model interchange format. Speed and compression depend on optimization techniques and the execution runtime, not the format alone.

### Question 16 — B

**Domain:** Experimentation | **Difficulty:** fundamental

**Overall:** BLEU is a traditional machine-translation metric using modified n-gram precision and a brevity penalty. It does not fully capture semantic quality or fluency; other metrics and human evaluation can complement it.

### Question 17 — D

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

**Overall:** N-grams capture contiguous sequences of tokens, revealing common phrases and local patterns beyond individual word counts. They do not fully capture long-range semantic dependencies.

### Question 18 — B

**Domain:** Experimentation | **Difficulty:** fundamental

**Overall:** Reference-based evaluation compares candidate translations with human reference translations using metrics such as BLEU. Human assessment and other metrics may complement benchmark results.

### Question 19 — A

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** Autoregressive models estimate a conditional next-token distribution given previous tokens. Sampling is one decoding method from that distribution, not sampling directly from the historical tokens; greedy decoding is also possible.

### Question 20 — C

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

**Overall:** t-SNE and UMAP are dimensionality-reduction methods commonly used for visualization of high-dimensional embeddings. They do not directly assign cluster labels; apparent clusters need validation.

### Question 21 — A

**Domain:** Data Analysis and Visualization | **Difficulty:** fundamental

**Overall:** EDA reveals class imbalance, missing values, duplicates, noise and distribution patterns. These findings inform data preparation and experimental design rather than directly determine model hyperparameters.

### Question 22 — A

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** TensorRT optimizes and executes inference on supported NVIDIA GPUs; ONNX standardizes model interchange. ONNX is also frequently part of deployment pipelines, although it is not itself an inference engine.

### Question 23 — C, D

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** Layer fusion combines compatible operations to reduce overhead. Multi-stream execution enables concurrent work when GPU resources and scheduling permit. The other options concern data, training or architecture.

### Question 24 — B

**Domain:** Software Development | **Difficulty:** fundamental

**Overall:** Subword tokenization represents rare words with reusable units, reducing OOV problems while balancing vocabulary and sequence length. A trained tokenizer typically has a fixed vocabulary; complete coverage depends on its design.

### Question 25 — C

**Domain:** Core Machine Learning & AI Knowledge | **Difficulty:** fundamental

**Overall:** Layer normalization normalizes activations across feature dimensions for each example/token in typical Transformers, improving training stability. It does not encode token position or guarantee elimination of gradient problems.
