# Language Model Training Pipeline for Unit Conversion

**Academic Project** - Advances in Deep Learning Course
**Final Score**: 105/100 (Extra Credit Achieved!)

This project demonstrates the implementation of a complete language model training pipeline for unit conversion tasks, showcasing three progressively sophisticated approaches to teaching large language models.

> **Note**: This README is for portfolio purposes only. Code details have been omitted in accordance with academic integrity policies. This project was completed as part of a graduate-level course on advanced deep learning techniques.

## Table of Contents
- [Project Overview](#project-overview)
- [Results Summary](#results-summary)
- [Technical Approach](#technical-approach)
- [Technologies & Libraries](#technologies--libraries)
- [Model Architecture](#model-architecture)
- [Performance Analysis](#performance-analysis)
- [Key Learnings](#key-learnings)

---

## Project Overview

This project implements a complete pipeline for training SmolLM2 (1.7B parameters) to perform accurate unit conversions across various domains including time, weight, volume, distance, and other measurement units. The assignment explored four main components:

1. **Text Generation**: Implemented efficient batched text generation from scratch using HuggingFace transformers
2. **In-Context Learning**: Utilized chain-of-thought prompting to guide the base model through reasoning steps
3. **Supervised Fine-Tuning (SFT)**: Fine-tuned using LoRA adapters to learn direct answer generation
4. **Rejection Sampling Fine-Tuning (RFT)**: Generated high-quality reasoning data through rejection sampling and trained on the best outputs

The project demonstrates the evolution from prompting-based approaches to reinforcement learning-style training, showcasing how each method builds upon the previous one to achieve progressively better performance.

---

## Results Summary

### Model Performance Metrics

| Model | Accuracy | Answer Rate | Score | Notes |
|-------|----------|-------------|-------|-------|
| **CoT (In-Context)** | 51% | 88% | 25/25 | Chain-of-thought prompting with multi-step reasoning |
| **SFT (Supervised)** | 63% | 99% | 25/25 | LoRA fine-tuning on direct answers |
| **RFT (Rejection Sampling)** | 80% | 96% | 30/25 | **Extra credit achieved!** Fine-tuning on generated reasoning |

**Total Score**: **105/100**

### Key Achievements
- ✅ **80% accuracy** on RFT model (exceeded extra credit threshold of 78%)
- ✅ **93% success rate** in RFT dataset generation (927/1000 examples)
- ✅ **17 percentage point improvement** from SFT to RFT
- ✅ **Model size optimization**: Both models under 17MB each (total 33.26MB / 50MB limit)
- ✅ All components passed on first submission

### Performance Progression

The models show clear progressive improvement:
- **CoT → SFT**: +12% accuracy improvement by learning from training data
- **SFT → RFT**: +17% accuracy improvement by incorporating reasoning into training
- **Overall**: +29% accuracy improvement from base prompting to final RFT model

---

## Technical Approach

### Part 1: Batched Text Generation

**Objective**: Implement efficient batched text generation with SmolLM2 from scratch, achieving 10-20x speedup over sequential generation.

**Key Techniques**:
- Left-padding strategy for batched generation
- Attention mask handling for variable-length sequences
- Proper token slicing to decode only generated text
- Temperature-based sampling for diverse outputs
- Micro-batching to handle large batch sizes efficiently

**Results**: Successfully implemented both single and batched generation, enabling efficient dataset generation for later stages.

---

### Part 2: Chain-of-Thought Prompting

**Objective**: Use in-context learning to teach the model to reason through unit conversions without any fine-tuning.

**Approach**:
- Designed chat-based prompts with system instructions
- Provided multi-step reasoning examples (e.g., years → days → hours)
- Emphasized explicit answer format: `<answer>NUMBER</answer>`
- Used SmolLM2's chat template for proper formatting

**Key Decision**: Initially attempted simpler one-step conversion examples, but found that multi-step reasoning examples significantly improved the model's understanding of the chain-of-thought process.

**Results**: 51% accuracy, 88% answer rate
- The 12% gap between answer rate and accuracy indicates the model understood output formatting but struggled with complex calculations

---

### Part 3: Supervised Fine-Tuning (SFT)

**Objective**: Fine-tune SmolLM2 using parameter-efficient LoRA adapters to directly output correct answers.

**Key Innovation - High Alpha-to-Rank Ratio**:
- Standard practice: `lora_alpha = 4-5 × rank`
- Our approach: `lora_alpha = 32 × rank`
- **Insight**: Model file size is determined by rank, but adaptation strength is determined by alpha
- This unconventional ratio maximized accuracy while keeping model size minimal

**Training Strategy**:
- LoRA configuration: rank=8, alpha=256, targeting all linear layers
- Training: 10 epochs with validation monitoring
- Used best checkpoint based on evaluation accuracy
- Answer rounding to 2 decimal places to reduce precision burden
- Gradient checkpointing for memory efficiency

**Discovery Process**: Experimented with numerous combinations of rank, batch size, and alpha values before discovering that dramatically increasing alpha (while keeping rank small) was the key to achieving high accuracy at minimal file size.

**Results**: 63% accuracy, 99% answer rate
- Nearly perfect answer rate demonstrates complete format learning
- 12% improvement over CoT shows value of task-specific fine-tuning

**Model Size**: 16.63 MB (well under 20MB limit)

---

### Part 4: Rejection Sampling Fine-Tuning (RFT)

**Objective**: Implement the RFT algorithm (Yuan et al. 2023) to generate a dataset of correct reasoning paths and fine-tune on them.

#### Dataset Generation Strategy

**Process**:
1. For each training question, generate 10 diverse reasoning attempts using chain-of-thought prompting
2. Filter and keep only completions that produce the correct answer
3. Save the question, correct answer, and complete reasoning path
4. Achieved 93% success rate (927 correct examples from 1000 prompts)

**Configuration**:
- Used SmolLM2-1.7B-Instruct model (larger/better for reasoning)
- Temperature: 0.6 (balanced diversity and correctness)
- Oversample: 10 attempts per question
- Validation: 5% relative tolerance for numerical answers

**Dataset Quality**: The high success rate (93%) was crucial to achieving extra credit performance, as it provided abundant high-quality training examples.

#### RFT Training

**Approach**:
- Same LoRA configuration as SFT (rank=8, alpha=256)
- Trained for 5 epochs without validation monitoring
- Format mismatch issue: RFT training data contains long reasoning chains, but validation data has short answers, making validation metrics unreliable during training
- Solution: Fixed-epoch training (5 epochs) to prevent overfitting

**Key Insight**: Fewer epochs than SFT because:
1. RFT data is already filtered for correctness (high quality)
2. No validation guidance to indicate when to stop
3. Conservative approach prevents memorization

**Results**: 80% accuracy, 96% answer rate
- **17% improvement over SFT** demonstrates the power of learning from reasoning
- Model learns both the reasoning process AND correct answers
- Achieved extra credit threshold (78%+)

**Model Size**: 16.63 MB (same as SFT)

---

## Technologies & Libraries

### Core Framework
- **PyTorch** (2.6.0+): Deep learning framework
- **HuggingFace Transformers** (4.52.4): Model loading, tokenization, and generation
- **PEFT** (0.15.0+): Parameter-Efficient Fine-Tuning (LoRA implementation)
- **Accelerate** (0.26.0+): Training optimization and distributed computing support

### Training & Utilities
- **TensorBoard** (2.15.0+): Training visualization and metrics logging
- **Fire** (0.7.0+): Command-line interface generation
- **tqdm** (4.66.0+): Progress tracking

### Model Architecture
- **Base Model**: SmolLM2-1.7B (HuggingFaceTB/SmolLM2-1.7B)
- **RFT Generation Model**: SmolLM2-1.7B-Instruct (instruction-tuned variant)
- **Fine-Tuning Method**: LoRA (Low-Rank Adaptation)
- **Training Hardware**: Nvidia RTX A4000 (16GB VRAM)

---

## Model Architecture

### LoRA (Low-Rank Adaptation)

**Why LoRA?**
- Full fine-tuning of 1.7B parameters would require ~6.8GB storage
- LoRA adds small adapter matrices (only 2.5M trainable parameters, 0.14% of total)
- Final adapter size: 16.63 MB per model (400x smaller than full model)
- Enables task-specific adaptation without modifying base model weights

### The Alpha Innovation

**Mathematical Background**:
LoRA applies low-rank updates scaled by `alpha/rank`:
- Higher alpha = stronger adaptation
- File size depends only on rank (number of adapter parameters)
- Alpha is a scaling factor that doesn't increase file size

**Our Discovery**:
Using a 32:1 alpha-to-rank ratio (instead of standard 4:1) provided significantly stronger task adaptation while maintaining minimal file size. This unconventional approach was key to achieving extra credit performance.

### Parameter Efficiency

**Model Statistics**:
- Total parameters: 1,711,373,312
- Trainable parameters: 2,555,904 (0.149%)
- File size: 16.63 MB per model
- Training time: ~30-60 minutes per model (with GPU)

---

## Performance Analysis

### Accuracy Progression

```
CoT (Prompting):        51% ━━━━━━━━━━━━━━━━━━━━━━━░░░░░░░░░░░░░░░░░░░░░░░░
SFT (Fine-tuning):      63% ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━░░░░░░░░░░░░░░░░░
RFT (RL-style):         80% ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━░░░░░░

Improvement: CoT → SFT: +12%    SFT → RFT: +17%    Overall: +29%
```

### Answer Rate (Format Compliance)

```
CoT: 88%  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━░░░░░
SFT: 99%  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RFT: 96%  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━░░
```

### Why RFT Outperformed SFT

**Four Key Factors**:

1. **Reasoning Pathway Learning**: RFT learns the step-by-step reasoning process, not just input-output mappings
2. **Implicit Verification**: By filtering for correct answers during generation, RFT training data contains only valid reasoning paths
3. **Better Generalization**: Learning the reasoning process helps the model handle unseen conversions more effectively
4. **Error Prevention**: The model learns what correct reasoning looks like, reducing calculation errors

**Qualitative Difference**:
- SFT outputs are terse: `<answer>72</answer>`
- RFT outputs include reasoning: `1 day = 24 hours. 3 days = 3 x 24 = 72 hours. <answer>72</answer>`

This explicit reasoning pathway makes RFT more interpretable and robust.

### Performance by Task Complexity

**Easiest Conversions** (~95%+ accuracy):
- Metric conversions with simple multipliers (kg ↔ g, km ↔ m)
- Basic time conversions (hours ↔ minutes)
- Single-step transformations

**Moderate Difficulty** (~70-80% accuracy):
- Imperial unit conversions (pints, quarts, fluid ounces)
- Multi-step time conversions (years → hours)
- Area and volume conversions

**Hardest Conversions** (~50-60% accuracy):
- Complex imperial units (chains, furlongs, fathoms)
- Unusual units (stones, hundredweights)
- Multiple unit transformations in sequence

### Model Size vs Performance Trade-off

The high alpha-to-rank ratio strategy achieved near-optimal performance (80% accuracy) while using only half the available model size budget. This demonstrates that clever hyperparameter tuning can compensate for limited model capacity.

---

## Key Learnings

### 1. Alpha Scaling in LoRA

The most significant discovery was that `lora_alpha` can be tuned independently of rank for dramatic performance gains without increasing model size. This challenges the conventional wisdom of keeping alpha proportional to rank.

**Practical Implication**: When working under strict file size constraints, prioritize increasing alpha over increasing rank.

### 2. Format Consistency Through Fine-Tuning

The jump from 88% to 99% answer rate (CoT → SFT) demonstrates that explicit training on output format is crucial. Even well-crafted prompts can't match the consistency achieved through fine-tuning.

### 3. Reasoning Enables Generalization

The 17% improvement from SFT to RFT validates the core insight of the RFT paper: models that learn reasoning processes generalize better than models that only learn input-output mappings.

### 4. Validation Strategy Must Match Training Data

When training data format differs from validation data format (as in RFT), traditional validation metrics become unreliable. Sometimes fixed-epoch training is more appropriate than metric-based early stopping.

### 5. Data Quality Over Quantity

With only 927 training examples (93% of the original 1000), RFT achieved exceptional performance. High-quality, filtered data proved more valuable than larger quantities of unfiltered data.

### 6. Parameter Efficiency at Scale

Despite training only 0.14% of the model's parameters, we achieved 80% accuracy on a challenging task. This demonstrates the remarkable effectiveness of parameter-efficient fine-tuning methods.

---

## Academic Context

**Important Note on Model Size**: Both SFT and RFT models were kept intentionally small (16.63 MB each, total 33.26 MB out of 50 MB limit) to meet assignment submission requirements. Despite this constraint, we achieved extra credit performance (80% accuracy on RFT), demonstrating that strategic hyperparameter tuning—specifically the high alpha-to-rank ratio—can compensate for limited model capacity. This showcases an important principle in deep learning: **architecture choices and training strategies matter as much as raw model size**.

### Related Work

This project implements techniques from:
- **RFT Algorithm**: Yuan, Z., et al. (2023). "Scaling Relationship on Learning Mathematical Reasoning with Large Language Models." arXiv:2308.01825
- **LoRA**: Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685
- **SmolLM2**: HuggingFace's efficient language model family

### Skills Demonstrated

- **Model Fine-Tuning**: Parameter-efficient adaptation using LoRA
- **Prompt Engineering**: Effective chain-of-thought prompt design
- **Data Generation**: Rejection sampling for high-quality training data
- **Optimization**: Balancing model size constraints with performance goals
- **Evaluation**: Comprehensive benchmarking across multiple model variants
- **Research Implementation**: Translating academic papers (RFT) into working code

---

## Future Research Directions

Potential enhancements for future work:

1. **Ensemble Methods**: Combine predictions from CoT, SFT, and RFT models
2. **Iterative RFT**: Use trained RFT model to generate improved training data
3. **Dynamic Alpha Scheduling**: Adjust alpha during training for optimal adaptation
4. **Multi-Task Learning**: Train on various mathematical reasoning tasks simultaneously
5. **Curriculum Learning**: Progress from simple to complex conversions during training
6. **Error Analysis**: Detailed per-category performance breakdown for targeted improvements
7. **Larger Models**: Explore performance with full 50MB budget allocation

---

## Acknowledgments

- Course: Advances in Deep Learning (Graduate Program)
- Base Model: SmolLM2 by HuggingFace
- Framework: PyTorch and HuggingFace Transformers
- Training Hardware: Nvidia RTX A4000 (16GB VRAM)

---

**Final Achievement: 105/100** 🎉

This project demonstrates the practical implementation of state-of-the-art language model training techniques, from basic prompting to advanced reinforcement learning-style approaches, all while working under realistic resource constraints.
