import pandas as pd
import numpy as np
import torch
import random
from datasets import Dataset
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from vllm import LLM, SamplingParams
import torch.nn.functional as F

# ---------------------- General Configuration ----------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)

# Mapping from label indices (0,1,2) to text labels
label_mapping = {0: 'Entailment', 1: 'Neutral', 2: 'Contradiction'}  
# Mapping from text labels to label indices for evaluation
reverse_label_map = {'Entailment': 0, 'Neutral': 1, 'Contradiction': 2}  
# Mapping from LLM output labels to standard text labels
llm_label_map = {'Ent': 'Entailment', 'Neutral': 'Neutral', 'Contr': 'Contradiction'}  

# ---------------------- Reusable RoBERTa Prediction Function ----------------------
def roberta_predict(test_data, model_path, max_length=512, batch_size=8):
    """
    Perform prediction using a RoBERTa model and return results with confidence scores.
    :param test_data: DataFrame containing 'premise' and 'hypothesis' columns
    :param model_path: Path to the saved RoBERTa model
    :return: Prediction results DataFrame (true_label, predicted_label, confidence)
    """
    # Convert to Hugging Face Dataset
    test_dataset = Dataset.from_pandas(test_data)
    
    # Load tokenizer and model
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    model = RobertaForSequenceClassification.from_pretrained(model_path, num_labels=3)
    
    # Preprocessing function
    def preprocess(examples):
        return tokenizer(
            examples['premise'],
            examples['hypothesis'],
            padding='max_length',
            truncation=True,
            max_length=max_length
        )
    
    encoded_data = test_dataset.map(preprocess, batched=True)
    encoded_data = encoded_data.rename_column("label", "labels")
    encoded_data.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    
    # Training arguments for prediction only
    training_args = TrainingArguments(
        output_dir='./temp_results',
        per_device_eval_batch_size=batch_size,
        seed=42,
        logging_steps=0
    )
    
    # Initialize Trainer and predict
    trainer = Trainer(model=model, args=training_args, eval_dataset=encoded_data)
    predictions = trainer.predict(encoded_data)
    
    # Process results
    preds = np.argmax(predictions.predictions, axis=1)
    probs = F.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
    confidences = probs[np.arange(len(preds)), preds]
    
    return pd.DataFrame({
        'true_label': [label_mapping[label] for label in predictions.label_ids],
        'predicted_label': [label_mapping[label] for label in preds],
        'confidence': confidences,
        'premise': test_data['premise'],
        'hypothesis': test_data['hypothesis']
    })

# ---------------------- Level 1 Model: Base RoBERTa Prediction ----------------------
print("【Level 1 Model】Base RoBERTa Prediction...")
base_roberta_path = '/home/zhengqing/DS+/use_small_model_train_xnli/20_epoch_xnli_roberta/xnli-roberta-results/checkpoint-3068'
test_csv_path = '/home/zhengqing/DS+/dataset/xnli/test.csv'
test_df = pd.read_csv(test_csv_path)

# Base RoBERTa prediction
base_roberta_results = roberta_predict(test_df, base_roberta_path)
base_roberta_results.rename(columns={
    'predicted_label': 'base_roberta_pred',
    'confidence': 'base_roberta_conf'
}, inplace=True)

# Filter samples requiring level 2 model processing (base RoBERTa confidence < 0.903)
low_conf_base_mask = base_roberta_results['base_roberta_conf'] < 0.903
to_llm_data = base_roberta_results[low_conf_base_mask].reset_index(drop=True)
print(f"Samples requiring level 2 model processing: {len(to_llm_data)} (confidence < 0.903)")

# ---------------------- Level 2 Model: GLM4-9B LLM Prediction ----------------------
if not to_llm_data.empty:
    print("【Level 2 Model】GLM4-9B LLM Prediction...")
    MODEL_DIR = "/home/zhengqing/DS+/LLM/glm-4-9b"
    system_prompt = """ 
    Given the premise and the hypothesis, predict the relation between the premise and the hypothesis.
    - 'Contr' where the hypothesis contradicts the premise,
    - 'Ent' where the premise logically infers the hypothesis,
    - 'Neutral' where the hypothesis neither contradicts nor is inferred by the premise.

    Example1:
    premise: How do you know ? All this is their information again .
    hypothesis: This information belongs to them .
    answer: Ent
        
    Example2:
    premise: Vrenna and I both fought him and he nearly took us .
    hypothesis: Neither Vrenna nor myself have ever fought him .
    answer: Contr
        
    Example3:
    premise: Conceptually cream skimming has two basic dimensions - product and geography .
    hypothesis: Product and geography are what make cream skimming work .
    answer: Neutral

    Please directly select your answer from one of [Contr, Ent, Neutral] and DO NOT GIVE ANY EXPLANATIONS!
    """
    user_msg_template = """
    premise: {premise}
    hypothesis:{hypothesis}
    """
    
    # Generate prompts
    prompts = [system_prompt + user_msg_template.format(**row) for _, row in to_llm_data.iterrows()]
    
    # LLM prediction
    llm = LLM(model=MODEL_DIR, trust_remote_code=True, gpu_memory_utilization=0.9)
    outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
    
    # Parse results
    llm_preds = []
    llm_confs = []
    for output in outputs:
        pred_label = output.outputs[0].text.strip()
        llm_preds.append(llm_label_map.get(pred_label, 'Unknown'))  # Map to standard labels
        
        # Calculate LLM confidence (max softmax of logprobs)
        logprobs = [logit.logprob for logit in output.outputs[0].logprobs[0].values()]
        if logprobs:
            probs = F.softmax(torch.tensor(logprobs), dim=-1)
            llm_confs.append(probs.max().item())
        else:
            llm_confs.append(0.0)  # Handle edge cases
    
    to_llm_data['llm_pred'] = llm_preds
    to_llm_data['llm_conf'] = llm_confs
    
    # Filter samples requiring level 3 model processing (LLM confidence < 0.77)
    low_conf_llm_mask = to_llm_data['llm_conf'] < 0.77
    to_enhanced_roberta_data = to_llm_data[low_conf_llm_mask].reset_index(drop=True)
    print(f"Samples requiring level 3 model processing: {len(to_enhanced_roberta_data)} (LLM confidence < 0.77)")
else:
    to_enhanced_roberta_data = pd.DataFrame()

# ---------------------- Level 3 Model: Enhanced RoBERTa Prediction ----------------------
enhanced_roberta_path = '/home/zhengqing/DS+/use_small_model_train_xnli/glm4_enhance/xnli-roberta-results/checkpoint-10605'
if not to_enhanced_roberta_data.empty:
    print(f"【Level 3 Model】Enhanced RoBERTa ({enhanced_roberta_path}) Prediction...")
    enhanced_roberta_results = roberta_predict(
        to_enhanced_roberta_data[['premise', 'hypothesis', 'true_label']], 
        enhanced_roberta_path
    )
    enhanced_roberta_results.rename(columns={
        'predicted_label': 'enhanced_roberta_pred',
        'confidence': 'enhanced_roberta_conf'
    }, inplace=True)
else:
    enhanced_roberta_results = pd.DataFrame()

# ---------------------- Result Ensemble ----------------------
final_results = base_roberta_results.copy()

# 1. Use base RoBERTa directly (confidence ≥ 0.903)
final_results['final_pred'] = final_results['base_roberta_pred']
final_results['method'] = 'base_roberta'

# 2. Replace with LLM results (base RoBERTa confidence < 0.903 and LLM confidence ≥ 0.77)
llm_valid_mask = low_conf_base_mask & (to_llm_data['llm_conf'] >= 0.77)
final_results.loc[llm_valid_mask, 'final_pred'] = to_llm_data[llm_valid_mask]['llm_pred']
final_results.loc[llm_valid_mask, 'method'] = 'glm4_9b'

# 3. Replace with enhanced RoBERTa results (LLM confidence < 0.77)
if not enhanced_roberta_results.empty:
    # Match indices from enhanced RoBERTa predictions
    enhanced_valid_mask = final_results.index.isin(enhanced_roberta_results.index)
    final_results.loc[enhanced_valid_mask, 'final_pred'] = enhanced_roberta_results['enhanced_roberta_pred']
    final_results.loc[enhanced_valid_mask, 'method'] = 'enhanced_roberta'

# ---------------------- Evaluation and Output ----------------------
# Calculate accuracy
true_labels = final_results['true_label'].map(reverse_label_map)
pred_labels = final_results['final_pred'].map(reverse_label_map)
accuracy = (true_labels == pred_labels).mean()
print(f"\nFinal Ensemble Model Accuracy: {accuracy:.4f}")

# Calculate method usage proportions
method_counts = final_results['method'].value_counts(normalize=True).to_dict()
for method, ratio in method_counts.items():
    print(f"{method} Usage Proportion: {ratio:.2%} ({int(ratio * len(final_results))} samples)")

# Save results to CSV
final_results.to_csv('mixed_predictions.csv', index=False)
print("Results saved to mixed_predictions.csv")