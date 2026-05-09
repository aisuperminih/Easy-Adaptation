import pandas as pd
import numpy as np
import torch
import random
import os
from datasets import Dataset
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, classification_report
import time
from vllm import LLM, SamplingParams
import torch.nn.functional as F

# ----------------------- 小模型预测及错误数据提取 -----------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
label_mapping = {0: 'Entailment', 1: 'Neutral', 2: 'Contradiction'}

# 加载训练集
train_csv_path = '/home/zhengqing/DS+/dataset/xnli/train.csv'
train_df = pd.read_csv(train_csv_path)

# 转换为Hugging Face Dataset并预处理
train_dataset = Dataset.from_pandas(train_df)
saved_model_path = '/home/zhengqing/DS+/use_small_model_train_xnli/enhance_roberta/xnli-roberta-results/checkpoint-3068'
tokenizer = RobertaTokenizer.from_pretrained(saved_model_path)
model = RobertaForSequenceClassification.from_pretrained(saved_model_path, num_labels=3)

def preprocess_function(examples):
    return tokenizer(examples['premise'], examples['hypothesis'], padding='max_length', truncation=True, max_length=512)

encoded_train = train_dataset.map(preprocess_function, batched=True)
encoded_train = encoded_train.rename_column("label", "labels").set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

training_args = TrainingArguments(output_dir='./test', per_device_eval_batch_size=8, seed=42)
trainer = Trainer(model=model, args=training_args, eval_dataset=encoded_train)

# 生成预测结果并提取错误数据
predictions = trainer.predict(encoded_train)
preds = np.argmax(predictions.predictions, axis=1)
confidences = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=1).numpy()[np.arange(len(preds)), preds]

output_df = pd.DataFrame({
    'true_label': [label_mapping[l] for l in predictions.label_ids],
    'predicted_label': [label_mapping[p] for p in preds],
    'confidence': confidences,
    'premise': train_df['premise'],
    'hypothesis': train_df['hypothesis']
})

# 筛选小模型预测错误的数据
small_model_errors = output_df[output_df['true_label'] != output_df['predicted_label']].reset_index(drop=True)


# ----------------------- 大模型预测小模型错误数据 -----------------------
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

prompts = [system_prompt + "\n" + user_msg_template.format(premise=p, hypothesis=h) 
           for p, h in zip(small_model_errors['premise'], small_model_errors['hypothesis'])]

llm = LLM(model=MODEL_DIR, trust_remote_code=True, enable_lora=False, gpu_memory_utilization=0.9)
sampling_params = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
outputs = llm.generate(prompts, sampling_params)

big_model_predictions = []
for output, true_label in zip(outputs, small_model_errors['true_label']):
    pred_label = output.outputs[0].text.strip()
    logprobs = output.outputs[0].logprobs[0]
    
    # 提取三类logit
    contr_logit = next((lp.logprob for tk, lp in logprobs.items() if tk.strip() == 'Contr'), -np.inf)
    ent_logit = next((lp.logprob for tk, lp in logprobs.items() if tk.strip() == 'Ent'), -np.inf)
    neut_logit = next((lp.logprob for tk, lp in logprobs.items() if tk.strip() == 'Neutral'), -np.inf)
    
    big_model_predictions.append({
        'true_label': true_label,
        'predicted_label': pred_label,
        'premise': small_model_errors['premise'][output.request_id],
        'hypothesis': small_model_errors['hypothesis'][output.request_id],
        'Contradiction_logit': contr_logit,
        'Neutral_logit': neut_logit,
        'Entailment_logit': ent_logit
    })

big_model_df = pd.DataFrame(big_model_predictions)


# ----------------------- 筛选两者同时错误的样本并扩充数据集 -----------------------
# 映射大模型预测标签到标准格式
label_map_big = {'Contr': 'Contradiction', 'Ent': 'Entailment', 'Neutral': 'Neutral'}
big_model_df['predicted_label'] = big_model_df['predicted_label'].map(label_map_big)

# 找出两者都错误的样本
both_errors = big_model_df[(big_model_df['true_label'] != big_model_df['predicted_label']) &
                          (big_model_df['true_label'] != small_model_errors['predicted_label'])]

# 扩充三倍
augmented_data = pd.concat([both_errors] * 3, ignore_index=True)

# 合并到原训练集
final_train_df = pd.concat([train_df, augmented_data[['premise', 'hypothesis', 'true_label']]], ignore_index=True)

# 保存为specific.csv
final_train_df.to_csv('specific.csv', index=False)
print(f"成功生成包含扩充数据的训练集，共{len(final_train_df)}条数据")