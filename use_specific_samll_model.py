import pandas as pd
import numpy as np
import torch
import random
import os
from datasets import Dataset
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, classification_report
import time

# 1. Set a random seed to ensure the reproducibility of results
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# 2. Define the label mapping
label_mapping = {0: 'Entailment', 1: 'Neutral', 2: 'Contradiction'}

# 3. Load the test data
test_csv_path = '/home/zhengqing/DS+/dataset/xnli/validation.csv'  # Please modify according to the actual path
test_df = pd.read_csv(test_csv_path)

# View the label distribution (optional)
print("Test set label distribution:")
print(test_df['label'].value_counts())

# 4. Convert the Pandas DataFrame to a Hugging Face Dataset
test_dataset = Dataset.from_pandas(test_df)

# 5. Load the saved tokenizer and model
saved_model_path = '/home/zhengqing/DS+/use_small_model_train_xnli/enhance_roberta/xnli-roberta-results/checkpoint-3068'  # Please modify according to the actual saved path
tokenizer = RobertaTokenizer.from_pretrained(saved_model_path)
model = RobertaForSequenceClassification.from_pretrained(saved_model_path, num_labels=3)

# 6. Define the preprocessing function
def preprocess_function(examples):
    return tokenizer(
        examples['premise'],
        examples['hypothesis'],
        padding='max_length',
        truncation=True,
        max_length=512  # Adjust as needed
    )

# 7. Preprocess the test data
encoded_test = test_dataset.map(preprocess_function, batched=True)

# 8. Set the format to what PyTorch needs
encoded_test = encoded_test.rename_column("label", "labels")
encoded_test.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

# 9. Define the evaluation metrics (optional, but not mainly used for prediction)
def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    return {
        'accuracy': accuracy,
        'f1': f1
    }

# 10. Define the training parameters (mainly used for the Trainer, but no training will be performed)
training_args = TrainingArguments(
    output_dir='./xnli_roberta-results_test',                # Directory for output results
    per_device_eval_batch_size=8,                        # Batch size per device during evaluation
    evaluation_strategy="epoch",                           # Evaluation strategy
    seed=42,                                               # Random seed
)

# 11. Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=encoded_test,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# 12. Generate prediction results
start_time = time.time()
print("Starting to generate prediction results...")
predictions = trainer.predict(encoded_test)
preds = np.argmax(predictions.predictions, axis=1)
# Calculate probabilities
probs = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
# Extract the confidence of each prediction
confidences = probs[np.arange(len(preds)), preds]
# Get the true labels
true_labels = predictions.label_ids
# Get the predicted labels
predicted_labels = preds

# 13. Map labels to names
true_labels_names = [label_mapping[label] for label in true_labels]
predicted_labels_names = [label_mapping[label] for label in predicted_labels]

# 14. Create a DataFrame
output_df = pd.DataFrame({
    'true_label': true_labels_names,
    'predicted_label': predicted_labels_names,
    'confidence': confidences
})

# 15. Save to a CSV file
output_csv_path = './roberta_predictions_xnli_train.csv'  # You can change the path as needed
output_df.to_csv(output_csv_path, index=False)
print(f"Prediction results have been saved to {output_csv_path}")

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Inference time taken: {elapsed_time:.2f} seconds")

# 16. Generate and print the classification report (optional)
report = classification_report(true_labels, predicted_labels, target_names=['Entailment', 'Neutral', 'Contradiction'])
print("Classification report:")
print(report)