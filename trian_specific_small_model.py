import pandas as pd
import numpy as np
import torch
import random
import os
from datasets import Dataset
import evaluate
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Set random seed to ensure reproducibility of results
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# Define label mapping
label_mapping = {0: 'Entailment', 1: 'Neutral', 2: 'Contradiction'}

# Load data
train_df = pd.read_csv('/home/zhengqing/DS+/dataset/xnli/train.csv')
test_df = pd.read_csv('/home/zhengqing/DS+/dataset/xnli/validation.csv')

# View label distribution
print("Training set label distribution:")
print(train_df['label'].value_counts())
print("\nTest set label distribution:")
print(test_df['label'].value_counts())

# Convert Pandas DataFrame to Hugging Face Dataset
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# Initialize the tokenizer
tokenizer = RobertaTokenizer.from_pretrained('/home/zhengqing/DS+/LLM/roberta-base')

# Define the preprocessing function
def preprocess_function(examples):
    return tokenizer(
        examples['premise'],
        examples['hypothesis'],
        padding='max_length',
        truncation=True,
        max_length=512  # Can be adjusted as needed
    )

# Preprocess the dataset
encoded_train = train_dataset.map(preprocess_function, batched=True)
encoded_test = test_dataset.map(preprocess_function, batched=True)

# Set the format to what PyTorch needs
encoded_train = encoded_train.rename_column("label", "labels")
encoded_test = encoded_test.rename_column("label", "labels")
encoded_train.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
encoded_test.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

# Define evaluation metrics
def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    return {
        'accuracy': accuracy,
        'f1': f1
    }

# Initialize the model
model = RobertaForSequenceClassification.from_pretrained('/home/zhengqing/DS+/LLM/roberta-base', num_labels=3)

# Define training parameters
training_args = TrainingArguments(
    output_dir='./xnli-roberta-results',                # Directory for output results
    num_train_epochs=3,                   # Total number of training epochs
    per_device_train_batch_size=8,        # Batch size per device during training (adjust according to GPU memory)
    per_device_eval_batch_size=8,         # Batch size per device during evaluation
    warmup_ratio=0,                         # Warm-up ratio
    learning_rate=5e-5,                      # Explicitly set the learning rate
    weight_decay=0.01,                     # Weight decay
    logging_dir='./xnli-roberta-logs',                  # Log directory
    logging_steps=100,                      # Step interval for logging
    evaluation_strategy="epoch",           # Evaluation strategy
    save_strategy="epoch",                 # Saving strategy
    load_best_model_at_end=True,           # Load the best model at the end of training
    metric_for_best_model="accuracy",            # Metric used to compare the best model
    greater_is_better=True,                # Whether the metric is better when larger
    seed=42,                               # Random seed
    save_total_limit=3,                    # Maximum number of checkpoints to save
    fp16=True,                             # Enable half-precision training if using GPU and supported
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_train,
    eval_dataset=encoded_test,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# Train the model
trainer.train()

# Evaluate the model
results = trainer.evaluate()
print(f"Evaluation results: {results}")

# Generate a detailed classification report
def get_classification_report(trainer, dataset):
    predictions = trainer.predict(dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids
    report = classification_report(labels, preds, target_names=['Entailment', 'Neutral', 'Contradiction'])
    return report

print("Classification report:")
print(get_classification_report(trainer, encoded_test))

# Generate prediction results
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

# Map labels to names
true_labels_names = [label_mapping[label] for label in true_labels]
predicted_labels_names = [label_mapping[label] for label in predicted_labels]

# Create a DataFrame
output_df = pd.DataFrame({
    'true_label': true_labels_names,
    'predicted_label': predicted_labels_names,
    'confidence': confidences
})

# Save to a CSV file
output_csv_path = './roberta_predictions_xnli.csv'  # You can change the path as needed
output_df.to_csv(output_csv_path, index=False)
print(f"Prediction results have been saved to {output_csv_path}")

# **End of new section**

# Save the model and tokenizer
output_dir = './xnli-roberta-model'
os.makedirs(output_dir, exist_ok=True)
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Model has been saved to {output_dir}")