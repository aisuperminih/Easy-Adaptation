import pandas as pd

# 1. Read the prediction files
glm4_enhance_roberta_df = pd.read_csv('glm4_enhance_roberta.txt', header=None, names=['glm4_enhance_roberta_predicted_label'])

# 2. Read the CSV files
roberta_df = pd.read_csv('roberta.csv')      # 1
glm4_9b_df = pd.read_csv('glm4-9b_results.csv')      # 2

# 3. Check if all files have the same number of rows
num_rows = glm4_enhance_roberta_df.shape[0]
if not (roberta_df.shape[0] == glm4_9b_df.shape[0] == num_rows):
    raise ValueError("All files must have the same number of rows!")

# 4. Verify that the true labels in all CSV files are consistent
# Assume the first column of the CSV files is 'true_label'
if not (roberta_df['true_label'].equals(glm4_9b_df['true_label'])):
    raise ValueError("The true labels (true_label) in all CSV files must be consistent!")

# 5. Merge all data into a single DataFrame
combined_df = pd.concat([ 
    roberta_df.add_prefix('roberta_'),
    glm4_9b_df.add_prefix('glm4_9b_'),
    glm4_enhance_roberta_df
], axis=1)

# 6. Initialize the final prediction column as empty
combined_df['final_predicted_label'] = pd.NA
combined_df['replacement_method'] = pd.NA

# 7. Define replacement steps and corresponding conditions
roberta_mask = combined_df['roberta_confidence'] >= 0.903
combined_df.loc[roberta_mask, 'final_predicted_label'] = combined_df.loc[roberta_mask, 'roberta_predicted_label']
combined_df.loc[roberta_mask, 'replacement_method'] = 'roberta'

glm4_9b_mask = (combined_df['roberta_confidence'] < 0.903) & \
               (combined_df['glm4_9b_confidence'] >= 0.77)
combined_df.loc[glm4_9b_mask, 'final_predicted_label'] = combined_df.loc[glm4_9b_mask, 'glm4_9b_predicted_label']
combined_df.loc[glm4_9b_mask, 'replacement_method'] = 'glm4_9b'

glm4_enhance_roberta_mask = combined_df['final_predicted_label'].isna()
combined_df.loc[glm4_enhance_roberta_mask, 'final_predicted_label'] = combined_df.loc[glm4_enhance_roberta_mask, 'glm4_enhance_roberta_predicted_label']
combined_df.loc[glm4_enhance_roberta_mask, 'replacement_method'] = 'glm4_enhance_roberta'

# 8. Calculate accuracy
true_labels = combined_df['roberta_true_label']
final_predictions = combined_df['final_predicted_label']

accuracy = (final_predictions == true_labels).mean()
print(f"Accuracy of the final blended prediction: {accuracy:.4f}")

# 9. Calculate the proportion of each replacement method
replacement_counts = combined_df['replacement_method'].value_counts()

total = combined_df.shape[0]
roberta_count = replacement_counts.get('roberta', 0)
glm4_9b_count = replacement_counts.get('glm4_9b', 0)
glm4_enhance_roberta_count = replacement_counts.get('glm4_enhance_roberta', 0)

print(f"Proportion predicted by RoBERTa: {roberta_count / total:.2%} ({roberta_count} times)")
print(f"Proportion replaced by GLM4-9B enhanced model: {glm4_9b_count / total:.2%} ({glm4_9b_count} times)")
print(f"Proportion replaced by GLM4 enhanced RoBERTa model: {glm4_enhance_roberta_count / total:.2%} ({glm4_enhance_roberta_count} times)")

# 10. Save the final blended prediction results to a CSV file
combined_df.to_csv('mixed_predictions.csv', index=False)    