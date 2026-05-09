import torch
import pandas as pd
from vllm import LLM, SamplingParams
import torch.nn.functional as F

# Define a function to process the CSV file
def process_csv(input_file, output_file):
    try:
        df = pd.read_csv(input_file)
        confidence_list = []
        for index, row in df.iterrows():
            predicted_label = row['predicted_label']
            if predicted_label == 'Contradiction':
                confidence = row['Contradiction_logit']
            elif predicted_label == 'Neutral':
                confidence = row['Neutral_logit']
            elif predicted_label == 'Entailment':
                confidence = row['Entailment_logit']
            # Handle cases containing %
            if isinstance(confidence, str) and '%' in confidence:
                confidence = float(confidence.replace('%', '')) / 100
            confidence_list.append(confidence)
        df['confidence'] = confidence_list
        new_df = df[['true_label', 'predicted_label', 'confidence']]
        new_df.to_csv(output_file, index=False)
        print(f"Processing completed. The new file has been saved as {output_file}")
    except FileNotFoundError:
        print(f"Error: File {input_file} not found!")
    except Exception as e:
        print(f"Error: An unknown error occurred: {e}")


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

prompts = []
df = []
labels_map = {
    'Ent': 0,
    'Neutral': 1,
    'Contr': 2
}

df = pd.read_csv('/home/zhengqing/DS+/dataset/xnli/validation.csv').to_dict('records')
for item in df:
    user_msg = user_msg_template.format(premise=item['premise'], hypothesis=item['hypothesis'])
    prompts.append(system_prompt + "\n" + user_msg)
    
llm = LLM(model=MODEL_DIR, trust_remote_code=True, enable_lora=False, gpu_memory_utilization=0.9)

sampling_params = SamplingParams(
    max_tokens=1,
    temperature=0,
    logprobs=20
)

outputs = llm.generate(prompts, sampling_params)
print(f"A total of {len(outputs)} data items are predicted...")

requests_id = []
premise_list = [item['premise'] for item in df]
hypothesis_list = [item['hypothesis'] for item in df]
label_text_map = {0: 'Entailment', 1: 'Neutral', 2: 'Contradiction'}
true_labels = [label_text_map[item['label']] for item in df]
predict_labels = []
contradiction_logit = []
neutral_logit = []
entailment_logit =[]


for output in outputs:
    requests_id.append(output.request_id)
    predict_labels.append(output.outputs[0].text)
    
    target_labels = ["Contr", "Ent", "Neutral"]
    decode_tokens = []
    logits_items = []
    current_labels = []
    
    for index, logit in output.outputs[0].logprobs[0].items():
        decode_token = logit.decoded_token.strip().capitalize()
        if decode_token in target_labels and decode_token not in current_labels:
            current_labels.append(decode_token)
            decode_tokens.append(decode_token)
            logits_items.append(logit.logprob)

    logit_dict = {}
    probs = F.softmax(torch.tensor(logits_items), dim=-1)

    for i in range(len(decode_tokens)):
        logit_dict[decode_tokens[i]] = f"{probs[i].item()*100:.2f}%"

    # Ensure that all three logit columns are filled with values. If missing, fill with 'Missing'
    contradiction_logit.append(logit_dict.get("Contr", "Missing"))
    entailment_logit.append(logit_dict.get("Ent", "Missing"))
    neutral_logit.append(logit_dict.get("Neutral", "Missing"))
    
df_out = pd.DataFrame({
    'request_id': requests_id,
    'premise': premise_list,
    'hypothesis': hypothesis_list,
    'true_label': true_labels,
    'predicted_label': predict_labels,
    'Contradiction_logit': contradiction_logit,
    'Neutral_logit': neutral_logit,
    'Entailment_logit': entailment_logit
})

# Calculate the number of correct predictions
correct_count = sum([pred == true for pred, true in zip(predict_labels, true_labels)])
total_count = len(true_labels)

# Print the number of errors and the accuracy
print(f"Total number of predictions: {total_count}")
print(f"Number of correct predictions: {correct_count}")
print(f"Number of incorrect predictions: {total_count - correct_count}")
print(f"Accuracy: {correct_count / total_count * 100:.2f}%")


# Save the CSV file
column_order = ['request_id', 'premise', 'hypothesis', 'true_label', 'predicted_label',
                'Contradiction_logit', 'Neutral_logit', 'Entailment_logit']
df_out = df_out[column_order]

input_file = 'results.csv'
output_file = 'glm4-9b_results.csv'
df_out.to_csv(input_file, index=False, encoding='utf-8-sig')
print("Temporary CSV file has been saved.")

# Call the processing function
process_csv(input_file, output_file)