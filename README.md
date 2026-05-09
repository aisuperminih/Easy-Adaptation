# Easy Adaptation for Large Models: Surpassing Fine-tuning by Collaborating with Small Models


EA aims to leverage Specific Small Models (SSMs) to approximate the unknown distribution of Large Models (LMs) on specific tasks, thereby enabling LMs to adapt to new tasks and addressing the challenges of high resource costs and parameter dependency in PEFT methods.

## Abstract

>> In recent years, Parameter Efficient Fine-Tuning (PEFT) has played a critical role in adapting Large Models (LMs) to diverse specific tasks. However, PEFT methods always face follow challenges: 1.High resource cost. Even though PEFT methods effectively reduce the memory requirements for fine-tuning, they still face challenges of insufficient memory and excessive time cost under extreme conditions. 2.Parameter dependency. PEFT methods rely on parameter updates to incorporate task-specific knowledge. However, with the increasing commercialization of LMs, the majority of companies have adopted a model closed-source strategy, where users can only access LMs through APIs. Although small models are significantly inferior to LMs in overall performance, they can achieve comparable results on particular distributions of specific tasks. Therefore, we proposes a parameter-free model adaptation framework, Easy Adaptation (EA) that trains Specific Small Models (SSMs) to complement the underfitted distributions of the LM. We validate the effectiveness of EA through extensive experiments. Particularly, in image classification tasks, EA enhances the performance of LLaVA-V1.6-7B by $2.47\%$, surpassing LoRA by $1.07\%$, while requiring only $1/23\%$ of LoRA's training time.
>>

## The framework of the proposed EA.

![fig1](imgs/EA_with_Collaboration.png "fig1")

## Installation

This code is requires the packages listed in `requirements.txt`.

### Requirement

| Mandatory    | Minimum | Recommend |
| ------------ | ------- | --------- |
| python       | 3.9     | 3.10      |
| torch        | 2.0.0   | 2.6.0     |
| transformers | 4.45.0  | 4.50.0    |
| datasets     | 2.16.0  | 3.2.0     |
| accelerate   | 0.34.0  | 1.2.1     |
| peft         | 0.14.0  | 0.15.1    |
| trl          | 0.8.6   | 0.9.6     |

| Optional     | Minimum | Recommend |
| ------------ | ------- | --------- |
| CUDA         | 11.6    | 12.2      |
| deepspeed    | 0.10.0  | 0.16.4    |
| bitsandbytes | 0.39.0  | 0.43.1    |
| vllm         | 0.4.3   | 0.8.2     |
| flash-attn   | 2.5.6   | 2.7.2     |


To run the code, we recommend setting up a virtual environment, e.g. using `virtualenv` or `conda`:

### `virtualenv`

```
# pip install virtualenv
cd <path-to-EA>
virtualenv myenv
source myenv/bin/activate
pip install -r requirements.txt
```

### `conda`

```
cd <path-to-EA>
conda create --name myenv
source activate myenv
conda install -r requirements.txt
```

## Running experiments

We have implemented the [`XNLI`](https://huggingface.co/datasets/facebook/xnli),
[`Yelp_Review`](https://huggingface.co/datasets/Yelp/yelp_review_full), and [`CIFAR-10`](https://www.cs.toronto.edu/%7Ekriz/cifar.html) datasets.

### XNLI example
```
cd <path-to-EA-directory>

# Activate virtual environment
source myenv/bin/activate  # or 'source activate myenv' for conda

# Train the small model with the training dataset to get the specific small model.
python trian_specific_small_model.py

# Get the results of the specific small model on the validation dataset.
python use_specific_samll_model.py

# Get the results of the large model on the validation dataset.
python use_large_model.py

# Get the specific data.
python get_specific_data.py

# Train the small model with the specific data to get the augmented small model.
python trian_augmented_small_model.py

# Get the results of the augmented small model on the validation dataset.
python use_augmented_samll_model.py

# Get the best router combination with the prediction results of three models on the validation dataset.
python get_best_router.py

# Use the best router combination for the three models to make predictions on the test dataset.
python combine.py
```

## License

MIT