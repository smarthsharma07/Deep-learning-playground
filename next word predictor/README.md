# Next Word Predictor

An LSTM-based next-word prediction model built with TensorFlow/Keras and trained on the CampusX Data Science Mentorship Program (DSMP 2023) FAQ corpus.

## Overview

`main.py` tokenizes the embedded `faqs` text, generates incremental n-gram sequences per line, trains a word-level LSTM language model, and runs multi-word autoregressive text completion from seed prompts.

## Project Structure

- `main.py` — Contains the FAQ dataset (`faqs`), data preprocessing (`build_training_data`), LSTM model definition (`build_model`), next-word inference (`predict_next_words`), and training/demo entrypoint (`main`).

## How It Works

1. **Tokenization & Sequence Generation (`build_training_data`)**
   - Fits a Keras `Tokenizer` on `faqs` (vocabulary size: `283`).
   - Splits the text by newline and creates incremental prefix sequences for each line (`863` training sequences).
   - Pre-pads sequences to the maximum sequence length (`57`), using all preceding tokens as input `X` and the final token as target `y`.

2. **Model Architecture (`build_model`)**
   - `Input(shape=(max_sequence_len - 1,))`
   - `Embedding(input_dim=total_words, output_dim=100)`
   - `LSTM(150)`
   - `Dense(total_words, activation="softmax")`
   - Compiled with `sparse_categorical_crossentropy`, `adam` optimizer, and `accuracy` metric.

3. **Text Generation (`predict_next_words`)**
   - Tokenizes and pre-pads a seed string, predicts the most probable next token with `np.argmax`, and appends the corresponding word from `tokenizer.index_word` for `num_words` steps.

## Requirements

- Python 3.x
- `tensorflow`
- `numpy`

Install dependencies if needed:

```bash
pip install tensorflow numpy
```

## Usage

Run the script from the project directory:

```bash
python main.py
```

The model trains for `100` epochs and prints sample 6-word completions for test prompts:

```text
'What is the course fee' -> 'What is the course fee for data science mentorship program dsmp'
'Where can we' -> 'Where can we contact you make the payment you'
'You have to' -> 'You have to contact us by sending a mail'
'Will Deep Learning' -> 'Will Deep Learning and nlp be a part of'
```
