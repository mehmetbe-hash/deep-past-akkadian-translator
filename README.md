---
language:
  - akk
  - en
library_name: transformers
tags:
  - translation
  - seq2seq
  - byt5
  - cuneiform
  - old-assyrian
  - kaggle
datasets:
  - deep-past-initiative-machine-translation
metrics:
  - bleu
  - chrf
pipeline_tag: translation
---

## Live Demo & Model Weights

- **Streamlit App:** https://deep-past-akkadian-translator.streamlit.app
- **Hugging Face Model:** https://huggingface.co/Memolarousse/deep-past-byt5-akkadian
- **Base Architecture:** Fine-tuned `byt5-small` (Old Assyrian transliteration → English)
# Deep Past Challenge - Translate Akkadian to English

Baseline Neural Machine Translation (NMT) project for Old Assyrian cuneiform transliterations using fine-tuned `byt5-small`.

## Project Structure
- `app.py`: Streamlit inference interface.
- `requirements.txt`: Python dependencies.
- `submission.csv`: Validated Kaggle baseline submission (`4` rows, `id`, `translation`).

## Baseline Results (2 Epochs, Validation Split)
- **Train Loss:** `0.9748`
- **Validation Loss:** `0.7603`
- **Validation BLEU:** `0.35`
- **Validation chrF++:** `11.32`
- **Kaggle Late Submission:** Public `5.6865` / Private `5.9390`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
