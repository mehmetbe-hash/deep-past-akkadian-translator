import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

st.set_page_config(page_title="Deep Past - Akkadian to English", layout="wide")
st.title("Deep Past Challenge: Akkadian to English")
st.caption("Baseline NMT demo powered by fine-tuned ByT5-small on Old Assyrian transliterations")

MODEL_ID = st.text_input(
    "Hugging Face Model ID",
    value="mehmetbee/deep-past-byt5-akkadian",
)

@st.cache_resource(show_spinner="Model yükleniyor...")
def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return tokenizer, model, device

text = st.text_area(
    "Old Assyrian Transliteration",
    value="KIŠIB ma-nu-ba-lúm-a-šur DUMU ṣí-lá-{d}IM",
    height=120,
)

col1, col2 = st.columns(2)
with col1:
    num_beams = st.slider("Num Beams", min_value=1, max_value=4, value=2)
with col2:
    max_new_tokens = st.slider("Max New Tokens", min_value=32, max_value=256, value=128)

if st.button("Translate", type="primary"):
    clean_text = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean_text:
        st.warning("Lütfen çevrilecek bir metin girin.")
    elif not MODEL_ID.strip():
        st.warning("Lütfen geçerli bir Hugging Face Model ID girin.")
    else:
        try:
            tokenizer, model, device = load_model(MODEL_ID.strip())
            enc = tokenizer(
                [clean_text],
                max_length=512,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad(), st.spinner("Çevriliyor..."):
                gen_ids = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    no_repeat_ngram_size=3,
                )

            pred = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            st.subheader("English Translation")
            st.write(pred)
        except Exception as e:
            st.error(f"Çeviri sırasında hata oluştu: {e}")
```[cite: 17, 18]

`mehmetbee/deep-past-byt5-akkadian` kısmını Hugging Face'te açtığınız gerçek model repo adıyla aynı yapmayı unutmayın[cite: 17].