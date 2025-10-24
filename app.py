import streamlit as st
import pandas as pd
import torch
import time
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import numpy as np

# CUDA/CPU kullanımı için cihaz ayarı
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Model ve Tokenizer Yükleme (Performans için Streamlit cache kullanılıyor)
@st.cache_resource
def load_model_and_tokenizer():
    """Modeli ve tokenizer'ı yükler ve cihaz ayarlarını yapar."""
    try:
        # Tokenizer'ı yerel klasörden yükleme
        # Modelin eğitildiği DistilBERT versiyonu baz alınır
        tokenizer = DistilBertTokenizer.from_pretrained('./sentiment_tokenizer')
        
        # Modeli kaydedilen klasörden yükleme
        # Model.save() ile kaydedilen klasör adını kullanırız.
        model = DistilBertForSequenceClassification.from_pretrained('./sentiment_model')
        
        model.to(DEVICE)
        model.eval()
        st.success("✅ Model (DistilBERT) ve Tokenizer başarıyla yüklendi!")
        return model, tokenizer
    except Exception as e:
        st.error(f"Hata: Model veya Tokenizer yüklenemedi. 'sentiment_model' ve 'sentiment_tokenizer' klasörlerinin bu dizinde olduğundan emin olun. Detay: {e}")
        st.stop()


# 2. Tahmin Fonksiyonu
def predict_sentiment(model, tokenizer, review_text):
    """Metin yorumunu alır ve duygu analizi tahminini döndürür."""
    if not review_text:
        return 0, 0.0, "Giriş Yok"

    # Tokenizasyon
    # Modelinize uygun max_length değeri ayarlayın (genellikle 128 veya 256)
    encoding = tokenizer.encode_plus(
        review_text,
        add_special_tokens=True,
        max_length=256,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    
    # Cihaza gönderme
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)

    with torch.no_grad():
        # Tahmin (logits)
        outputs = model(input_ids, attention_mask=attention_mask)
        
        # Sınıf olasılıklarını hesapla
        probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    
    # Varsayım: 0 = Negatif, 1 = Pozitif
    prediction_index = np.argmax(probabilities)
    
    # Olasılık yüzdesi
    confidence = probabilities[prediction_index]
    
    # Etiket Çevirisi
    if prediction_index == 1:
        sentiment_label = "Pozitif (Positive)"
    else:
        sentiment_label = "Negatif (Negative)"
        
    return prediction_index, confidence, sentiment_label


# 3. Streamlit Arayüzü
st.set_page_config(
    page_title="Sinema Yorumu Duygu Analizi",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.title("🎬 Sinema Yorumu Duygu Analizi")
st.markdown("Bir film yorumu girin ve DistilBERT tabanlı modelin yorumun duygu durumunu tahmin etmesini sağlayın.")

# Model ve Tokenizer'ı yükle
model, tokenizer = load_model_and_tokenizer()

# Kullanıcı giriş alanı
st.subheader("Yorum Girişi")
review_text = st.text_area(
    "Lütfen bir sinema yorumu girin:", 
    placeholder="Örn: Bu filmin senaryosu inanılmaz zayıf ve oyunculuklar felaketti. Tamamen zaman kaybı.", 
    height=200
)

# Tahmin butonu
if st.button("Duyguyu Analiz Et", type="primary"):
    if not review_text:
        st.warning("Lütfen analiz etmek için bir metin girin.")
    else:
        with st.spinner('Duygu analizi hesaplanıyor...'):
            time.sleep(0.5) # Kısa bekleme
            
            # Tahmini yap
            prediction, confidence, label = predict_sentiment(model, tokenizer, review_text)
            
            st.subheader("Analiz Sonucu")
            
            # Sonucu renklendirerek göster
            if prediction == 1: # Pozitif
                st.markdown(f"**Sonuç:** <span style='color:green; font-size:24px;'>{label}</span>", unsafe_allow_html=True)
                st.balloons()
            else: # Negatif
                st.markdown(f"**Sonuç:** <span style='color:red; font-size:24px;'>{label}</span>", unsafe_allow_html=True)

            # Olasılık/Güven metriği
            st.metric(
                label="Güvenirlik Puanı",
                value=f"{confidence * 100:.2f}%",
            )
            
            # Olasılık çubuğu (Pozitifliğe göre)
            st.progress(confidence if prediction == 1 else 1.0 - confidence)

st.markdown("---")
st.caption("Kullanılan Model: DistilBERT For Sequence Classification")