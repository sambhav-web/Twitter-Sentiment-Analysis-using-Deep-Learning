import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences
with open("tokenizer.pkl","rb") as f:
    tokenizer=pickle.load(f)
model=load_model("model.keras")
def classify(text):
  text=tokenizer.texts_to_sequences(text)
  text=pad_sequences(text,maxlen=166)
  pred=model.predict(text)
  pred=np.argmax(pred,axis=1)[0]
  sentiment_map={
    0:'Irrelevant',
    1:'Negative',
    2:'Neutral',
    3:'Positive'
  }
  return sentiment_map.get(pred)
st.title("Tweet Sentiment Analyser")
st.info("**Note:** This RNN based model is built from scratch")
message=st.text_input("Enter your tweet :")
if st.button('Sentiment'):
  container=st.container(border=True)
  sentiment=classify(message)
  container.success(f"Sentiment of the tweet : {sentiment}")