import json
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import TextVectorization

# Load model and vectorizer
@st.cache_resource
def load_model_and_vectorizer():
    model = load_model('toxicity.h5')
    
    with open('vectorizer_config.json', 'r') as f:
        config = json.load(f)
    
    with open('vectorizer_vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    
    vectorizer = TextVectorization.from_config(config)
    vectorizer.set_vocabulary(vocab)
    
    return model, vectorizer

st.title('🛡️ Comment Toxicity Analyzer')

# Load model with spinner
with st.spinner('Loading model...'):
    model, vectorizer = load_model_and_vectorizer()

inp_text = st.text_area('Comment:', placeholder='Enter your comment here...')

if st.button('🔍 Analyze', type='primary'):
    if inp_text:
        # Show loading spinner during analysis
        with st.spinner('Analyzing comment...'):
            vec_text = vectorizer(inp_text)
            output = model.predict(np.expand_dims(vec_text, 0))

        st.subheader('Results:')
        
        categories = [
            ('Toxic', 0),
            ('Severe Toxic', 1), 
            ('Obscene', 2),
            ('Threat', 3),
            ('Insult', 4),
            ('Identity Hate', 5)
        ]
        
        for category, idx in categories:
            if output[0][idx] > 0.5:
                st.error(f'{category}: True ({output[0][idx]:.1%})')
            else:
                st.success(f'{category}: False ({output[0][idx]:.1%})')
    else:
        st.error('Please enter a comment first!')