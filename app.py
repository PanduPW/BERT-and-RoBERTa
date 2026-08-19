import streamlit as st
import pandas as pd
from transformers import pipeline
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import os

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")
st.title("📊 Ukraine Financial Aid Sentiment Analysis")
st.markdown("Model Comparison: BERT vs RoBERTa")

# --- 2. LOAD MODELS FUNCTION ---
@st.cache_resource
def load_models():
    # Menggunakan absolute path agar Streamlit selalu bisa menemukan foldernya
    base_dir = os.path.dirname(os.path.abspath(__file__))
    bert_path = os.path.join(base_dir, "bert_financial_sentiment")
    roberta_path = os.path.join(base_dir, "roberta_financial_sentiment_model")
    
    # Loading local model folders dengan GPU (device=0) agar cepat
    try:
        bert_pipe = pipeline("sentiment-analysis", model=bert_path, tokenizer=bert_path, truncation=True, max_length=512, device=0)
        roberta_pipe = pipeline("sentiment-analysis", model=roberta_path, tokenizer=roberta_path, truncation=True, max_length=512, device=0)
    except Exception:
        bert_pipe = pipeline("sentiment-analysis", model=bert_path, tokenizer=bert_path, truncation=True, max_length=512)
        roberta_pipe = pipeline("sentiment-analysis", model=roberta_path, tokenizer=roberta_path, truncation=True, max_length=512)
        
    return bert_pipe, roberta_pipe

bert_model, roberta_model = load_models()

# Mapping dibuat sedikit lebih robust (menangani huruf kecil/besar)
label_map = {
    "LABEL_0": "Negative", "label_0": "Negative", "negative": "Negative",
    "LABEL_1": "Neutral",  "label_1": "Neutral",  "neutral": "Neutral",
    "LABEL_2": "Positive", "label_2": "Positive", "positive": "Positive"
}

st.divider() # Garis pembatas biar rapi

# --- FITUR TAMBAHAN: SINGLE COMMENT PREDICTION ---
st.markdown("### 📝 Test a Single Comment")
st.write("Type or paste comments from Reddit here to see live predictions from both models.")

user_input = st.text_area("Enter text:", placeholder="e.g., I strongly believe providing financial aid is the right thing to do.", height=100)

if st.button("🔍 Predict Comment"):
    if user_input.strip() == "":
        st.warning("⚠️ Empty text. Please enter a comment.")
    else:
        with st.spinner('Analyzing sentiment...'):
            # Melakukan prediksi untuk teks tunggal
            bert_res = bert_model(user_input, truncation=True, max_length=512)[0]
            roberta_res = roberta_model(user_input, truncation=True, max_length=512)[0]
            
            # Mapping hasil (sama dengan logika batch)
            bert_label = label_map.get(str(bert_res['label']).upper(), "Neutral") if "LABEL" in str(bert_res['label']).upper() else label_map.get(str(bert_res['label']).lower(), "Neutral")
            roberta_label = label_map.get(str(roberta_res['label']).upper(), "Neutral") if "LABEL" in str(roberta_res['label']).upper() else label_map.get(str(roberta_res['label']).lower(), "Neutral")
            
            # Menampilkan hasil berdampingan
            st.markdown("#### 🎯 Prediction Results")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.info(f"**🤖 BERT Model**\n\nSentiment: **{bert_label}**\n\nConfidence: `{bert_res['score']:.4f}`")
            with res_col2:
                st.success(f"**🚀 RoBERTa Model**\n\nSentiment: **{roberta_label}**\n\nConfidence: `{roberta_res['score']:.4f}`")

st.divider() # Garis pembatas sebelum masuk ke fitur CSV
# --- 3. DATA UPLOAD ---
with st.sidebar:
    st.header("📂 Upload Dataset")
    st.info("Make sure to upload the file that you have cleaned using the previous script.")
    uploaded_file = st.file_uploader("Upload Cleaned CSV file", type=["csv"])

# --- 4. ANALYSIS PROCESS ---
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Data Preview", df.head())
    
    col1, col2 = st.columns(2)
    with col1:
        text_column = st.selectbox("Select the column containing the text:", df.columns)
    with col2:
        date_column = st.selectbox("Select the Date column (Optional):", ["None"] + list(df.columns))

    if st.button("🚀 Start Analysis"):
        with st.spinner('Models are predicting sentiment. Please wait...'):
            
            # Convert text column to list for batch processing
            texts = df[text_column].astype(str).tolist()
            
            # Batch Prediction using GPU (faster)
            bert_results = bert_model(texts, batch_size=32, truncation=True, max_length=512)
            roberta_results = roberta_model(texts, batch_size=32, truncation=True, max_length=512)
            
            # Mapping results to readable labels
            df['BERT_Prediction'] = [label_map.get(str(res['label']).upper(), "Neutral") if "LABEL" in str(res['label']).upper() else label_map.get(str(res['label']).lower(), "Neutral") for res in bert_results]
            df['RoBERTa_Prediction'] = [label_map.get(str(res['label']).upper(), "Neutral") if "LABEL" in str(res['label']).upper() else label_map.get(str(res['label']).lower(), "Neutral") for res in roberta_results]
            
        st.success("Analysis Complete!")
        
        # --- 5. TABS FOR VISUALIZATION ---
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Distribution", "☁️ Word Clouds", "📈 Sentiment Shift", "📋 Result Data"])
        
        # TAB 1: PIE CHARTS
        with tab1:
            st.subheader("Sentiment Distribution Comparison")
            c1, c2 = st.columns(2)
            with c1:
                fig_bert = px.pie(df, names='BERT_Prediction', title='BERT Sentiment', color_discrete_map={"Negative": "#EF553B", "Neutral": "#00CC96", "Positive": "#636EFA"})
                st.plotly_chart(fig_bert, use_container_width=True)
            with c2:
                fig_roberta = px.pie(df, names='RoBERTa_Prediction', title='RoBERTa Sentiment', color_discrete_map={"Negative": "#EF553B", "Neutral": "#00CC96", "Positive": "#636EFA"})
                st.plotly_chart(fig_roberta, use_container_width=True)
                
        # TAB 2: WORD CLOUDS (SEPARATED)
        with tab2:
            st.subheader("Word Clouds by Sentiment (Based on RoBERTa)")
            sentiments = ["Positive", "Neutral", "Negative"]
            
            for sentiment in sentiments:
                st.markdown(f"#### ☁️ {sentiment} Sentiment Keywords")
                subset_text = " ".join(df[df['RoBERTa_Prediction'] == sentiment][text_column].astype(str))
                
                if len(subset_text.strip()) > 10:
                    wc = WordCloud(width=800, height=300, background_color='white', max_words=100, colormap='viridis').generate(subset_text)
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis("off")
                    st.pyplot(fig)
                else:
                    st.info(f"Not enough data for {sentiment} word cloud.")
                st.divider()

        # TAB 3: SENTIMENT SHIFT OVER TIME
        with tab3:
            st.subheader("Trend of Sentiment Over Time: BERT vs RoBERTa")
            if date_column != "None":
                try:
                    df['Formatted_Date'] = pd.to_datetime(df[date_column]).dt.date
                    
                    st.markdown("#### 🔵 BERT Model Timeline")
                    timeline_bert = df.groupby(['Formatted_Date', 'BERT_Prediction']).size().reset_index(name='Count')
                    fig_bert_time = px.line(timeline_bert, x='Formatted_Date', y='Count', color='BERT_Prediction', markers=True, 
                                           color_discrete_map={"Negative": "#EF553B", "Neutral": "#00CC96", "Positive": "#636EFA"})
                    st.plotly_chart(fig_bert_time, use_container_width=True)

                    st.divider()

                    st.markdown("#### 🟢 RoBERTa Model Timeline")
                    timeline_roberta = df.groupby(['Formatted_Date', 'RoBERTa_Prediction']).size().reset_index(name='Count')
                    fig_roberta_time = px.line(timeline_roberta, x='Formatted_Date', y='Count', color='RoBERTa_Prediction', markers=True, 
                                           color_discrete_map={"Negative": "#EF553B", "Neutral": "#00CC96", "Positive": "#636EFA"})
                    st.plotly_chart(fig_roberta_time, use_container_width=True)
                except Exception as e:
                    st.error(f"Error processing dates: {e}")
            else:
                st.info("💡 Please select a Date column to see the timeline.")

        # TAB 4: RESULT DATA
        with tab4:
            st.subheader("Final Predicted Dataset")
            st.dataframe(df[[text_column, 'BERT_Prediction', 'RoBERTa_Prediction']])
            
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(label="⬇️ Download Results (CSV)", data=csv, file_name='sentiment_results.csv', mime='text/csv')
else:
    st.info("Please upload the cleaned CSV file to begin.")



    ##"/c/Users/Nitro 16/AppData/Local/Programs/Python/Python313/python.exe" -m streamlit run app.py