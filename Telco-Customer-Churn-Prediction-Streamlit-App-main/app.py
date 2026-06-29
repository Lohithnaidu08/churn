"""
Telco Customer Churn Prediction - Main Application
Enhanced with ML best practices, explainability, and advanced features.
"""

import streamlit as st
import pandas as pd
import numpy as np
import base64
import warnings
import sys
from pathlib import Path

from utils import (
    ModelLoader, DataPreprocessor, ModelEvaluator, 
    DataValidator, predict_proba, ModelExplainer,
    display_data_quality_report
)

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="main-header">📱 Telco Customer Churn Prediction</p>', unsafe_allow_html=True)

# Info section
with st.expander("📖 About This Application"):
    st.markdown("""
    ### Overview
    This advanced ML application predicts customer churn for telecom companies using:
    - **Multiple Models**: XGBoost, CatBoost, LightGBM
    - **Model Explainability**: SHAP & LIME for interpretability
    - **Advanced Features**: Feature engineering, model ensemble, data validation
    - **Comprehensive Analytics**: Performance metrics, ROC curves, calibration plots
    
    ### Features
    1. **Single & Batch Predictions**: Predict for individual customers or upload datasets
    2. **Model Comparison**: Compare performance across multiple models
    3. **Model Explainability**: Understand why predictions are made
    4. **Data Quality Checks**: Comprehensive data validation
    5. **Advanced Analytics**: Multiple visualization types
    
    ### Dataset
    - **Source**: [Kaggle Telco Dataset](https://www.kaggle.com/blastchar/telco-customer-churn)
    - **Samples**: 7,043 customers
    - **Features**: 20 customer attributes
    - **Target**: Churn (Yes/No)
    """)

# Load data with caching
@st.cache_data
def load_data():
    try:
        df_churn = pd.read_csv("dataset/Telco-Customer-Churn-dataset-cleaned.csv")
        df_train = pd.read_csv('dataset/Telco-Customer-Churn-dataset-Train.csv', index_col=0)
        df_test = pd.read_csv('dataset/Telco-Customer-Churn-dataset-Test.csv', index_col=0)
        return df_churn, df_train, df_test
    except FileNotFoundError:
        st.error("❌ Dataset files not found. Please ensure data files are in the 'dataset' folder.")
        st.stop()

df_churn, df_train, df_test = load_data()

# Sidebar navigation
st.sidebar.markdown("---")
st.sidebar.markdown("## 🗂️ Navigation")

pages = {
    "📊 Overview": "overview",
    "🎯 Make Prediction": "predict",
    "📈 Model Performance": "performance",
    "🔍 Model Explainability": "explainability",
    "🔄 Model Comparison": "comparison",
    "📋 Data Quality": "data_quality",
    "⚙️ Advanced Analytics": "advanced"
}

selected_page = st.sidebar.radio("Select a page:", list(pages.keys()))
page_key = pages[selected_page]

# PAGE: Overview
if page_key == "overview":
    st.header("📊 Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Customers", df_churn.shape[0])
    with col2:
        st.metric("Total Features", df_churn.shape[1])
    with col3:
        churn_rate = (df_churn['Churn'].value_counts().get('Yes', 0) / len(df_churn)) * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    
    st.subheader("First 100 Rows")
    st.dataframe(df_churn.head(100), use_container_width=True)
    
    # Download dataset
    csv = df_churn.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="churn_data.csv">📥 Download Dataset</a>'
    st.markdown(href, unsafe_allow_html=True)
    
    # Data Statistics
    st.subheader("📈 Data Statistics")
    st.dataframe(df_churn.describe(), use_container_width=True)

# PAGE: Make Prediction
elif page_key == "predict":
    st.header("🎯 Make Prediction")
    
    prediction_mode = st.radio("Choose prediction mode:", ["Single Customer", "Batch Upload", "Random Test Sample"])
    
    @st.cache_data
    def get_preprocessor():
        X = df_train.drop("Churn", axis=1)
        preprocessor = DataPreprocessor()
        preprocessor.fit(X)
        return preprocessor
    
    preprocessor = get_preprocessor()
    
    # Model selection
    clf_name = st.sidebar.selectbox('Select Model', ['XGBoost', 'CatBoost', 'LightGBM', 'Ensemble'])
    
    try:
        if clf_name == 'Ensemble':
            st.info("Loading ensemble of all 3 models...")
            models = {
                'XGBoost': ModelLoader.load_model('XGBoost'),
                'CatBoost': ModelLoader.load_model('CatBoost'),
                'LightGBM': ModelLoader.load_model('LightGBM')
            }
            clf = None  # Ensemble handling in prediction
        else:
            clf = ModelLoader.load_model(clf_name)
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()
    
    if prediction_mode == "Single Customer":
        st.subheader("Enter Customer Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox('Gender', ('Male', 'Female'))
            senior_citizen = st.selectbox('Senior Citizen', ('Yes', 'No'))
            partner = st.selectbox('Partner', ('Yes', 'No'))
            dependents = st.selectbox('Dependents', ('Yes', 'No'))
            phone_service = st.selectbox('Phone Service', ('Yes', 'No', 'No phone service'))
            internet_service = st.selectbox('Internet Service Type', ('DSL', 'Fiber optic', 'No'))
            online_security = st.selectbox('Online Security', ('Yes', 'No', 'No internet service'))
            online_backup = st.selectbox('Online Backup', ('Yes', 'No', 'No internet service'))
        
        with col2:
            device_protection = st.selectbox('Device Protection', ('Yes', 'No', 'No internet service'))
            tech_support = st.selectbox('Tech Support', ('Yes', 'No', 'No internet service'))
            streaming_tv = st.selectbox('Streaming TV', ('Yes', 'No', 'No internet service'))
            streaming_movies = st.selectbox('Streaming Movies', ('Yes', 'No', 'No internet service'))
            contract = st.selectbox('Contract', ('Month-to-month', 'One year', 'Two year'))
            paperless_billing = st.selectbox('Paperless Billing', ('Yes', 'No'))
            payment_method = st.selectbox('Payment Method', 
                ('Bank transfer (automatic)', 'Credit card (automatic)', 'Mailed check', 'Electronic check'))
        
        col3, col4 = st.columns(2)
        
        with col3:
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
        
        with col4:
            total_charges = st.slider("Total Charges ($)", 18.0, 8700.0, 1200.0)
            multiple_lines = st.selectbox('Multiple Lines', ('Yes', 'No', 'No phone service'))
        
        if st.button('🔮 Predict Churn'):
            # Prepare data
            data = {
                'gender': [gender],
                'SeniorCitizen': [1 if senior_citizen == 'Yes' else 0],
                'Partner': [partner],
                'Dependents': [dependents],
                'tenure': [tenure],
                'PhoneService': [phone_service],
                'MultipleLines': [multiple_lines],
                'InternetService': [internet_service],
                'OnlineSecurity': [online_security],
                'OnlineBackup': [online_backup],
                'DeviceProtection': [device_protection],
                'TechSupport': [tech_support],
                'StreamingTV': [streaming_tv],
                'StreamingMovies': [streaming_movies],
                'Contract': [contract],
                'PaperlessBilling': [paperless_billing],
                'PaymentMethod': [payment_method],
                'MonthlyCharges': [monthly_charges],
                'TotalCharges': [total_charges]
            }
            
            input_df = pd.DataFrame(data)
            input_transformed = preprocessor.transform(input_df)
            
            # Make prediction
            if clf_name == 'Ensemble':
                predictions = []
                for name, model in models.items():
                    try:
                        pred = predict_proba(model, input_transformed)
                        predictions.append(pred[0])
                    except:
                        pass
                test_pred = np.mean(predictions)
            else:
                test_pred = predict_proba(clf, input_transformed)[0]
            
            # Display results
            st.markdown("---")
            st.subheader("📊 Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if test_pred > 0.5:
                    st.error(f"⚠️ CHURN PREDICTED")
                    st.metric("Churn Probability", f"{test_pred*100:.1f}%")
                else:
                    st.success(f"✅ NO CHURN")
                    st.metric("Retention Probability", f"{(1-test_pred)*100:.1f}%")
            
            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ['#2ecc71', '#e74c3c']
                sizes = [1-test_pred, test_pred]
                ax.pie(sizes, labels=['No Churn', 'Churn'], autopct='%1.1f%%', 
                       colors=colors, startangle=90)
                ax.set_title('Prediction Distribution')
                st.pyplot(fig)
            
            # Show input features
            st.subheader("Customer Profile")
            st.dataframe(input_df, use_container_width=True)
    
    elif prediction_mode == "Random Test Sample":
        if st.button('🎲 Get Random Test Sample'):
            random_sample = df_test.sample(n=1)
            X_test_sample = random_sample.drop("Churn", axis=1)
            y_test_sample = random_sample['Churn'].values[0]
            
            X_test_transformed = preprocessor.transform(X_test_sample)
            
            if clf_name == 'Ensemble':
                predictions = []
                for name, model in models.items():
                    try:
                        pred = predict_proba(model, X_test_transformed)
                        predictions.append(pred[0])
                    except:
                        pass
                test_pred = np.mean(predictions)
            else:
                test_pred = predict_proba(clf, X_test_transformed)[0]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Actual Churn Status", "✅ No Churn" if y_test_sample == 'No' else "⚠️ Churned")
                st.metric("Predicted Probability", f"{test_pred*100:.1f}%")
            
            with col2:
                if (test_pred > 0.5 and y_test_sample == 'Yes') or (test_pred <= 0.5 and y_test_sample == 'No'):
                    st.success("✅ Correct Prediction!")
                else:
                    st.error("❌ Incorrect Prediction")
            
            st.write("Customer Details:")
            st.dataframe(random_sample, use_container_width=True)

# PAGE: Model Performance
elif page_key == "performance":
    st.header("📈 Model Performance on Test Dataset")
    
    model_name = st.sidebar.selectbox('Select Model', ['XGBoost', 'CatBoost', 'LightGBM'])
    
    try:
        clf = ModelLoader.load_model(model_name)
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()
    
    # Get data
    X_test = df_test.drop("Churn", axis=1)
    y_test = (df_test['Churn'].values == 'Yes').astype(int)
    
    preprocessor = DataPreprocessor()
    X_train = df_train.drop("Churn", axis=1)
    preprocessor.fit(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # Make predictions
    y_pred_proba = predict_proba(clf, X_test_transformed)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Calculate metrics
    metrics = ModelEvaluator.get_all_metrics(y_test, y_pred, y_pred_proba)
    
    st.subheader("📊 Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.3f}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.3f}")
    with col4:
        st.metric("F1-Score", f"{metrics['f1']:.3f}")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    with col2:
        st.metric("MCC", f"{metrics['mcc']:.3f}")
    
    # Detailed report
    st.subheader("📋 Classification Report")
    st.text(ModelEvaluator.get_classification_report(y_test, y_pred))
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        fig = ModelEvaluator.plot_roc_curve(y_test, y_pred_proba)
        st.pyplot(fig)
    
    with col2:
        fig = ModelEvaluator.plot_confusion_matrix(y_test, y_pred)
        st.pyplot(fig)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = ModelEvaluator.plot_precision_recall_curve(y_test, y_pred_proba)
        st.pyplot(fig)
    
    with col2:
        fig = ModelEvaluator.plot_calibration_curve(y_test, y_pred_proba)
        st.pyplot(fig)

# PAGE: Model Explainability
elif page_key == "explainability":
    st.header("🔍 Model Explainability")
    
    model_name = st.sidebar.selectbox('Select Model', ['XGBoost', 'CatBoost', 'LightGBM'])
    
    try:
        clf = ModelLoader.load_model(model_name)
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()
    
    # Prepare data
    X_train = df_train.drop("Churn", axis=1)
    preprocessor = DataPreprocessor()
    preprocessor.fit(X_train)
    X_train_transformed = preprocessor.transform(X_train)
    
    # Create explainer
    explainer = ModelExplainer(clf, X_train_transformed, X_train.columns.tolist())
    
    st.subheader("📊 Feature Importance")
    fig = explainer.plot_feature_importance(top_n=15)
    if fig:
        st.pyplot(fig)
    
    st.subheader("🔄 Global Feature Attribution (SHAP Summary)")
    st.info("⏳ Generating SHAP summary plot... This may take a moment on first run.")
    try:
        fig = explainer.plot_shap_summary(X_train_transformed.head(50))
        if fig:
            st.pyplot(fig)
    except Exception as e:
        st.warning(f"Could not generate SHAP summary: {e}")
    
    st.subheader("🎯 Explain Individual Predictions")
    
    sample_idx = st.slider("Select test sample index:", 0, min(100, len(df_test)-1), 0)
    
    X_test = df_test.drop("Churn", axis=1)
    X_test_transformed = preprocessor.transform(X_test)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Customer Details:**")
        st.dataframe(X_test.iloc[[sample_idx]], use_container_width=True)
    
    with col2:
        y_pred_proba = predict_proba(clf, X_test_transformed[[sample_idx]])
        st.metric("Churn Probability", f"{y_pred_proba[0]*100:.1f}%")

# PAGE: Model Comparison
elif page_key == "comparison":
    st.header("🔄 Model Comparison")
    
    st.subheader("📊 Compare All Models")
    
    try:
        models = {
            'XGBoost': ModelLoader.load_model('XGBoost'),
            'CatBoost': ModelLoader.load_model('CatBoost'),
            'LightGBM': ModelLoader.load_model('LightGBM')
        }
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.stop()
    
    # Prepare data
    X_test = df_test.drop("Churn", axis=1)
    y_test = (df_test['Churn'].values == 'Yes').astype(int)
    
    preprocessor = DataPreprocessor()
    X_train = df_train.drop("Churn", axis=1)
    preprocessor.fit(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # Compare models
    from utils.ensemble_model import compare_model_predictions
    
    comparison_df, predictions_dict = compare_model_predictions(models, X_test_transformed, y_test)
    
    st.dataframe(comparison_df, use_container_width=True)
    
    # Visualize comparison
    st.subheader("📊 Metrics Comparison")
    
    metrics_to_plot = ['ROC-AUC', 'F1-Score', 'Accuracy']
    for metric in metrics_to_plot:
        st.bar_chart(comparison_df[metric], use_container_width=True)

# PAGE: Data Quality
elif page_key == "data_quality":
    st.header("📋 Data Quality Assessment")
    
    st.subheader("🔍 Training Data Quality")
    display_data_quality_report(df_train, target='Churn')
    
    st.divider()
    
    st.subheader("🔍 Test Data Quality")
    display_data_quality_report(df_test, target='Churn')

# PAGE: Advanced Analytics
elif page_key == "advanced":
    st.header("⚙️ Advanced Analytics")
    
    st.subheader("📊 Churn Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        churn_counts = df_churn['Churn'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#2ecc71', '#e74c3c']
        ax.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%', colors=colors)
        ax.set_title('Overall Churn Distribution')
        st.pyplot(fig)
    
    with col2:
        churn_by_contract = pd.crosstab(df_churn['Contract'], df_churn['Churn'], normalize='index') * 100
        st.bar_chart(churn_by_contract)
    
    st.subheader("📈 Customer Tenure vs Monthly Charges")
    fig, ax = plt.subplots(figsize=(10, 6))
    for churn_status in df_churn['Churn'].unique():
        data = df_churn[df_churn['Churn'] == churn_status]
        ax.scatter(data['tenure'], data['MonthlyCharges'], alpha=0.6, label=churn_status)
    ax.set_xlabel('Tenure (months)')
    ax.set_ylabel('Monthly Charges ($)')
    ax.set_title('Tenure vs Monthly Charges by Churn Status')
    ax.legend()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>🤖 Advanced ML Application | Telco Customer Churn Prediction</p>
        <p>Built with Streamlit, XGBoost, CatBoost, LightGBM, SHAP, and LIME</p>
    </div>
""", unsafe_allow_html=True)
