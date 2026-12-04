import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import hashlib

# ========================
# Constants
# ========================
# Internal monitoring threshold chosen by the project author (an ASSUMPTION, not a legal limit).
GENDER_SHARE_MONITOR_LEVEL = 0.05
METRICS_PATH = os.path.join('outputs', 'metrics', 'metrics.json')
SHAP_SUMMARY_PATH = os.path.join('outputs', 'figures', 'shap_summary.png')


DATA_PATH = os.path.join('data', 'raw', 'UCI_Credit_Card.csv')
XGB_PATH = os.path.join('models', 'xgb_baseline.joblib')
CALIBRATED_PATH = os.path.join('models', 'calibrated_model.joblib')


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@st.cache_data
def load_metrics() -> dict:
    """Read metrics.json and keep it only if its recorded file hashes match the files on disk.

    Returns {} (-> "Evaluation not available") if the file is missing, unreadable, or was
    produced by a different model/data file than the ones currently loaded.
    """
    try:
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
        recorded = metrics["calibration_val"]["provenance"]["file_sha256"]
        current = {"data": _sha256(DATA_PATH), "xgb_model": _sha256(XGB_PATH),
                   "calibrated_model": _sha256(CALIBRATED_PATH)}
        return metrics if recorded == current else {}
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return {}


METRICS = load_metrics()
CAL_M = METRICS.get("calibration_val", {})
THR_M = METRICS.get("threshold_val", {})
GENDER_M = METRICS.get("shap_gender", {})
DATA_M = METRICS.get("data", {})
TEST_M = METRICS.get("test_final", {})

# ========================
# 页面配置
# ========================
st.set_page_config(
    page_title="Credit Risk AI Audit", 
    layout="wide",
    page_icon="💳",
    initial_sidebar_state="expanded"
)

# ========================
# 自定义样式
# ========================
st.markdown("""
<style>
/* ----- App background ----- */
.stApp {
    background: #F6F7FB;
}

/* ----- Main container (card) ----- */
.main .block-container {
    background: #FFFFFF;
    padding: 2.2rem 2.2rem;
    border-radius: 18px;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.08);
    margin: 1.6rem auto;
    max-width: 1200px;
}

/* ----- Sidebar ----- */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid rgba(15, 23, 42, 0.08);
}

[data-testid="stSidebar"] * {
    color: #0F172A;
}

/* ----- Typography ----- */
h1, h2, h3, h4, h5, h6 {
    color: #0F172A;
}
p, li, label, .stMarkdown {
    color: #334155;
}

/* ----- Input widgets ----- */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] > div,
.stSlider > div {
    border-radius: 12px !important;
}

/* ----- Expander ----- */
details {
    border-radius: 14px;
    border: 1px solid rgba(15, 23, 42, 0.08);
    background: #FFFFFF;
}
details summary {
    padding: 0.6rem 0.8rem;
}

/* ----- Buttons ----- */
.stButton button {
    border-radius: 12px;
    border: 1px solid rgba(37, 99, 235, 0.1);
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    font-weight: 600;
    transition: all 0.3s ease;
}
.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.3);
}
</style>
""", unsafe_allow_html=True)


# ========================
# 加载模型和数据
# ========================
@st.cache_resource
def load_model_and_data():
    """加载训练好的模型和特征列名"""
    try:
        model_path = os.path.join('models', 'xgb_baseline.joblib')
        data_path = os.path.join('data', 'raw', 'UCI_Credit_Card.csv')
        
        model = joblib.load(model_path)
        df_sample = pd.read_csv(data_path, nrows=1)
        
        # 删除非特征列
        columns_to_drop = ['ID', 'default.payment.next.month']
        df_sample = df_sample.drop(
            columns=[col for col in columns_to_drop if col in df_sample.columns]
        )
        
        return model, df_sample.columns
    except FileNotFoundError as e:
        st.error(f"❌ Error loading model or data: {e}")
        st.stop()
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
        st.stop()

pipeline, feature_columns = load_model_and_data()

if not CAL_M:
    st.warning("⚠️ **Evaluation not available**: `outputs/metrics/metrics.json` is missing or does not "
               "match the current model/data files. Run training first: `python main.py`, then "
               "`python -m src.threshold_selection` and `python -m src.explainability`. "
               "The app never generates or reuses old numbers.")

# ========================
# 侧边栏输入
# ========================
st.sidebar.image("https://img.icons8.com/color/96/000000/bank-building.png", width=80)
st.sidebar.title("🏦 Customer Input")

def user_input_features():
    """收集用户输入的特征"""
    with st.sidebar.expander("💰 Financial Info", expanded=True):
        limit_bal = st.slider(
            "Credit Limit", 
            min_value=10000, 
            max_value=1000000, 
            value=50000, 
            step=10000,
            help="Maximum credit limit"
        )
        bill_amt1 = st.number_input("Last Bill Amount", value=5000, step=100)
        pay_amt1 = st.number_input("Last Payment", value=1000, step=100)
    
    with st.sidebar.expander("👤 Personal Info", expanded=True):
        age = st.slider("Age", min_value=20, max_value=80, value=30)
        sex = st.selectbox("Gender", ["Male", "Female"])
        education = st.selectbox(
            "Education", 
            ["Graduate School", "University", "High School", "Others"]
        )
        marriage = st.selectbox(
            "Marital Status", 
            ["Married", "Single", "Others"]
        )
    
    with st.sidebar.expander("📊 Payment History", expanded=True):
        pay_0 = st.slider(
            "Last Month Repayment", 
            min_value=-2, 
            max_value=8, 
            value=0,
            help="-1=Pay Duly, 1=Delay 1 month, 2=Delay 2 months..."
        )
        st.caption("💡 Tip: Lower is better (-1 = on-time payment)")
    
    # 数据映射
    sex_val = 1 if sex == "Male" else 2
    edu_map = {"Graduate School": 1, "University": 2, "High School": 3, "Others": 4}
    mar_map = {"Married": 1, "Single": 2, "Others": 3}
    
    # 构建特征字典
    data = {
        'LIMIT_BAL': limit_bal, 
        'SEX': sex_val, 
        'EDUCATION': edu_map[education], 
        'MARRIAGE': mar_map[marriage],
        'AGE': age, 
        'PAY_0': pay_0,
        'PAY_2': 0, 'PAY_3': 0, 'PAY_4': 0, 'PAY_5': 0, 'PAY_6': 0,
        'BILL_AMT1': bill_amt1, 'BILL_AMT2': bill_amt1, 'BILL_AMT3': bill_amt1,
        'BILL_AMT4': bill_amt1, 'BILL_AMT5': bill_amt1, 'BILL_AMT6': bill_amt1,
        'PAY_AMT1': pay_amt1, 'PAY_AMT2': pay_amt1, 'PAY_AMT3': pay_amt1,
        'PAY_AMT4': pay_amt1, 'PAY_AMT5': pay_amt1, 'PAY_AMT6': pay_amt1
    }
    
    # 确保特征顺序与训练时一致
    features = pd.DataFrame(data, index=[0])
    features = features.reindex(columns=feature_columns, fill_value=0)
    return features

input_df = user_input_features()

# ========================
# 主页面标题
# ========================
st.title("💳 Credit Risk AI Auditor")
st.markdown("""
<p style='font-size: 1.2rem; color: #64748b;'>
Explainable credit-risk scoring demo (independent portfolio project)
</p>
<p>
This dashboard combines <strong>XGBoost</strong> prediction with <strong>SHAP</strong> 
explanations of an XGBoost model (the explanation is for the uncalibrated model score). Trained on public 2005 Taiwan credit-card data; not production, not real
customer data, not a compliance tool.
</p>
""", unsafe_allow_html=True)

# ========================
# 模型预测
# ========================
calibrated = joblib.load(CALIBRATED_PATH)
prediction_proba = calibrated.predict_proba(input_df)[0][1]
# Flag threshold comes from the validation-selected, illustrative-cost analysis; none until it has been run.
cutoff = THR_M.get("base", {}).get("validation_chosen_t") if THR_M else None
prediction = int(prediction_proba >= cutoff) if cutoff is not None else None

# ========================
# 预测结果展示
# ========================
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("🎯 Risk Assessment")
    
    # 风险分类
    if prediction is None:
        st.info("No threshold selected yet (run `python -m src.threshold_selection`). Showing the score only.")
    elif prediction == 1:
        st.error(f"🚨 **Score ≥ {cutoff:.2f}** (flagged; threshold from illustrative-cost validation analysis)")
    else:
        st.success(f"✅ **Score < {cutoff:.2f}** (not flagged)")
    
    # 违约概率显示
    base_rate = DATA_M.get("default_rate_train")
    st.metric(
        label=f"Default probability ({CAL_M.get('chosen', 'n/a')} calibrated)" if CAL_M else "Model score",
        value=f"{prediction_proba:.1%}",
        delta=(f"{prediction_proba - base_rate:.1%} vs training default rate"
               if base_rate is not None else None),
        delta_color="inverse"
    )
    st.caption("Calibrated on training data by cross-fitting; calibration quality is measured on a "
               "separate validation set. The threshold uses ILLUSTRATIVE costs, not real costs. "
               "Past-months history is simplified in this demo (PAY_2–PAY_6 = 0; bill/payment copied to all months).")
    
    # 进度条
    st.progress(float(prediction_proba))
    
    # 改进建议
    if prediction == 1:
        st.markdown("""
        **📋 Generic suggestions (not model-derived):**
        - Maintain on-time payments for 6+ months
        - Reduce credit utilization below 30%
        - Reapply after demonstrated improvement
        """)

with col2:
    st.subheader("🔍 Why This Decision?")
    
    with st.spinner('⏳ Calculating SHAP explanations...'):
        try:
            # 获取预处理器和模型
            preprocessor = pipeline.named_steps['preprocessor']
            model = pipeline.named_steps['classifier']
            
            # 转换输入数据
            input_transformed = preprocessor.transform(input_df)
            
            # 获取特征名称
            try:
                num_features = preprocessor.transformers_[0][2]
                cat_features = preprocessor.transformers_[1][1]['onehot'].get_feature_names_out(
                    preprocessor.transformers_[1][2]
                )
                feature_names = list(num_features) + list(cat_features)
            except (IndexError, KeyError, AttributeError) as e:
                # 如果无法获取特征名，使用默认名称
                feature_names = [f"Feature_{i}" for i in range(input_transformed.shape[1])]
                st.warning(f"⚠️ Using default feature names: {str(e)}")
            
            # 计算SHAP值
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_transformed)
            
            # Show the customer's RAW inputs next to each feature (not standardised values).
            # Numeric columns come first in the transformed matrix; one-hot columns are 0/1.
            raw_values = np.asarray(
                input_transformed.toarray() if hasattr(input_transformed, "toarray")
                else input_transformed, dtype=float)[0].copy()
            for i, col in enumerate(preprocessor.transformers_[0][2]):
                raw_values[i] = input_df[col].iloc[0]

            # 绘制Waterfall图
            fig, ax = plt.subplots(figsize=(8, 6))
            exp = shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=raw_values,
                feature_names=feature_names
            )
            shap.waterfall_plot(exp, show=False)
            st.pyplot(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error calculating SHAP values: {str(e)}")
            st.info("Please check model pipeline configuration.")
    
    st.caption("📊 Each bar shows how much a feature pushes the prediction up (red) or down (blue)")

# ========================
# 公平性检查
# ========================
st.markdown("---")
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("⚖️ Fairness monitoring (descriptive)")
    st.markdown(
        "Gender is an input feature of this model. The metric shown is gender's share of "
        "total mean |SHAP| attribution on a sample of validation customers. It is a monitoring "
        "metric only: it does not show the absence of bias and is not a compliance conclusion."
    )
    if input_df['SEX'].values[0] == 2 and prediction_proba > 0.6:
        st.warning("⚠️ Female applicant with a high score: review the explanation above "
                   "and the monitoring metric before relying on this score.")

with col2:
    share = GENDER_M.get("share_of_mean_abs_shap")
    if share is not None:
        st.metric(
            "Gender share of mean |SHAP|",
            f"{share:.2%}",
            delta=f"{share - GENDER_SHARE_MONITOR_LEVEL:.2%} vs {GENDER_SHARE_MONITOR_LEVEL:.0%} internal level",
            delta_color="off",
        )
        st.caption(f"n={GENDER_M.get('n_samples')} validation samples, seed={GENDER_M.get('seed')}. "
                   "Internal monitoring level is an assumption, not a legal threshold.")
    else:
        st.info("Run `python -m src.explainability` to compute this metric.")

# ========================
# 全局特征重要性
# ========================
st.markdown("---")
st.subheader("🧪 Model evaluation (read from metrics.json)")
if not CAL_M:
    st.info("Evaluation not available.")
else:
    v = CAL_M["scores"][CAL_M["chosen"]]
    st.caption(f"Model: {METRICS['baselines_val']['selected_model']} + {CAL_M['chosen']} calibration. "
               "Validation = used to choose model, calibration and threshold.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Validation ROC-AUC", f"{v['roc_auc']:.3f}")
    c2.metric("Validation Brier", f"{v['brier']:.4f}")
    if TEST_M:
        t = TEST_M["scores"]
        ci = TEST_M["scores_ci95_bootstrap"]["roc_auc"]
        c3.metric("Test ROC-AUC (one-time)", f"{t['roc_auc']:.3f}", help=f"95% bootstrap interval {ci[0]:.3f} to {ci[1]:.3f}")
        b = TEST_M["scenarios"]["base"]
        st.caption(f"Final holdout (n={TEST_M['n_test']}, evaluated once, clean holdout: {TEST_M['clean_holdout']}). "
                   f"At the locked threshold {b['validation_chosen_t']:.2f}: flagged share "
                   f"{b['at_validation_chosen']['flagged_share']:.1%}, recall {b['at_validation_chosen']['recall']:.1%}, "
                   f"precision {b['at_validation_chosen']['precision']:.1%}. Mean cost per account "
                   f"{b['at_validation_chosen']['cost_per_account']:.3f} (C_FP={b['c_fp']}, C_FN={b['c_fn']}: "
                   "ILLUSTRATIVE units, not real costs).")
    else:
        c3.metric("Test ROC-AUC", "not evaluated")

st.markdown("---")
st.subheader("📊 Global Feature Importance")

if os.path.exists(SHAP_SUMMARY_PATH):
    st.image(SHAP_SUMMARY_PATH, use_container_width=True)
    n_shap = GENDER_M.get("n_samples")
    st.caption(f"Based on {n_shap} validation-set customers." if n_shap else "SHAP sample size not recorded.")
else:
    st.info("💡 Run `python -m src.explainability` first to generate global importance plots")

# ========================
# Footer
# ========================
sc = CAL_M.get("scores", {}).get(CAL_M.get("chosen", ""), {})
auc_txt = f"{sc['roc_auc']:.3f}" if sc else "n/a"
brier_txt = f"{sc['brier']:.4f}" if sc else "n/a"
trained = CAL_M.get("provenance", {}).get("run_at_utc", "n/a")
n_val = DATA_M.get("n_val", "n/a")
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: #666;'>
    <p>Independent portfolio project on public data. Not production; not a compliance or credit-decision tool.</p>
    <p>Run: {trained} UTC | Validation ROC-AUC: {auc_txt} | Brier: {brier_txt} (validation n={n_val}; test set locked; from metrics.json)</p>
</div>
""", unsafe_allow_html=True)
