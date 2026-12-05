import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ==========================================
# 1. إعدادات الصفحة والتصميم العام
# ==========================================
st.set_page_config(
    page_title="AI & Tech Salary Tier Predictor",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Global AI & Tech Salaries: Analytics & High-Earner Predictor")
st.markdown("استكشف اتجاهات رواتب الذكاء الاصطناعي والتكنولوجيا عالميًا (2020–2025)، وتنبأ باحتمالية وصولك لشريحة الدخل المرتفع (**> $200,000/yr**) باستخدام **Logistic Regression**.")

# ==========================================
# 2. تحميل وتنظيف البيانات (Cached)
# ==========================================
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("global_ai_tech_salaries_2020_2025.csv")
    df_clean = df.drop(columns=["id", "currency"]).copy()
    df_clean["ai_adoption_level"] = df_clean["ai_adoption_level"].fillna("No AI / Unknown")
    df_clean["is_high_earner"] = (df_clean["total_compensation_usd"] > 200000).astype(int)
    return df_clean

df = load_and_clean_data()

# ==========================================
# 3. تدريب نموذج Logistic Regression (Cached)
# ==========================================
@st.cache_resource
def train_logistic_model(data):
    drop_cols = ["base_salary_usd", "annual_bonus_usd", "stock_grant_usd", "primary_skills", "total_compensation_usd", "is_high_earner"]
    X = data.drop(columns=drop_cols)
    y = data["is_high_earner"]

    ord_cols = ["experience_level", "education_level", "company_size", "ai_adoption_level"]
    ord_categories = [
        ["Entry (0-2 yrs)", "Mid (3-5 yrs)", "Senior (6-10 yrs)", "Lead (11-15 yrs)", "Executive (16+ yrs)"],
        ["High School", "Bachelor's", "Master's", "PhD"],
        ["Startup (1-50)", "Small (51-200)", "Medium (201-1000)", "Large (1001-10000)", "Enterprise (10000+)"],
        ["No AI / Unknown", "Experimenting", "Partial", "Significant", "AI-First"]
    ]
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    nom_cols = [c for c in X.columns if c not in num_cols + ord_cols]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("ord", OrdinalEncoder(categories=ord_categories), ord_cols),
        ("nom", OneHotEncoder(handle_unknown="ignore"), nom_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "cm": confusion_matrix(y_test, preds)
    }
    return pipe, metrics

model_pipe, model_metrics = train_logistic_model(df)

# ==========================================
# 4. الفلاتر الجانبية (Sidebar Filters)
# ==========================================
st.sidebar.header("🔍 Dashboard Filters")
selected_years = st.sidebar.multiselect(
    "Select Survey Years:",
    options=sorted(df["survey_year"].unique()),
    default=sorted(df["survey_year"].unique())
)
selected_work = st.sidebar.multiselect(
    "Work Setting:",
    options=df["work_setting"].unique(),
    default=df["work_setting"].unique()
)

filtered_df = df[(df["survey_year"].isin(selected_years)) & (df["work_setting"].isin(selected_work))]

# ==========================================
# 5. تقسيم التطبيق لـ 3 تبويبات احترافية (Tabs)
# ==========================================
tab1, tab2, tab3 = st.tabs(["🔮 High-Earner Predictor (ML)", "📊 Interactive Market Insights", "📈 Model Evaluation"])

# ------------------------------------------
# TAB 1: التنبؤ التفاعلي (Logistic Regression UI)
# ------------------------------------------
with tab1:
    st.subheader("🔮 Check Your Probability of Earning > $200,000 / Year")
    st.markdown("أدخل بياناتك أو مواصفات الوظيفة المستهدفة وسيقوم نموذج **Logistic Regression** بحساب احتمالية وصولك لشريحة الدخل المرتفع:")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            job_category = st.selectbox("Job Category", sorted(df["job_category"].unique()))
            # فلترة المسميات الوظيفية حسب التخصص المختار
            titles_for_cat = sorted(df[df["job_category"] == job_category]["job_title"].unique())
            job_title = st.selectbox("Job Title", titles_for_cat)
            experience_level = st.selectbox(
                "Experience Level",
                ["Entry (0-2 yrs)", "Mid (3-5 yrs)", "Senior (6-10 yrs)", "Lead (11-15 yrs)", "Executive (16+ yrs)"],
                index=2
            )
            education_level = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "PhD"], index=2)
            gender = st.selectbox("Gender", sorted(df["gender"].unique()))

        with col2:
            country = st.selectbox("Country", sorted(df["country"].unique()), index=sorted(df["country"].unique()).index("United States"))
            company_size = st.selectbox(
                "Company Size",
                ["Startup (1-50)", "Small (51-200)", "Medium (201-1000)", "Large (1001-10000)", "Enterprise (10000+)"],
                index=3
            )
            industry = st.selectbox("Industry", sorted(df["industry"].unique()))
            ai_adoption_level = st.selectbox(
                "AI Adoption Level",
                ["No AI / Unknown", "Experimenting", "Partial", "Significant", "AI-First"],
                index=4
            )
            employment_type = st.selectbox("Employment Type", sorted(df["employment_type"].unique()))

        with col3:
            work_setting = st.selectbox("Work Setting", ["Remote", "Hybrid", "On-site"])
            survey_year = st.slider("Target Year", min_value=2020, max_value=2025, value=2025)
            years_at_company = st.slider("Years at Company", min_value=0, max_value=15, value=2)
            job_satisfaction = st.slider("Expected Job Satisfaction (1.0 - 5.0)", min_value=1.0, max_value=5.0, value=4.0, step=0.1)

        submitted = st.form_submit_button("🚀 Predict Salary Tier", use_container_width=True)

    if submitted:
        continent = df[df["country"] == country]["continent"].iloc[0]
        input_data = pd.DataFrame([{
            "survey_year": survey_year,
            "job_title": job_title,
            "job_category": job_category,
            "experience_level": experience_level,
            "education_level": education_level,
            "country": country,
            "continent": continent,
            "company_size": company_size,
            "industry": industry,
            "employment_type": employment_type,
            "work_setting": work_setting,
            "job_satisfaction": job_satisfaction,
            "years_at_company": years_at_company,
            "ai_adoption_level": ai_adoption_level,
            "gender": gender
        }])

        prob_high = model_pipe.predict_proba(input_data)[0][1]
        pred_class = model_pipe.predict(input_data)[0]

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric("High-Earner Probability (> $200K)", f"{prob_high:.1%}")
            st.progress(float(prob_high))

        with res_col2:
            if pred_class == 1:
                st.success(f"🎉 **High-Earner Tier (> $200,000/yr):** بناءً على مواصفاتك ({experience_level} في {country})، لديك فرصة قوية جدًا بنسبة **{prob_high:.1%}** لتجاوز حاجز الـ $200K سنويًا.")
            else:
                st.info(f"📌 **Standard Tier (≤ $200,000/yr):** احتمالية تجاوز $200K حاليًا هي **{prob_high:.1%}**. جرب تغيير مستوى الخبرة، الدولة (مثل سويسرا أو أمريكا)، أو المؤهل العلمي لمشاهدة تأثيرها المباشر!")

# ------------------------------------------
# TAB 2: الرسومات التحليلية التفاعلية (Plotly)
# ------------------------------------------
with tab2:
    if filtered_df.empty:
        st.warning("يرجى اختيار سنة واحدة ونظام عمل واحد على الأقل من القائمة الجانبية.")
    else:
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Filtered Records", f"{len(filtered_df):,}")
        kpi2.metric("High Earners (> $200K)", f"{filtered_df['is_high_earner'].mean():.1%}")
        kpi3.metric("Remote Work Share", f"{(filtered_df['work_setting'] == 'Remote').mean():.1%}")
        kpi4.metric("Avg Job Satisfaction", f"{filtered_df['job_satisfaction'].mean():.2f} / 5.0")

        st.divider()
        c1, c2 = st.columns(2)

        with c1:
            # الرسمة 1: نسبة العمل عن بعد والهجين والمكتبي عبر السنوات
            work_share = pd.crosstab(filtered_df["survey_year"], filtered_df["work_setting"], normalize="index").reset_index()
            work_melted = work_share.melt(id_vars="survey_year", var_name="Work Setting", value_name="Share")
            work_melted["Share"] *= 100
            fig1 = px.bar(
                work_melted, x="survey_year", y="Share", color="Work Setting",
                title="Work Setting Shift Over Time (%)",
                labels={"survey_year": "Year", "Share": "Percentage (%)"}
            )
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            # الرسمة 2: أعلى 10 دول في نسبة الوظائف ذات الدخل المرتفع (> $200K)
            country_high = (
                filtered_df.groupby("country")["is_high_earner"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            fig2 = px.bar(
                country_high, x="is_high_earner", y="country", orientation="h",
                title="Top 10 Countries by High-Earner Share (% > $200K)",
                labels={"is_high_earner": "% Earning > $200K", "country": "Country"},
                color="is_high_earner", color_continuous_scale="Viridis"
            )
            fig2.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig2, use_container_width=True)

        # الرسمة 3: احتمالية الحصول على أسهم حسب حجم الشركة والخبرة
        filtered_df = filtered_df.copy()
        filtered_df["has_stock"] = (filtered_df["stock_grant_usd"] > 0) * 100
        stock_heat = filtered_df.pivot_table(index="company_size", columns="experience_level", values="has_stock", aggfunc="mean")
        fig3 = px.imshow(
            stock_heat, text_auto=".1f", color_continuous_scale="YlGnBu",
            title="Probability of Receiving Stock Grants (%) by Company Size & Experience",
            labels={"x": "Experience Level", "y": "Company Size", "color": "% With Stock"}
        )
        st.plotly_chart(fig3, use_container_width=True)

# ------------------------------------------
# TAB 3: تقييم نموذج Logistic Regression
# ------------------------------------------
with tab3:
    st.subheader("📈 Logistic Regression Model Performance (Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{model_metrics['accuracy']:.2%}")
    m2.metric("Precision", f"{model_metrics['precision']:.2%}")
    m3.metric("Recall", f"{model_metrics['recall']:.2%}")
    m4.metric("F1-Score", f"{model_metrics['f1']:.2%}")

    st.divider()
    cm_col, info_col = st.columns([1.2, 1])

    with cm_col:
        fig_cm, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            model_metrics["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Standard (≤ $200K)", "High Earner (> $200K)"],
            yticklabels=["Standard (≤ $200K)", "High Earner (> $200K)"],
            ax=ax
        )
        ax.set_xlabel("Predicted Tier")
        ax.set_ylabel("Actual Tier")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig_cm)

    with info_col:
        st.markdown("""
        ### كيف يعمل النموذج؟
        * **الخوارزمية:** `LogisticRegression` مع `StandardScaler` للأعمدة الرقمية، `OrdinalEncoder` للمستويات المرتبة، و `OneHotEncoder` للفئات الاسمية.
        * **منع تسرب البيانات (No Data Leakage):** تم حذف `base_salary_usd` و `annual_bonus_usd` و `stock_grant_usd` قبل التدريب بحيث يعتمد التوقع على مواصفات الوظيفة فقط.
        * **النتيجة:** يحقق النموذج دقة **91.58%** في التمييز بين الوظائف التي تتجاوز حاجز `$200,000` سنويًا والوظائف الأقل من ذلك.
        """)
