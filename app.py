import zipfile
from io import BytesIO
import urllib.request

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide",
)

TEXT = {
    "tr": {
        "language": "Dil / Language",
        "title": "Banka Kampanyası Tahmini",
        "intro": (
            "Müşteri bilgilerini seçerek banka kampanyasında vadeli mevduat "
            "açma olasılığını tahmin et."
        ),
        "loading": "Veri yükleniyor ve model hazırlanıyor...",
        "ready": "Model hazır.",
        "customer_count": "Veri kümesindeki müşteri sayısı",
        "yes_rate": "Vadeli mevduat açanların oranı",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "form_title": "Bir müşteri için tahmin",
        "form_help": (
            "Alanları doldurup tahmin düğmesine bas. Bu eğitim amaçlı bir "
            "modeldir, gerçek banka kararı için kullanılmamalıdır."
        ),
        "customer_info": "Müşteri ve iletişim bilgileri",
        "economic_info": "Sayısal müşteri, kampanya ve ekonomi bilgileri",
        "button": "Vadeli mevduat olasılığını tahmin et",
        "result": "Tahmin sonucu",
        "probability": "Vadeli mevduat açma olasılığı",
        "yes_result": "Model bu müşteri için “evet” tahmini yaptı.",
        "no_result": "Model bu müşteri için “hayır” tahmini yaptı.",
        "feature_names": {
            "age": "Yaş",
            "job": "Meslek",
            "marital": "Medeni durum",
            "education": "Eğitim düzeyi",
            "default": "Ödenmemiş kredi durumu",
            "housing": "Konut kredisi",
            "loan": "Kişisel kredi",
            "contact": "İletişim türü",
            "month": "Kampanya ayı",
            "day_of_week": "Haftanın günü",
            "campaign": "Bu kampanyadaki arama sayısı",
            "pdays": "Önceki kampanyadan beri geçen gün",
            "previous": "Önceki kampanyadaki arama sayısı",
            "poutcome": "Önceki kampanya sonucu",
            "emp.var.rate": "İstihdam değişim oranı",
            "cons.price.idx": "Tüketici fiyat endeksi",
            "cons.conf.idx": "Tüketici güven endeksi",
            "euribor3m": "3 aylık Euribor faiz oranı",
            "nr.employed": "Çalışan sayısı göstergesi",
        },
        "categories": {
            "job": {
                "admin.": "İdari çalışan",
                "blue-collar": "Mavi yaka",
                "entrepreneur": "Girişimci",
                "housemaid": "Ev işlerinde çalışan",
                "management": "Yönetici",
                "retired": "Emekli",
                "self-employed": "Serbest çalışan",
                "services": "Hizmet sektörü çalışanı",
                "student": "Öğrenci",
                "technician": "Teknisyen",
                "unemployed": "İşsiz",
                "unknown": "Bilinmiyor",
            },
            "marital": {
                "divorced": "Boşanmış",
                "married": "Evli",
                "single": "Bekâr",
                "unknown": "Bilinmiyor",
            },
            "education": {
                "basic.4y": "Temel eğitim, 4 yıl",
                "basic.6y": "Temel eğitim, 6 yıl",
                "basic.9y": "Temel eğitim, 9 yıl",
                "high.school": "Lise",
                "illiterate": "Okuryazar değil",
                "professional.course": "Mesleki eğitim",
                "university.degree": "Üniversite",
                "unknown": "Bilinmiyor",
            },
            "default": {
                "no": "Hayır",
                "yes": "Evet",
                "unknown": "Bilinmiyor",
            },
            "housing": {
                "no": "Hayır",
                "yes": "Evet",
                "unknown": "Bilinmiyor",
            },
            "loan": {
                "no": "Hayır",
                "yes": "Evet",
                "unknown": "Bilinmiyor",
            },
            "contact": {
                "cellular": "Cep telefonu",
                "telephone": "Sabit telefon",
            },
            "month": {
                "jan": "Ocak", "feb": "Şubat", "mar": "Mart",
                "apr": "Nisan", "may": "Mayıs", "jun": "Haziran",
                "jul": "Temmuz", "aug": "Ağustos", "sep": "Eylül",
                "oct": "Ekim", "nov": "Kasım", "dec": "Aralık",
            },
            "day_of_week": {
                "mon": "Pazartesi",
                "tue": "Salı",
                "wed": "Çarşamba",
                "thu": "Perşembe",
                "fri": "Cuma",
            },
            "poutcome": {
                "failure": "Başarısız",
                "nonexistent": "Önceki kampanya yok",
                "success": "Başarılı",
            },
        },
    },
    "en": {
        "language": "Language / Dil",
        "title": "Bank Marketing Prediction",
        "intro": (
            "Select customer details to estimate the likelihood of opening "
            "a term deposit during a bank campaign."
        ),
        "loading": "Loading data and preparing the model...",
        "ready": "Model is ready.",
        "customer_count": "Customers in the dataset",
        "yes_rate": "Customers who opened a term deposit",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "form_title": "Prediction for one customer",
        "form_help": (
            "Complete the fields and submit. This model is for educational "
            "purposes and should not be used for real banking decisions."
        ),
        "customer_info": "Customer and contact information",
        "economic_info": "Numeric customer, campaign, and economic information",
        "button": "Predict term deposit probability",
        "result": "Prediction result",
        "probability": "Probability of opening a term deposit",
        "yes_result": "The model predicted “yes” for this customer.",
        "no_result": "The model predicted “no” for this customer.",
        "feature_names": {
            "age": "Age",
            "job": "Job",
            "marital": "Marital status",
            "education": "Education level",
            "default": "Credit in default",
            "housing": "Housing loan",
            "loan": "Personal loan",
            "contact": "Contact type",
            "month": "Campaign month",
            "day_of_week": "Day of the week",
            "campaign": "Contacts in this campaign",
            "pdays": "Days since previous campaign contact",
            "previous": "Contacts in previous campaigns",
            "poutcome": "Previous campaign outcome",
            "emp.var.rate": "Employment variation rate",
            "cons.price.idx": "Consumer price index",
            "cons.conf.idx": "Consumer confidence index",
            "euribor3m": "3-month Euribor rate",
            "nr.employed": "Number of employees indicator",
        },
    },
}


@st.cache_data
def load_data():
    url = (
        "https://archive.ics.uci.edu/ml/"
        "machine-learning-databases/00222/bank-additional.zip"
    )

    with urllib.request.urlopen(url) as response:
        zip_bytes = response.read()

    with zipfile.ZipFile(BytesIO(zip_bytes)) as archive:
        file_name = "bank-additional/bank-additional-full.csv"
        with archive.open(file_name) as csv_file:
            return pd.read_csv(csv_file, sep=";")


@st.cache_resource
def train_model(data):
    # duration is excluded because it is only known after the call.
    X = data.drop(columns=["y", "duration"])
    y = data["y"].map({"no": 0, "yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    categorical_columns = X_train.select_dtypes(
        include=["str", "object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            )
        ],
        remainder="passthrough",
    )

    positive_class_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=positive_class_weight,
        eval_metric="logloss",
        random_state=42,
    )

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    model.fit(X_train_ready, y_train)

    probabilities = model.predict_proba(X_test_ready)[:, 1]

    return X, preprocessor, model, y_test, probabilities


header, language_box = st.columns([5, 1])

with language_box:
    language_choice = st.selectbox(
        "Dil / Language",
        ["Türkçe", "English"],
        label_visibility="visible",
    )

language = "tr" if language_choice == "Türkçe" else "en"
text = TEXT[language]

with header:
    st.title(f"🏦 {text['title']}")

st.write(text["intro"])

with st.spinner(text["loading"]):
    df = load_data()
    X, preprocessor, model, y_test, probabilities = train_model(df)

st.success(text["ready"])

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric(text["customer_count"], f"{len(df):,}")
metric2.metric(text["yes_rate"], f"{(df['y'] == 'yes').mean():.1%}")
metric3.metric(text["roc_auc"], f"{roc_auc_score(y_test, probabilities):.3f}")
metric4.metric(
    text["pr_auc"],
    f"{average_precision_score(y_test, probabilities):.3f}",
)

st.divider()
st.subheader(text["form_title"])
st.caption(text["form_help"])

categorical_columns = X.select_dtypes(
    include=["str", "object"]
).columns.tolist()
numeric_columns = X.select_dtypes(
    exclude=["str", "object"]
).columns.tolist()

with st.form("customer_form"):
    values = {}

    st.markdown(f"**{text['customer_info']}**")
    category_columns = st.columns(3)

    for index, column in enumerate(categorical_columns):
        options = sorted(X[column].dropna().unique().tolist())
        category_translations = text.get("categories", {}).get(column, {})

        with category_columns[index % 3]:
            values[column] = st.selectbox(
                text["feature_names"].get(column, column),
                options=options,
                format_func=lambda value, mapping=category_translations: (
                    mapping.get(value, value)
                ),
                key=f"category_{column}",
            )

    st.markdown(f"**{text['economic_info']}**")
    number_columns = st.columns(3)

    for index, column in enumerate(numeric_columns):
        minimum = X[column].min().item()
        maximum = X[column].max().item()
        median = X[column].median().item()

        with number_columns[index % 3]:
            label = text["feature_names"].get(column, column)

            if pd.api.types.is_integer_dtype(X[column]):
                values[column] = st.number_input(
                    label,
                    min_value=int(minimum),
                    max_value=int(maximum),
                    value=int(median),
                    step=1,
                    key=f"number_{column}",
                )
            else:
                values[column] = st.number_input(
                    label,
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(median),
                    key=f"number_{column}",
                )

    submitted = st.form_submit_button(text["button"])

if submitted:
    customer = pd.DataFrame([values], columns=X.columns)
    customer_ready = preprocessor.transform(customer)
    probability = model.predict_proba(customer_ready)[0, 1]

    st.subheader(text["result"])
    st.metric(text["probability"], f"{probability:.1%}")
    st.progress(float(probability))

    if probability >= 0.5:
        st.success(text["yes_result"])
    else:
        st.info(text["no_result"])