<div align="center">

# 🏦 Banka Kampanyası Tahmini

### XGBoost ile vadeli mevduat aboneliği tahmini

Veri madenciliği dersi kapsamında geliştirilen bu projede banka kampanyası verileri incelenir, sınıflandırma modelleri karşılaştırılır ve müşteri profili üzerinden tahmin alınabilen iki dilli bir web arayüzü sunulur.

<br>

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-ML-f7931e?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-ff4b4b?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

</div>

---

## 📌 Proje hakkında

Bu projede bir bankanın telefonla yürüttüğü pazarlama kampanyalarında müşterilerin vadeli mevduat açıp açmayacağı tahmin edilir.

Çalışmada veri keşfi, kategorik değişkenlerin dönüştürülmesi, sınıf dengesizliğinin incelenmesi ve sınıflandırma modellerinin değerlendirilmesi yapılmıştır. Ayrıca müşteri bilgileri seçilerek tahmin alınabilen Türkçe ve İngilizce bir web arayüzü hazırlanmıştır.

## 🖥️ Uygulama arayüzü

| Türkçe arayüz | English interface |
|---|---|
| ![Türkçe uygulama ekranı](images/app-tr.png) | ![English application screen](images/app-en.png) |

Arayüzde kullanıcı müşteri ve kampanya özelliklerini seçer. XGBoost modeli vadeli mevduat açma olasılığını ve tahmin sınıfını gösterir.

### Tahmin formu

| Türkçe tahmin formu | English prediction form |
|---|---|
| ![Türkçe müşteri tahmin formu](images/form-tr.png) | ![English customer prediction form](images/form-en.png) |

## 🎯 Projenin amaçları

- Banka pazarlama verisini incelemek ve temel özelliklerini anlamak
- Kategorik değişkenleri makine öğrenmesi modellerine uygun hâle getirmek
- Karar ağacı ve XGBoost modellerini aynı test kümesinde karşılaştırmak
- Azınlık sınıfı olan `yes` için precision, recall ve F1-score değerlerini değerlendirmek
- XGBoost tahminini etkileşimli bir arayüz üzerinden sunmak

## 📊 Veri seti

UCI Bank Marketing veri seti, bir Portekiz bankasının telefonla yürüttüğü doğrudan pazarlama kampanyalarıyla ilgilidir. Hedef değişken `y`, müşterinin vadeli mevduat açıp açmadığını gösterir.

- **Kayıt sayısı:** 41.188
- **Toplam sütun sayısı:** 21
- **Hedef sütunu:** `y`
- **Hedef sınıfları:** `yes` ve `no`
- **Eksik hücre sayısı:** 0

| Hedef sınıfı | Kayıt sayısı | Oran |
|---|---:|---:|
| `no` | 36.548 | %88,7 |
| `yes` | 4.640 | %11,3 |

Veri setindeki sınıflar dengesizdir. Bu nedenle model değerlendirmesinde accuracy tek başına yeterli görülmemiş, özellikle `yes` sınıfının precision, recall ve F1-score değerleri incelenmiştir.

**Veri kaynağı:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## 🧪 Yöntem

### 1. Veri keşfi

- Satır ve sütun sayısı kontrol edildi.
- Veri türleri incelendi.
- `unknown` değerleri ayrı kategori olarak korundu.
- Hedef sınıf dağılımı hesaplandı.

### 2. Özellik hazırlama

Metin biçimindeki kategorik değişkenler `OneHotEncoder` ile sayısal sütunlara dönüştürüldü. Eğitim ve test verileri hedef sınıf oranları korunarak ayrıldı.

| Küme | Kayıt sayısı |
|---|---:|
| Eğitim | 32.950 |
| Test | 8.238 |

`duration` değişkeni model girdilerinden çıkarıldı. Telefon görüşmesinin süresi görüşme tamamlandıktan sonra bilindiğinden, erken tahmin aşamasında kullanılamaz.

### 3. Modeller

- Karar Ağacı
- XGBoost

XGBoost modelinde sınıf dengesizliğini hesaba katmak için `scale_pos_weight` parametresi kullanıldı.

### 4. Değerlendirme ölçütleri

- **Accuracy** genel doğru tahmin oranını gösterir.
- **Precision**, modelin `yes` dediği müşteriler içindeki gerçek `yes` oranını gösterir.
- **Recall**, gerçek `yes` müşterilerinin ne kadarının bulunduğunu gösterir.
- **F1-score**, precision ve recall değerlerini birlikte özetler.
- **ROC-AUC** sınıfları ayırt etme gücünü değerlendirir.
- **PR-AUC** azınlık sınıfı için precision-recall başarımını özetler.

## 📈 Sonuçlar

Test kümesinde elde edilen sonuçlar aşağıdadır.

| Model | Accuracy | `yes` Precision | `yes` Recall | `yes` F1-score |
|---|---:|---:|---:|---:|
| Karar Ağacı | 0,82 | 0,35 | 0,67 | 0,46 |
| XGBoost | 0,84 | 0,38 | 0,66 | 0,48 |

XGBoost için ek ölçütler:

| Ölçüt | Sonuç |
|---|---:|
| ROC-AUC | 0,813 |
| PR-AUC | 0,486 |

XGBoost accuracy, precision ve F1-score bakımından karar ağacından daha yüksek sonuç verdi. Karar ağacının `yes` recall değeri 0,67 ile XGBoost’un 0,66 değerinden biraz yüksektir.

Veride `no` sınıfı çoğunlukta olduğu için yalnızca accuracy değerine bakmak yanıltıcı olabilir. Ağırlıklandırılmış XGBoost modelinin `yes` recall değeri, gerçek `yes` müşterilerinin yaklaşık %66’sını yakaladığını gösterir.

### XGBoost confusion matrix

Satırlar gerçek sınıfı, sütunlar modelin tahmin ettiği sınıfı gösterir.

| Gerçek / Tahmin | `no` | `yes` |
|---|---:|---:|
| `no` | 6.306 | 1.004 |
| `yes` | 315 | 613 |

## 🚀 Kurulum ve çalıştırma

Python 3.12 kullanılması önerilir.

### Depoyu klonla

```bash
git clone https://github.com/asel896/bank-marketing-xgboost.git
cd bank-marketing-xgboost
```

### Sanal ortam oluştur ve paketleri yükle

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Web arayüzünü çalıştır

```powershell
python -m streamlit run app.py
```

İlk çalıştırmada veri seti internetten indirilir ve model hazırlanır.

### Notebook’u aç

```powershell
jupyter notebook
```

`bank_marketing_xgboost.ipynb` dosyasını açıp hücreleri sırayla çalıştır.

## 🗂️ Proje yapısı

```text
bank-marketing-xgboost/
├── app.py
├── bank_marketing_xgboost.ipynb
├── requirements.txt
├── README.md
├── .gitignore
└── images/
    ├── app-tr.png
    ├── app-en.png
    ├── form-tr.png
    └── form-en.png
```

## ⚠️ Sınırlılıklar

- Sonuçlar tek bir eğitim-test ayrımına aittir.
- `yes` sınıfı daha az temsil edildiğinden accuracy tek başına model başarısını açıklamaz.
- Arayüzdeki olasılık eğitim amaçlı model çıktısıdır.
- Proje gerçek banka kararlarında kullanılmak üzere tasarlanmamıştır.
- Modelin bulduğu ilişkiler nedensellik göstermez.

## 📚 Kaynak

Moro, S., Rita, P., & Cortez, P. **Bank Marketing**. UCI Machine Learning Repository.  
https://doi.org/10.24432/C5K306