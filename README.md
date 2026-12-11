
# Late Delivery Risk Prediction in Supply Chains (LDRP)

* **Student Name & Surname:** [Rumeysa Aydın]
* **Student Number:** [0515240007]
* **Live App Link:** [(https://ldrprediction.streamlit.app/)]
* **GitHub Repository:** https://github.com/rumeysa478/LDRP


## Özellikler

* **1. Data Overview:** Veri seti boyutu, sütun tipleri, özet istatistikler ve hedef sınıf (`0` / `1`) dağılımı.
* **2. Visualization:** Satış, sipariş başına kâr ve planlanan teslimat süresi için dağılım, saçılım ve kutu grafikleri.
* **3. Preprocessing:** Eksik değer analizi, `SimpleImputer` (medyan / en sık değer), `OneHotEncoder(handle_unknown="ignore")` ve korelasyon ısı haritası.
* **4. Feature Importance:** Random Forest özellik önem skorları (hem tekil özellik bazında hem de one-hot sonrası ilk 20 değişken).
* **5. Classification Model:** %80 eğitim / %20 test (`stratify=y`) bölünmesiyle `RandomForestClassifier` (`n_estimators=150`, `max_depth=18`, `class_weight="balanced"`), accuracy, hata oranı, confusion matrix ve classification report.
* **6. Prediction:** Kullanıcı girdilerine göre gecikme riski sınıfı ve olasılık tahmini[cite: 1].

## Proje Yapısı

```text
LDRP/
├── app.py
├── prepare_dataset.py
├── requirements.txt
├── README.md
└── data/
    └── DataCoSupplyChain_clean.csv

```

## Veri Hazırlama ve Çalıştırma

1. **Veri setini oluşturma (`prepare_dataset.py`):**
`data/DataCoSupplyChainDataset.csv` dosyasından 20.000 satırlık örnekleme alarak `data/DataCoSupplyChain_clean.csv` üretir (`Late_delivery_risk` hedef sütunu ve 18 özellik).


```bash
python prepare_dataset.py

```


2. **Uygulamayı başlatma (`app.py`):**
`app.py`, `data/DataCoSupplyChain_clean.csv` dosyasını okur ve 16 tahmin değişkeniyle (8 kategorik + 8 sayısal) modeli eğitir.


```bash
python -m streamlit run app.py

```



## Kullanılan Kütüphaneler

* `streamlit`, `pandas`, `numpy`
* `matplotlib`, `seaborn`
* `scikit-learn`

