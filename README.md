# OruntuTanima

*Yorumlanabilir makine öğrenmesi ile klinik diyabet risk değerlendirmesi*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://harsh782patel-clinical-diabete-diabetes-streamlit-appapp-d8l0bl.streamlit.app/)

![Diyabet tahmini görselleştirmesi](reports/shap_summary.png)  
*SHAP değerleriyle model yorumlanabilirliği örneği*

## Genel bakış

Bu proje, Pima Indians Diyabet veri setindeki klinik ölçümlerle diyabet riskini tahmin eden bir makine öğrenmesi sistemidir. Yalnızca tahmin değil; her tahmin için açıklamalar sunarak tıbbi karar desteğine odaklanır.

**Canlı örnek uygulama**: [Clinical Diabetes Risk Assessment App](https://harsh782patel-clinical-diabete-diabetes-streamlit-appapp-d8l0bl.streamlit.app/)

**Öne çıkanlar**:
- **Klinik web uygulaması**: Risk değerlendirmesi için etkileşimli Streamlit paneli (yerelde Türkçe arayüz)
- **Yorumlanabilir yapay zekâ**: Tahmin açıklamaları için SHAP
- **Klinik öneriler**: Risk düzeyine göre kişiselleştirilmiş yönlendirme
- **VKİ hesaplayıcı**: Vücut kitle indeksi hesaplama
- **Dağıtıma hazır boru hattı**: Ham veriden tahmine uçtan uca işleme

**Uygulama ekran görüntüsü**:

![Streamlit uygulaması](app-screenshot.png)  
*Diyabet risk değerlendirmesi için etkileşimli panel*

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff)](#)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](#)
[![Matplotlib](https://custom-icon-badges.demolab.com/badge/Matplotlib-71D291?logo=matplotlib&logoColor=fff)](#)
[![NumPy](https://img.shields.io/badge/NumPy-4DABCF?logo=numpy&logoColor=fff)](#)
[![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=fff)](#)
[![Scikit-learn](https://img.shields.io/badge/-scikit--learn-%23F7931E?logo=scikit-learn&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Özellikler

### Klinik web uygulaması
- **Etkileşimli panel**: Klinik veri girişi için kullanıcı dostu arayüz
- **Risk görselleştirmesi**: Renk kodlu risk ölçeği
- **VKİ hesaplama**: Dahili vücut kitle indeksi aracı
- **Tanımlar**: Tıbbi parametrelerin açıklamaları
- **Kişiselleştirilmiş öneriler**: Risk seviyesine göre yönlendirme
- **Bulut / yerel**: Tarayıcıdan erişim

### Makine öğrenmesi
- **Klinik özellik mühendisliği**: Örneğin Glukoz–VKİ etkileşimi
- **Yorumlanabilir yapay zekâ**: SHAP ile açıklamalar
- **Eşik optimizasyonu**: Tıbbi bağlam için duyarlılık / kesinlik dengesi
- **Uçtan uca boru hattı**: Ön işlemeden tahmine
- **Model karşılaştırması**: Random Forest, XGBoost, topluluk yöntemleri
- **Değerlendirme**: ROC, kesinlik–duyarlılık eğrileri, özellik önemleri
- **Olasılık kalibrasyonu**: Brier skoru, güvenilirlik eğrileri (`src/probability_calibration.py`, `src/run_calibration_study.py`)

## Kurulum

1. Depoyu klonlayın:
```bash
git clone https://github.com/beyzayilmaz1/OruntuTanima.git
cd OruntuTanima
```
> **Not**: Veri setinde biyolojik olarak anlamsız sıfırlar (ör. Glukoz=0) bulunur. Ön işlemede bunlar eksik değer olarak ele alınır.

2. Bağımlılıkları yükleyin:
```bash
pip install -r diabetes-streamlit-app/requirements.txt
```
Geliştirme ve eğitim için ek olarak: `pytest`, `xgboost`, `seaborn` (isteğe bağlı).

## Kullanım

### Yerel Streamlit (Türkçe arayüz)
Önce model dosyalarını oluşturun (yoksa):
```bash
python diabetes-streamlit-app/build_model.py
```
Ardından uygulamayı başlatın:
```bash
cd diabetes-streamlit-app
streamlit run app.py
```

### Tam analiz
EDA, modelleme ve değerlendirme için Jupyter defteri:
```bash
jupyter notebook notebooks/diabetes-prediction.ipynb
```

### Tahmin (Python)
```python
from src.predict import DiabetesPredictor

predictor = DiabetesPredictor("models/diabetes_random_forest.pkl")
patient = {
    "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
    "SkinThickness": 20, "Insulin": 100, "BMI": 26.2,
    "DiabetesPedigreeFunction": 0.5, "Age": 35,
}
risk = predictor.predict(patient)
print(f"Diyabet olasılığı: {risk:.1%}")
```

### Model eğitimi
```bash
python src/train.py --model random_forest --output models/
python src/train.py --model logistic_regression --output models/
python src/train.py --model random_forest --calibrate isotonic --output models/
```

### Kalibrasyon karşılaştırması
```bash
python -m src.run_calibration_study
```

## Önemli sonuçlar (özet)

| Model     | ROC-AUC | Doğruluk | Kesinlik | Duyarlılık | F1   |
|-----------|---------|----------|----------|------------|------|
| **XGBoost** | 0,85  | 0,79     | 0,76     | 0,78       | 0,77 |
| Random Forest | 0,83 | 0,79  | 0,74     | 0,75       | 0,75 |

Eşik optimizasyonu ve grafikler için `reports/` klasörüne bakın.

## Katkı

1. Depoyu çatallayın (fork)
2. Özellik dalı oluşturun (`git checkout -b feature/YeniOzellik`)
3. Değişiklikleri işleyin (`git commit -m 'Açıklama'`)
4. Dalı gönderin (`git push origin feature/YeniOzellik`)
5. Pull Request açın

## Lisans
MIT Lisansı. Ayrıntılar için `LICENSE` dosyasına bakın.
