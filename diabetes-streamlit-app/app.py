import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Klinik Diyabet Risk Değerlendirmesi",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pipeline_path = os.path.join(current_dir, "clinical_diabetes_pipeline.pkl")
    features_path = os.path.join(current_dir, "feature_names.pkl")

    if not os.path.exists(pipeline_path):
        st.error(f"Model dosyası bulunamadı: {pipeline_path}")
    if not os.path.exists(features_path):
        st.error(f"Özellik adları dosyası bulunamadı: {features_path}")

    pipeline = joblib.load(pipeline_path)
    feature_names = joblib.load(features_path)
    return pipeline, feature_names


pipeline, feature_names = load_model()

# İngilizce sütun adı -> Türkçe gösterim (model girişi İngilizce kalır)
FEATURE_LABELS_TR = {
    "Pregnancies": "Gebelik sayısı",
    "Glucose": "Glikoz",
    "BloodPressure": "Diyastolik KB",
    "SkinThickness": "Deri kalınlığı",
    "Insulin": "İnsülin",
    "BMI": "VKİ",
    "DiabetesPedigreeFunction": "Ailesel diyabet riski",
    "Age": "Yaş",
}

CLINICAL_DEFINITIONS = {
    "Pregnancies": "Gebelik sayısı",
    "Glucose": "Açlık plazma glikozu (mg/dL) — gece açlığından sonra kan şekeri",
    "BloodPressure": "Diyastolik kan basıncı (mm Hg) — kalp atışları arası basınç",
    "SkinThickness": "Triceps deri kıvrım kalınlığı (mm) — vücut yağ oranı ile ilişkili",
    "Insulin": "2 saatlik serum insülini (μU/mL) — glikoz yüklemesi sonrası insülin",
    "BMI": "Vücut kitle indeksi (kg/m²) — boya göre kilo",
    "DiabetesPedigreeFunction": "Ailesel diyabet risk skoru — kalıtsal risk tahmini",
    "Age": "Yaş (yıl) — diyabet riski yaşla artar",
}

st.title("🩺 Klinik Diyabet Risk Değerlendirmesi")
st.write(
    """
<div style='font-size:18px; padding-bottom:15px'>
<i>Rutin klinik ölçümlerle diyabet riskini tahmin eden yorumlanabilir makine öğrenmesi modeli</i>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Hastanın klinik ölçümleri")

    st.subheader("VKİ hesaplayıcı", help="Boy ve kilodan VKİ hesaplayın")
    bmi_method = st.radio(
        "VKİ girişi:",
        ["VKİ değerini doğrudan gir", "Boy ve kilodan hesapla"],
    )

    bmi_value = 26.2
    if bmi_method == "Boy ve kilodan hesapla":
        col1, col2 = st.columns(2)
        with col1:
            height_cm = st.number_input("Boy (cm)", min_value=100, max_value=250, value=170)
        with col2:
            weight_kg = st.number_input("Kilo (kg)", min_value=30, max_value=200, value=75)

        if height_cm > 0 and weight_kg > 0:
            bmi_value = weight_kg / ((height_cm / 100) ** 2)
            st.success(f"Hesaplanan VKİ: **{bmi_value:.1f}** kg/m²")
            bmi_category = (
                "Normal" if bmi_value < 25 else "Kilolu" if bmi_value < 30 else "Obez"
            )
            st.write(f"**Sınıf:** {bmi_category}")
    else:
        bmi_value = st.slider(
            "VKİ (kg/m²)",
            15.0,
            50.0,
            26.2,
            step=0.1,
            help=CLINICAL_DEFINITIONS["BMI"],
        )

    st.divider()

    with st.expander("ℹ️ Ölçüm tanımları"):
        for feature, definition in CLINICAL_DEFINITIONS.items():
            label = FEATURE_LABELS_TR.get(feature, feature)
            st.markdown(f"**{label}**: {definition}")

    st.markdown(
        """
    <div style="background-color:#e6f7ff; padding:10px; border-radius:5px; margin-top:10px">
    <small>💡 <strong>Kan basıncı hakkında</strong>:
    Bu model yalnızca diyastolik (küçük tansiyon) basıncını kullanır; analizde daha güçlü
    öngörü sağladığı için seçilmiştir. Orijinal veri setinde sistolik basınç yoktur.</small>
    </div>
    """,
        unsafe_allow_html=True,
    )


def user_input_features():
    inputs = {}
    inputs["Pregnancies"] = st.sidebar.slider(
        "Gebelik sayısı",
        0,
        17,
        2,
        help=CLINICAL_DEFINITIONS["Pregnancies"],
    )
    inputs["Glucose"] = st.sidebar.slider(
        "Glikoz (mg/dL)",
        50,
        300,
        120,
        help=CLINICAL_DEFINITIONS["Glucose"],
    )
    inputs["BloodPressure"] = st.sidebar.slider(
        "Diyastolik KB (mmHg)",
        30,
        120,
        70,
        help=CLINICAL_DEFINITIONS["BloodPressure"],
    )
    inputs["SkinThickness"] = st.sidebar.slider(
        "Deri kalınlığı (mm)",
        0,
        99,
        20,
        help=CLINICAL_DEFINITIONS["SkinThickness"],
    )
    inputs["Insulin"] = st.sidebar.slider(
        "İnsülin (μU/mL)",
        0,
        846,
        100,
        help=CLINICAL_DEFINITIONS["Insulin"],
    )
    inputs["BMI"] = bmi_value
    inputs["DiabetesPedigreeFunction"] = st.sidebar.slider(
        "Ailesel diyabet riski",
        0.08,
        2.5,
        0.5,
        step=0.01,
        help=CLINICAL_DEFINITIONS["DiabetesPedigreeFunction"],
    )
    inputs["Age"] = st.sidebar.slider(
        "Yaş (yıl)",
        20,
        85,
        35,
        help=CLINICAL_DEFINITIONS["Age"],
    )

    return pd.DataFrame([inputs], columns=feature_names)


input_df = user_input_features()

st.subheader("Girilen hasta verileri")

cols = st.columns(4)
metrics = [
    ("Glikoz", f"{input_df['Glucose'].iloc[0]} mg/dL", "#FF6B6B"),
    ("Diyastolik KB", f"{input_df['BloodPressure'].iloc[0]} mmHg", "#4ECDC4"),
    ("VKİ", f"{input_df['BMI'].iloc[0]:.1f} kg/m²", "#FFD166"),
    ("Yaş", f"{input_df['Age'].iloc[0]} yıl", "#6A0572"),
]

for i, (title, value, color) in enumerate(metrics):
    with cols[i]:
        st.markdown(
            f"""
        <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px;
                    text-align:center; background-color:{color}10;
                    border-left: 4px solid {color}; margin-bottom:15px">
            <div style="font-weight:bold; font-size:16px; color:{color}">{title}</div>
            <div style="font-size:24px; margin:10px 0">{value}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

cols = st.columns(4)
metrics = [
    ("Gebelik", input_df["Pregnancies"].iloc[0], "#1A535C"),
    ("Deri kalınlığı", f"{input_df['SkinThickness'].iloc[0]} mm", "#FF9F1C"),
    ("İnsülin", f"{input_df['Insulin'].iloc[0]} μU/mL", "#5E548E"),
    ("Ailesel risk", f"{input_df['DiabetesPedigreeFunction'].iloc[0]:.2f}", "#E71D36"),
]

for i, (title, value, color) in enumerate(metrics):
    with cols[i]:
        st.markdown(
            f"""
        <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px;
                    text-align:center; background-color:{color}10;
                    border-left: 4px solid {color}; margin-bottom:15px">
            <div style="font-weight:bold; font-size:16px; color:{color}">{title}</div>
            <div style="font-size:24px; margin:10px 0">{value}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )


def create_risk_scale(probability):
    risk_levels = [
        {"min": 0, "max": 0.2, "label": "Çok Düşük", "color": "#4CAF50"},
        {"min": 0.2, "max": 0.4, "label": "Düşük", "color": "#8BC34A"},
        {"min": 0.4, "max": 0.6, "label": "Orta", "color": "#FFC107"},
        {"min": 0.6, "max": 0.8, "label": "Yüksek", "color": "#FF9800"},
        {"min": 0.8, "max": 1.0, "label": "Çok Yüksek", "color": "#F44336"},
    ]

    current_risk = next(
        (level for level in risk_levels if level["min"] <= probability < level["max"]),
        risk_levels[-1],
    )

    colors = ["#4CAF50", "#8BC34A", "#FFC107", "#FF9800", "#F44336"]
    cmap = mcolors.LinearSegmentedColormap.from_list("risk_scale", colors)

    fig, ax = plt.subplots(figsize=(10, 1))
    fig.set_facecolor("none")
    ax.set_facecolor("none")

    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    gradient = np.vstack((gradient, gradient))
    ax.imshow(gradient, aspect="auto", cmap=cmap, extent=[0, 100, 0, 1])

    ax.plot(probability * 100, 0.5, "ko", markersize=8)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(True)

    ax.text(0, 1.5, "Düşük", ha="left", va="center", fontsize=10)
    ax.text(100, 1.5, "Yüksek", ha="right", va="center", fontsize=10)
    ax.text(
        probability * 100,
        -0.5,
        f"Riskiniz: {probability:.1%}",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )

    return fig, current_risk


if st.button("Diyabet riskini değerlendir", type="primary", use_container_width=True):
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    if probability < 0.2:
        risk_category = "Çok düşük risk"
        color = "#2ecc71"
        emoji = "✅"
        risk_level = 1
    elif probability < 0.4:
        risk_category = "Düşük risk"
        color = "#27ae60"
        emoji = "🟢"
        risk_level = 2
    elif probability < 0.6:
        risk_category = "Orta risk"
        color = "#f39c12"
        emoji = "🟠"
        risk_level = 3
    elif probability < 0.8:
        risk_category = "Yüksek risk"
        color = "#e74c3c"
        emoji = "🔴"
        risk_level = 4
    else:
        risk_category = "Çok yüksek risk"
        color = "#c0392b"
        emoji = "⚠️"
        risk_level = 5

    st.subheader("Diyabet riski değerlendirmesi")

    st.markdown(
        f"""
    <div style="border-radius:10px; padding:20px; background-color:#f8f9fa;
                border-left: 6px solid {color}; margin-bottom:20px">
        <div style="display:flex; align-items:center; gap:20px">
            <div style="font-size:48px; color:{color}">{emoji}</div>
            <div>
                <h2 style="margin:0; color:{color}">{risk_category}</h2>
                <p style="font-size:24px; margin:10px 0; font-weight:bold; color:{color}">
                    Tahmini olasılık: {probability:.1%}
                </p>
            </div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.write("**Risk ölçeği:**")
    risk_fig, current_risk = create_risk_scale(probability)
    st.pyplot(risk_fig)

    risk_text = {
        "Çok Düşük": "Riskiniz çok düşük. Sağlıklı alışkanlıklarınızı sürdürün.",
        "Düşük": "Risk hafif yükselmiş olabilir. Yaşam tarzı iyileştirmeleri düşünün.",
        "Orta": "Orta düzey risk. Önleyici adımlar önerilir.",
        "Yüksek": "Yüksek risk. Klinik değerlendirme önerilir.",
        "Çok Yüksek": "Çok yüksek risk. Lütfen en kısa sürede bir hekime başvurun.",
    }

    st.subheader(f"{current_risk['label']} risk ({probability:.1%})")
    st.write(risk_text[current_risk["label"]])

    st.subheader("Klinik öneriler")

    if risk_level <= 2:
        st.success(
            """
        **Önleyici önlemler:**
        - Yıllık glikoz taramasına devam edin
        - Dengeli beslenme ile VKİ’yi 25 altında tutmaya çalışın
        - Haftada en az 150 dakika orta şiddette egzersiz yapın
        - Risk faktörlerini 2–3 yılda bir yeniden değerlendirin
        """
        )
    elif risk_level == 3:
        st.warning(
            """
        **Erken müdahale önerilir:**
        - 3 ay içinde HbA1c testi yaptırın
        - Yaşam tarzı değişikliği programına başlayın
        - Açlık glikozunu üç ayda bir izleyin
        - Prediyabet doğrulanırsa metformin hekim önerisiyle değerlendirilebilir
        """
        )
    else:
        st.error(
            """
        **Acil değerlendirme:**
        - Kapsamlı diyabet taraması yaptırın
        - Endokrinoloji uzmanına yönlendirme düşünün
        - Yoğun yaşam tarzı müdahalesi uygulayın
        - Endikasyon varsa ilaç tedavisine başlayın
        - 1 ay içinde kontrol planlayın
        """
        )

    st.subheader("Önemli risk faktörleri")

    try:
        model = pipeline.named_steps["classifier"]
        importance = model.feature_importances_

        impact_df = pd.DataFrame(
            {"Feature": feature_names, "Importance": importance}
        ).sort_values("Importance", ascending=False)

        impact_df["Label_TR"] = impact_df["Feature"].map(
            lambda x: FEATURE_LABELS_TR.get(x, x)
        )

        st.write("**En etkili risk faktörleri:**")
        top_factors = impact_df.head(3)
        cols = st.columns(3)

        for i, (_, row) in enumerate(top_factors.iterrows()):
            with cols[i]:
                st.markdown(
                    f"""
                <div style="border:1px solid #e0e0e0; border-radius:10px; padding:15px; text-align:center;
                            border-left: 4px solid #ff9999; margin-bottom:15px">
                    <div style="font-weight:bold; font-size:16px">{row['Label_TR']}</div>
                    <div style="font-size:24px; color:#ff9999; margin:10px 0">▲</div>
                    <div style="font-size:14px">Etki: {row['Importance']:.3f}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        st.subheader("Risk faktörü önem sıralaması")

        plot_df = impact_df.sort_values("Importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(plot_df["Label_TR"], plot_df["Importance"], color="#4CAF50")
        ax.set_xlabel("Önem skoru")
        ax.set_title("Özellik önemleri")
        plt.tight_layout()

        st.pyplot(fig)

    except Exception as e:
        st.error(f"Özellik önemleri gösterilemedi: {str(e)}")

st.sidebar.markdown(
    """
---
**Klinik risk eşikleri (referans):**
- Glikoz >140 mg/dL → Prediyabet
- VKİ >25 kg/m² → Kilolu
- VKİ >30 kg/m² → Obez
- Yaş >45 → Artmış risk
"""
)

st.subheader("Model özeti")
col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
    <div style="border-radius:10px; padding:20px; background-color:#e3f2fd; margin-bottom:20px">
        <h3>Baskın risk faktörleri</h3>
        <ol style="font-size:16px">
            <li>Glikoz düzeyleri</li>
            <li>VKİ</li>
            <li>Yaş</li>
            <li>Ailesel diyabet riski</li>
        </ol>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div style="border-radius:10px; padding:20px; background-color:#fff8e1; margin-bottom:20px">
        <h3>Risk katmanları</h3>
        <ul style="font-size:16px">
            <li>&lt; %20 → Çok düşük risk</li>
            <li>%20–39 → Düşük risk</li>
            <li>%40–59 → Orta risk</li>
            <li>%60–79 → Yüksek risk</li>
            <li>≥ %80 → Çok yüksek risk</li>
        </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
    <div style="border-radius:10px; padding:20px; background-color:#e8f5e9; margin-bottom:20px">
        <h3>Klinik tutarlılık</h3>
        <ul style="font-size:16px">
            <li>Bilinen diyabet fizyopatolojisiyle uyumlu</li>
            <li>Hiperglisemiyi ana belirleyici olarak vurgular</li>
            <li>Obezite ve yaşla ilişkili örüntüleri yakalar</li>
        </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div style="border-radius:10px; padding:20px; background-color:#ffebee; margin-bottom:20px">
        <h3>Önemli sınırlılıklar</h3>
        <ul style="font-size:16px">
            <li>İnsülin verisi vakaların %49’unda eksik</li>
            <li>Homojen hasta kohortu</li>
            <li>Yaşam tarzı faktörlerini içermez</li>
        </ul>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
<div style="border-radius:10px; padding:20px; background-color:#f5f5f5; margin-bottom:20px">
    <h3>Model performansı (referans)</h3>
    <ul style="font-size:16px">
        <li>AUC: 0,8146</li>
        <li>Duyarlılık (Recall): %81</li>
        <li>Kesinlik (Precision): %63</li>
        <li>F1 skoru: 0,71</li>
    </ul>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
---
<div style="font-size:14px; color:#666; text-align:center">
    <strong>Yasal uyarı</strong>:
    Bu araç istatistiksel modellemeye dayalı risk tahmini sunar; tıbbi tanı yerine geçmez.
    Klinik karar her zaman uzman değerlendirmesine dayanmalıdır.
    <br><br>
    <i>Model klinik yorumlanabilirlik için geliştirilmiştir. Pima Indians Diyabet veri seti ile doğrulanmıştır.</i>
</div>
""",
    unsafe_allow_html=True,
)
