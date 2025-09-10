#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ProProject 3 - Gelişmiş AI Hastalık Tahmin Sistemi
==================================================

Semptom-hastalık ilişkilerini daha iyi öğrenen akıllı sistem
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

print("🚀 ProProject 3 - Gelişmiş AI Model")
print("=" * 40)

def load_and_analyze_data():
    """Dataset'i yükle ve tüm semptom-hastalık ilişkilerini analiz et"""
    print("\n📊 Dataset analizi yapılıyor...")
    
    # Script'in bulunduğu dizindeki CSV dosyasını bul
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    
    if not os.path.exists(csv_path):
        print(f"❌ Dataset bulunamadı: {csv_path}")
        print(f"📁 Mevcut dizin: {script_dir}")
        print("📋 Mevcut dosyalar:")
        for f in os.listdir(script_dir):
            if f.endswith('.csv'):
                print(f"   - {f}")
        raise FileNotFoundError(f"Dataset dosyası bulunamadı: {csv_path}")
    
    df = pd.read_csv(csv_path)
    disease_col = df.columns[0]
    symptom_cols = df.columns[1:].tolist()
    
    print(f"✅ Dataset: {len(df)} satır, {len(symptom_cols)} semptom")
    
    # Hastalık dağılımını analiz et
    disease_counts = df[disease_col].value_counts()
    print(f"✅ Toplam hastalık: {len(disease_counts)}")
    
    # Sadece çok az örnekli hastalıkları filtrele (en az 2 örnek - çok liberal)
    min_samples = 2
    valid_diseases = disease_counts[disease_counts >= min_samples].index
    df_filtered = df[df[disease_col].isin(valid_diseases)]
    
    print(f"🧹 {min_samples}+ örnekli hastalıklar: {len(valid_diseases)}")
    print(f"🧹 Filtrelenmiş dataset: {len(df_filtered)} satır")
    
    # TÜM SEMPTOMLARı kullan - filtreleme yok
    print(f"\n🔍 TÜM SEMPTOMLAR KULLANILIYOR...")
    selected_symptoms = symptom_cols  # Tüm semptomları kullan
    
    # Semptom önemlilik analizi (sadece bilgi için)
    print(f"✅ Toplam {len(selected_symptoms)} semptom kullanılacak")
    print(f"📊 Aktif semptom sayıları:")
    
    # Aktif semptomları say
    active_counts = []
    for symptom in selected_symptoms[:10]:  # İlk 10 örnek
        count = df_filtered[symptom].sum()
        active_counts.append(count)
        print(f"   - {symptom}: {count} vaka")
    
    print(f"   ... ve {len(selected_symptoms)-10} semptom daha")
    
    # Semptom importance hesapla (bilgi için)
    symptom_importance = {}
    for symptom in selected_symptoms:
        positive_cases = df_filtered[df_filtered[symptom] == 1]
        if len(positive_cases) > 0:
            prevalence = len(positive_cases) / len(df_filtered)
            symptom_importance[symptom] = prevalence
        else:
            symptom_importance[symptom] = 0
    
    return df_filtered, disease_col, selected_symptoms, symptom_importance

def create_disease_symptom_patterns(df, disease_col, symptom_cols):
    """Her hastalık için karakteristik semptom patternlerini çıkar"""
    print(f"\n🧠 Hastalık-semptom paternleri çıkarılıyor...")
    
    disease_patterns = {}
    
    for disease in df[disease_col].unique():
        disease_data = df[df[disease_col] == disease]
        total_cases = len(disease_data)
        
        # Her semptomun bu hastalıktaki sıklığı
        symptom_frequencies = {}
        for symptom in symptom_cols:
            frequency = disease_data[symptom].sum() / total_cases
            if frequency > 0.1:  # En az %10 sıklıkta
                symptom_frequencies[symptom] = frequency
        
        # En karakteristik semptomları seç
        top_symptoms = sorted(symptom_frequencies.items(), key=lambda x: x[1], reverse=True)[:10]
        disease_patterns[disease] = {
            'symptoms': dict(top_symptoms),
            'total_cases': total_cases
        }
    
    print(f"✅ {len(disease_patterns)} hastalık için patern çıkarıldı")
    
    # Örnek paternleri göster
    print(f"📊 Örnek hastalık paternleri:")
    for disease, pattern in list(disease_patterns.items())[:3]:
        print(f"   🏥 {disease} ({pattern['total_cases']} vaka):")
        for symptom, freq in list(pattern['symptoms'].items())[:3]:
            print(f"      - {symptom}: %{freq*100:.1f}")
    
    return disease_patterns

def train_smart_model(df, disease_col, symptom_cols):
    """Tüm semptomlarla akıllı model eğitimi"""
    print(f"\n🤖 TÜM SEMPTOMLARLA akıllı model eğitiliyor...")
    
    # Features ve labels
    X = df[symptom_cols].values.astype(int)
    y = df[disease_col].values
    
    print(f"✅ X shape: {X.shape} (TÜM SEMPTOMLAR)")
    print(f"✅ Unique hastalıklar: {len(np.unique(y))} (TÜM HASTALIKLAR)")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"✅ Train set: {X_train.shape}")
    print(f"✅ Test set: {X_test.shape}")
    
    # Büyük veri seti için optimize edilmiş RandomForest
    model = RandomForestClassifier(
        n_estimators=300,        # Çok daha fazla tree
        max_depth=30,           # Daha derin (çok semptom var)
        min_samples_split=3,    # Daha az restrictive
        min_samples_leaf=1,     # En az restrictive
        max_features='sqrt',    # Feature subset
        class_weight='balanced_subsample', # Her subsample için balanced
        bootstrap=True,
        oob_score=True,         # Out-of-bag doğrulama
        random_state=42,
        n_jobs=-1,              # Tüm CPU'ları kullan
        verbose=1               # İlerleme göster
    )
    
    print("⚙️ Büyük veri seti için model parametreleri:")
    print(f"   - Estimators: {model.n_estimators}")
    print(f"   - Max depth: {model.max_depth}")
    print(f"   - Min samples split: {model.min_samples_split}")
    print(f"   - Min samples leaf: {model.min_samples_leaf}")
    print(f"   - Max features: {model.max_features}")
    print(f"   - Class weight: {model.class_weight}")
    
    print("🎯 Model eğitiliyor... (Bu biraz zaman alabilir)")
    model.fit(X_train, y_train)
    
    # Test
    print("📊 Model test ediliyor...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ Test Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # OOB Score
    if hasattr(model, 'oob_score_'):
        print(f"✅ OOB Score: {model.oob_score_:.3f} ({model.oob_score_*100:.1f}%)")
    
    # Feature importance
    feature_importance = model.feature_importances_
    important_features = sorted(zip(symptom_cols, feature_importance), 
                               key=lambda x: x[1], reverse=True)
    
    print(f"📊 En önemli 10 semptom:")
    for symptom, importance in important_features[:10]:
        print(f"   - {symptom}: {importance:.4f}")
    
    return model, accuracy, important_features

def create_comprehensive_symptom_mapping():
    """Kapsamlı Türkçe-İngilizce semptom eşleştirmesi"""
    return {
        # Temel semptomlar
        'ateş': ['fever'],
        'ateşim var': ['fever'],
        'baş ağrısı': ['headache', 'frontal headache'],
        'başım ağrıyor': ['headache', 'frontal headache'],
        'başım çok ağrıyor': ['headache', 'frontal headache'],
        'öksürük': ['cough'],
        'öksürüyorum': ['cough'],
        'öksürme': ['cough'],
        
        # Solunum sistemi
        'nefes darlığı': ['shortness of breath', 'difficulty breathing'],
        'nefes alamıyorum': ['shortness of breath', 'difficulty breathing'],
        'nefes almakta zorlanıyorum': ['shortness of breath', 'difficulty breathing'],
        'göğüs ağrısı': ['chest pain', 'sharp chest pain', 'burning chest pain'],
        'göğsümde ağrı': ['chest pain', 'sharp chest pain'],
        'boğaz ağrısı': ['sore throat'],
        'boğazım ağrıyor': ['sore throat'],
        'burun tıkanıklığı': ['nasal congestion'],
        'burun akıntısı': ['coryza'],
        'hırıltı': ['wheezing'],
        'hırıltılı nefes': ['wheezing'],
        
        # Sindirim sistemi
        'karın ağrısı': ['abdominal pain', 'upper abdominal pain', 'lower abdominal pain'],
        'karnım ağrıyor': ['abdominal pain', 'upper abdominal pain'],
        'mide ağrısı': ['abdominal pain', 'upper abdominal pain'],
        'mide bulantısı': ['nausea'],
        'bulantı': ['nausea'],
        'bulantı hissediyorum': ['nausea'],
        'kusma': ['vomiting'],
        'kusmak': ['vomiting'],
        'kusuyorum': ['vomiting'],
        'ishal': ['diarrhea'],
        'ishale çıkıyorum': ['diarrhea'],
        'kabızlık': ['constipation'],
        'mide ekşimesi': ['heartburn'],
        'mide yanması': ['heartburn'],
        
        # Genel durum
        'yorgunluk': ['fatigue', 'weakness'],
        'yorgun': ['fatigue', 'weakness'],
        'yorgun hissediyorum': ['fatigue', 'weakness'],
        'güçsüzlük': ['weakness'],
        'halsizlik': ['fatigue', 'weakness'],
        'zayıflık': ['weakness'],
        'baş dönmesi': ['dizziness'],
        'baş döndürme': ['dizziness'],
        'sersemleme': ['dizziness'],
        
        # Ağrı ve iltihap
        'eklem ağrısı': ['joint pain'],
        'eklemlerim ağrıyor': ['joint pain'],
        'kas ağrısı': ['muscle pain'],
        'kaslarım ağrıyor': ['muscle pain'],
        'sırt ağrısı': ['back pain', 'low back pain'],
        'sırtım ağrıyor': ['back pain'],
        'bel ağrısı': ['low back pain'],
        'belim ağrıyor': ['low back pain'],
        'boyun ağrısı': ['neck pain'],
        'boynumun ağrıyor': ['neck pain'],
        
        # Kardiyovasküler
        'kalp çarpıntısı': ['palpitations'],
        'kalbim çarpıyor': ['palpitations'],
        'kalp atışı hızlı': ['increased heart rate'],
        'nabzım hızlı': ['increased heart rate'],
        
        # Cilt
        'cilt döküntüsü': ['skin rash', 'skin lesion'],
        'döküntü': ['skin rash'],
        'ciltte döküntü': ['skin rash'],
        'kaşıntı': ['itching of skin'],
        'kaşınma': ['itching of skin'],
        'ciltte kaşıntı': ['itching of skin'],
        'kızarıklık': ['skin redness'],
        'cilt kızarıklığı': ['skin redness'],
        
        # Sinir sistemi
        'baş ağrısı': ['headache'],
        'migren': ['headache'],
        'uyuşma': ['loss of sensation', 'paresthesia'],
        'karıncalanma': ['paresthesia'],
        'uyku problemi': ['insomnia'],
        'uykusuzluk': ['insomnia'],
        
        # Diğer
        'terleme': ['sweating'],
        'terliyorum': ['sweating'],
        'üşüme': ['chills'],
        'titreme': ['chills'],
        'iştah kaybı': ['decreased appetite'],
        'iştahım yok': ['decreased appetite'],
        'kilo kaybı': ['recent weight loss'],
        'zayıfladım': ['recent weight loss']
    }

def predict_disease_smart(symptoms_text, model, symptom_cols, disease_patterns):
    """Akıllı hastalık tahmini"""
    print(f"\n🧠 Akıllı tahmin yapılıyor...")
    
    # Semptom eşleştirme
    mapping = create_comprehensive_symptom_mapping()
    text_lower = symptoms_text.lower()
    
    # Eşleşen semptomları bul
    matched_symptoms = []
    for turkish_phrases, english_symptoms in mapping.items():
        if turkish_phrases in text_lower:
            for eng_symptom in english_symptoms:
                if eng_symptom in symptom_cols and eng_symptom not in matched_symptoms:
                    matched_symptoms.append(eng_symptom)
                    print(f"   ✅ '{turkish_phrases}' → '{eng_symptom}'")
    
    if not matched_symptoms:
        return {
            'error': 'Hiç semptom tespit edilemedi',
            'matched_symptoms': [],
            'symptom_count': 0
        }
    
    # Model için binary vector
    symptom_vector = np.zeros(len(symptom_cols))
    for symptom in matched_symptoms:
        if symptom in symptom_cols:
            idx = symptom_cols.index(symptom)
            symptom_vector[idx] = 1
    
    # Model tahmini
    prediction = model.predict([symptom_vector])[0]
    prediction_proba = model.predict_proba([symptom_vector])[0]
    
    # Pattern matching ile doğrulama
    print(f"🧠 Pattern matching ile doğrulama...")
    pattern_scores = {}
    
    for disease, pattern in disease_patterns.items():
        score = 0
        matches = 0
        for symptom in matched_symptoms:
            if symptom in pattern['symptoms']:
                frequency = pattern['symptoms'][symptom]
                score += frequency
                matches += 1
        
        if matches > 0:
            # Normalize et
            normalized_score = (score / matches) * (matches / len(matched_symptoms))
            pattern_scores[disease] = normalized_score
            
    # Pattern skorlarını model skorları ile birleştir
    final_scores = {}
    classes = model.classes_
    
    for i, disease in enumerate(classes):
        model_score = prediction_proba[i]
        pattern_score = pattern_scores.get(disease, 0)
        
        # Hibrit skor (70% model, 30% pattern)
        final_score = 0.7 * model_score + 0.3 * pattern_score
        final_scores[disease] = final_score
    
    # En yüksek skorlu hastalıkları al
    sorted_diseases = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Sonuçları hazırla
    predictions = []
    for disease, score in sorted_diseases[:5]:
        disease_tr = get_turkish_disease_name(disease)
        predictions.append({
            'disease': disease,
            'disease_tr': disease_tr,
            'confidence': round(score * 100, 1)
        })
    
    # En yüksek skorlu hastalık
    top_disease, top_score = sorted_diseases[0]
    top_disease_tr = get_turkish_disease_name(top_disease)
    
    print(f"🏆 En yüksek: {top_disease_tr} (%{top_score*100:.1f})")
    
    return {
        'recommended_disease': top_disease_tr,
        'recommended_disease_en': top_disease,
        'confidence': round(top_score * 100, 1),
        'predictions': predictions,
        'matched_symptoms': matched_symptoms,
        'symptom_count': len(matched_symptoms)
    }

def get_turkish_disease_name(english_name):
    """Genişletilmiş hastalık çevirisi"""
    translations = {
        # Yaygın hastalıklar
        'panic disorder': 'Panik Bozukluk',
        'depression': 'Depresyon', 
        'anxiety disorder': 'Anksiyete Bozukluğu',
        'generalized anxiety disorder': 'Yaygın Anksiyete Bozukluğu',
        
        # Solunum sistemi
        'asthma': 'Astım',
        'pneumonia': 'Zatürre',
        'bronchitis': 'Bronşit',
        'upper respiratory infection': 'Üst Solunum Yolu Enfeksiyonu',
        'flu': 'Grip',
        'influenza': 'Grip',
        'common cold': 'Soğuk Algınlığı',
        'viral syndrome': 'Viral Enfeksiyon',
        'acute bronchitis': 'Akut Bronşit',
        'chronic obstructive pulmonary disease (copd)': 'KOAH',
        
        # Sindirim sistemi
        'gastritis': 'Gastrit',
        'gastroenteritis': 'Gastroenterit',
        'peptic ulcer disease': 'Peptik Ülser',
        'irritable bowel syndrome': 'İrritabl Bağırsak Sendromu',
        'appendicitis': 'Apandisit',
        'gallbladder disease': 'Safra Kesesi Hastalığı',
        
        # Kas-iskelet sistemi
        'arthritis': 'Artrit',
        'osteoarthritis': 'Osteoartrit',
        'rheumatoid arthritis': 'Romatoid Artrit',
        'back pain': 'Sırt Ağrısı',
        'low back pain': 'Bel Ağrısı',
        'muscle strain': 'Kas Gerilmesi',
        'fibromyalgia': 'Fibromiyalji',
        
        # Kardiyovasküler
        'heart attack': 'Kalp Krizi',
        'myocardial infarction': 'Miyokard İnfarktüsü',
        'hypertension': 'Hipertansiyon',
        'high blood pressure': 'Yüksek Tansiyon',
        'heart disease': 'Kalp Hastalığı',
        'coronary artery disease': 'Koroner Arter Hastalığı',
        
        # Metabolik
        'diabetes': 'Diyabet',
        'diabetes mellitus': 'Diabetes Mellitus',
        'thyroid disease': 'Tiroid Hastalığı',
        'hyperthyroidism': 'Hipertiroid',
        'hypothyroidism': 'Hipotiroid',
        
        # Enfeksiyonlar
        'urinary tract infection': 'İdrar Yolu Enfeksiyonu',
        'skin infection': 'Cilt Enfeksiyonu',
        'ear infection': 'Kulak Enfeksiyonu',
        'sinusitis': 'Sinüzit',
        'bacterial infection': 'Bakteriyel Enfeksiyon',
        'viral infection': 'Viral Enfeksiyon',
        
        # Cilt hastalıkları
        'eczema': 'Egzama',
        'psoriasis': 'Sedef Hastalığı',
        'allergic reaction': 'Alerjik Reaksiyon',
        'contact dermatitis': 'Kontak Dermatit',
        
        # Nörolojik
        'migraine': 'Migren',
        'tension headache': 'Gerilim Baş Ağrısı',
        'seizure disorder': 'Nöbet Bozukluğu',
        'stroke': 'İnme',
        
        # Kadın sağlığı
        'pregnancy': 'Hamilelik',
        'menstrual disorder': 'Adet Düzensizliği',
        'menopause': 'Menopoz',
        
        # Diğer
        'allergies': 'Allerji',
        'anemia': 'Anemi',
        'chronic fatigue syndrome': 'Kronik Yorgunluk Sendromu',
        'insomnia': 'Uykusuzluk',
        'sleep disorder': 'Uyku Bozukluğu'
    }
    
    return translations.get(english_name.lower(), english_name)

def save_smart_model(model, symptom_cols, accuracy, disease_patterns, feature_importance):
    """Akıllı model kaydet"""
    print(f"\n💾 Akıllı model kaydediliyor...")
    
    model_data = {
        'model': model,
        'symptom_columns': symptom_cols,
        'test_accuracy': round(accuracy * 100, 1),
        'total_symptoms': len(symptom_cols),
        'total_diseases': len(model.classes_),
        'disease_patterns': disease_patterns,
        'feature_importance': feature_importance,
        'model_type': 'Smart_RandomForest_with_Patterns',
        'version': 'ProProject3_Smart_v1.0'
    }
    
    with open('enhanced_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"✅ Akıllı model kaydedildi!")
    print(f"   - Accuracy: {model_data['test_accuracy']}%")
    print(f"   - Semptomlar: {model_data['total_symptoms']}")
    print(f"   - Hastalıklar: {model_data['total_diseases']}")
    print(f"   - Pattern sayısı: {len(disease_patterns)}")

def main():
    """Ana fonksiyon"""
    print(f"\n🚀 Akıllı Model Eğitimi Başlıyor...")
    
    # Dataset analizi
    df, disease_col, symptom_cols, symptom_importance = load_and_analyze_data()
    
    # Hastalık paternleri
    disease_patterns = create_disease_symptom_patterns(df, disease_col, symptom_cols)
    
    # Model eğitimi
    model, accuracy, feature_importance = train_smart_model(df, disease_col, symptom_cols)
    
    # Model kaydet
    save_smart_model(model, symptom_cols, accuracy, disease_patterns, feature_importance)
    
    # Test
    print(f"\n🧪 Akıllı test tahmini...")
    test_text = "Başım çok ağrıyor, ateşim var, öksürüyorum ve çok yorgun hissediyorum"
    
    result = predict_disease_smart(test_text, model, symptom_cols, disease_patterns)
    
    if 'error' not in result:
        print(f"🎯 Test sonucu: {result['recommended_disease']} (%{result['confidence']})")
        print(f"📊 Tespit edilen semptomlar: {result['matched_symptoms']}")
    else:
        print(f"❌ Test hatası: {result['error']}")
    
    print(f"\n✅ Akıllı model hazır!")

if __name__ == "__main__":
    main()
