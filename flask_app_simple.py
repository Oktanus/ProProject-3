#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ProProject 3 - Basit Flask Uygulaması
=====================================
"""

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import json
import os

app = Flask(__name__)

# Global değişkenler
model_data = None
disease_symptom_cache = {}  # JSON cache'ini tutmak için
cache_loaded = False

def load_disease_symptom_cache():
    """JSON cache'ini yükle"""
    global disease_symptom_cache, cache_loaded
    
    if cache_loaded:
        return True  # Zaten yüklenmişse tekrar yükleme
    
    try:
        cache_file = 'disease_symptom_cache.json'
        
        if not os.path.exists(cache_file):
            print(f"⚠️  Cache dosyası bulunamadı: {cache_file}")
            print("💡 create_cache.py çalıştırarak cache oluşturun")
            return False
        
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache_data = json.load(f)
        
        disease_symptom_cache = cache_data['diseases']
        cache_loaded = True
        
        print(f"✅ Cache yüklendi:")
        print(f"   - Oluşturulma: {cache_data['created_at'][:19]}")
        print(f"   - Hastalık sayısı: {cache_data['total_diseases']}")
        print(f"   - Kaynak veri: {cache_data['total_records']} satır")
        print(f"   - Eşik: %{cache_data['frequency_threshold']*100}")
        
        return True
        
    except Exception as e:
        print(f"❌ Cache yükleme hatası: {str(e)}")
        cache_loaded = False
        return False

def load_model():
    """Modeli yükle"""
    global model_data
    if model_data is not None:
        return model_data['model']  # Zaten yüklenmişse direkt döndür
        
    try:
        with open('enhanced_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        print("✅ Model yüklendi:")
        print(f"   - Versiyon: {model_data.get('version', 'N/A')}")
        print(f"   - Accuracy: {model_data.get('test_accuracy', 'N/A')}%")
        print(f"   - Semptomlar: {model_data.get('total_symptoms', 'N/A')}")
        print(f"   - Hastalıklar: {model_data.get('total_diseases', 'N/A')}")
        return model_data['model']
    except Exception as e:
        print(f"❌ Model yükleme hatası: {e}")
        return False

def estimate_disease_symptoms(disease_name):
    """Hastalık adına göre tipik semptom sayısını tahmin et"""
    disease_lower = disease_name.lower()
    
    # Hastalık kategorilerine göre tipik semptom sayıları
    if any(term in disease_lower for term in ['flu', 'influenza', 'viral syndrome']):
        return 8  # Grip: ateş, öksürük, kas ağrısı, baş ağrısı, yorgunluk, burun akıntısı, boğaz ağrısı, üşüme
    elif any(term in disease_lower for term in ['pneumonia', 'zatürre']):
        return 6  # Zatürre: ateş, öksürük, nefes darlığı, göğüs ağrısı, balgam, halsizlik
    elif any(term in disease_lower for term in ['asthma', 'astım']):
        return 4  # Astım: nefes darlığı, hırıltı, öksürük, göğüs sıkışması
    elif any(term in disease_lower for term in ['bronchitis', 'bronşit']):
        return 5  # Bronşit: öksürük, balgam, göğüs ağrısı, nefes darlığı, yorgunluk
    elif any(term in disease_lower for term in ['gastritis', 'gastrit']):
        return 6  # Gastrit: mide ağrısı, bulantı, kusma, şişkinlik, iştahsızlık, mide yanması
    elif any(term in disease_lower for term in ['migraine', 'migren']):
        return 5  # Migren: baş ağrısı, bulantı, ışık hassasiyeti, ses hassasiyeti, görme bozukluğu
    elif any(term in disease_lower for term in ['heart attack', 'myocardial infarction']):
        return 7  # Kalp krizi: göğüs ağrısı, nefes darlığı, bulantı, terleme, çene ağrısı, kol ağrısı, yorgunluk
    elif any(term in disease_lower for term in ['anxiety', 'panic', 'anksiyete', 'panik']):
        return 8  # Anksiyete: kalp çarpıntısı, terleme, titreme, nefes darlığı, baş dönmesi, bulantı, korku, gerginlik
    elif any(term in disease_lower for term in ['depression', 'depresyon']):
        return 6  # Depresyon: üzüntü, yorgunluk, uykusuzluk, iştahsızlık, konsantrasyon bozukluğu, değersizlik hissi
    elif any(term in disease_lower for term in ['diabetes', 'diyabet']):
        return 5  # Diyabet: aşırı susama, sık idrara çıkma, yorgunluk, bulanık görme, yavaş iyileşen yaralar
    elif any(term in disease_lower for term in ['hypertension', 'hipertansiyon']):
        return 4  # Hipertansiyon: baş ağrısı, baş dönmesi, bulanık görme, göğüs ağrısı
    elif any(term in disease_lower for term in ['anemia', 'anemi']):
        return 6  # Anemi: yorgunluk, halsizlik, nefes darlığı, kalp çarpıntısı, soluk renk, soğuk eller
    elif any(term in disease_lower for term in ['arthritis', 'artrit']):
        return 5  # Artrit: eklem ağrısı, şişlik, tutukluk, kızarıklık, hareket kısıtlılığı
    elif any(term in disease_lower for term in ['uti', 'urinary tract infection']):
        return 5  # İdrar yolu enfeksiyonu: yanma, sık idrara çıkma, bulanık idrar, karın ağrısı, ateş
    elif any(term in disease_lower for term in ['sinusitis', 'sinüzit']):
        return 6  # Sinüzit: yüz ağrısı, burun tıkanıklığı, baş ağrısı, burun akıntısı, kokua alma kaybı, ateş
    elif any(term in disease_lower for term in ['immunodeficiency', 'immune']):
        return 8  # Immün yetmezlik: sık enfeksiyon, yorgunluk, ateş, şişmiş lenf bezleri, kilo kaybı, gece terlemesi, ishal, cilt problemleri
    elif any(term in disease_lower for term in ['blood', 'kan', 'hemolytic', 'myelodysplastic']):
        return 7  # Kan hastalıkları: yorgunluk, halsizlik, nefes darlığı, kalp çarpıntısı, soluk renk, kolay morarma, enfeksiyon eğilimi
    elif any(term in disease_lower for term in ['cancer', 'kanser', 'malignancy']):
        return 9  # Kanser: yorgunluk, kilo kaybı, ateş, gece terlemesi, ağrı, şişlik, iştahsızlık, bulantı, değişen bağırsak alışkanlıkları
    else:
        # Bilinmeyen hastalıklar için ortalama
        return 6

def get_disease_typical_symptoms(disease_name):
    """Cache'ten hastalığın tipik semptomlarını hızlıca al"""
    
    # Cache yüklenmemişse yükle
    if not cache_loaded:
        if not load_disease_symptom_cache():
            print("🔄 Cache bulunamadı, fallback kullanılıyor")
            return get_manual_disease_symptoms(disease_name)
    
    try:
        disease_lower = disease_name.lower()
        
        # Önce tam eşleşme ara
        if disease_lower in disease_symptom_cache:
            cache_data = disease_symptom_cache[disease_lower]
            symptoms = cache_data['top_symptoms']
            print(f"✅ Cache'ten bulundu: '{cache_data['original_name']}' - {len(symptoms)} semptom")
            return symptoms
        
        # Tam eşleşme yoksa kısmi eşleşme ara
        for cached_disease, cache_data in disease_symptom_cache.items():
            if disease_lower in cached_disease or cached_disease in disease_lower:
                symptoms = cache_data['top_symptoms']
                print(f"✅ Cache'ten kısmi eşleşme: '{cache_data['original_name']}' - {len(symptoms)} semptom")
                return symptoms
        
        print(f"⚠️  Cache'te bulunamadı: '{disease_name}', fallback kullanılıyor")
        return get_manual_disease_symptoms(disease_name)
        
    except Exception as e:
        print(f"❌ Cache erişim hatası: {str(e)}")
        return get_manual_disease_symptoms(disease_name)

def get_manual_disease_symptoms(disease_name):
    """Manuel hastalık-semptom haritası (fallback)"""
    disease_lower = disease_name.lower()
    
    # Manuel hastalık-semptom haritası (sadece fallback için)
    disease_symptom_map = {
        'pneumonia': ['fever', 'cough', 'chest pain', 'shortness of breath', 'fatigue', 'chills'],
        'flu': ['fever', 'cough', 'muscle pain', 'headache', 'fatigue', 'sore throat', 'nasal congestion', 'chills'],
        'influenza': ['fever', 'cough', 'muscle pain', 'headache', 'fatigue', 'sore throat', 'nasal congestion', 'chills'],
        'asthma': ['shortness of breath', 'wheezing', 'cough', 'chest tightness'],
        'bronchitis': ['cough', 'mucoid sputum', 'chest pain', 'shortness of breath', 'fatigue'],
        'gastritis': ['abdominal pain', 'nausea', 'vomiting', 'bloating', 'loss of appetite', 'heartburn'],
        'migraine': ['headache', 'nausea', 'photophobia', 'phonophobia', 'visual disturbance'],
        'heart attack': ['chest pain', 'shortness of breath', 'nausea', 'sweating', 'jaw pain', 'radiating pain', 'fatigue'],
        'myocardial infarction': ['chest pain', 'shortness of breath', 'nausea', 'sweating', 'jaw pain', 'radiating pain', 'fatigue'],
        'anxiety disorder': ['palpitations', 'sweating', 'trembling', 'shortness of breath', 'dizziness', 'nausea', 'fear', 'tension'],
        'panic disorder': ['palpitations', 'sweating', 'trembling', 'shortness of breath', 'dizziness', 'nausea', 'fear', 'tension'],
        'depression': ['sadness', 'fatigue', 'insomnia', 'loss of appetite', 'concentration difficulty', 'worthlessness'],
        'diabetes': ['excessive thirst', 'frequent urination', 'fatigue', 'blurred vision', 'slow healing'],
        'hypertension': ['headache', 'dizziness', 'blurred vision', 'chest pain'],
        'anemia': ['fatigue', 'weakness', 'shortness of breath', 'palpitations', 'pale skin', 'cold hands'],
        'hemolytic anemia': ['fatigue', 'weakness', 'shortness of breath', 'palpitations', 'pale skin', 'jaundice'],
        'arthritis': ['joint pain', 'swelling', 'stiffness', 'redness', 'limited motion'],
        'urinary tract infection': ['burning urination', 'frequent urination', 'cloudy urine', 'abdominal pain', 'fever'],
        'sinusitis': ['facial pain', 'nasal congestion', 'headache', 'nasal discharge', 'loss of smell', 'fever'],
        'primary immunodeficiency': ['frequent infections', 'fatigue', 'fever', 'swollen lymph nodes', 'weight loss', 'night sweats', 'diarrhea', 'skin problems'],
        'myelodysplastic syndrome': ['fatigue', 'weakness', 'shortness of breath', 'palpitations', 'pale skin', 'easy bruising', 'infection tendency'],
        'white blood cell disease': ['fatigue', 'weakness', 'fever', 'frequent infections', 'easy bruising', 'weight loss', 'swollen lymph nodes']
    }
    
    # Hastalık adından en uygun eşleşmeyi bul
    for disease_key, symptoms in disease_symptom_map.items():
        if disease_key in disease_lower or any(word in disease_lower for word in disease_key.split()):
            return symptoms
    
    # Eğer bulunamazsa genel semptomlar döndür
    return ['fever', 'fatigue', 'pain', 'nausea', 'headache', 'weakness']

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
        'bulantı': ['nausea'],
        'bulantım var': ['nausea'],
        'midem bulanıyor': ['nausea'],
        'kusma': ['vomiting'],
        'kusuyorum': ['vomiting'],
        'kusmak istiyorum': ['nausea'],
        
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

def get_turkish_disease_name(english_name):
    """Genişletilmiş hastalık çevirisi"""
    if not english_name:
        return 'Belirsiz'
    
    # Önce string'e çevir ve küçük harfe çevir
    english_name = str(english_name).lower().strip()
    print(f"DEBUG: Çevrilecek hastalık: '{english_name}'")  # Debug log
    
    translations = {
        # Yaygın hastalıklar
        'panic disorder': 'Panik Bozukluk',
        'panic attack': 'Panik Atak',
        'anxiety': 'Anksiyete',
        'depression': 'Depresyon', 
        'anxiety disorder': 'Anksiyete Bozukluğu',
        'generalized anxiety disorder': 'Yaygın Anksiyete Bozukluğu',
        'social anxiety disorder': 'Sosyal Anksiyete Bozukluğu',
        'phobic disorder': 'Fobi Bozukluğu',
        'stress disorder': 'Stres Bozukluğu',
        'adjustment disorder': 'Uyum Bozukluğu',
        
        # Solunum sistemi
        'asthma': 'Astım',
        'pneumonia': 'Zatürre',
        'bronchitis': 'Bronşit',
        'upper respiratory infection': 'Üst Solunum Yolu Enfeksiyonu',
        'respiratory infection': 'Solunum Yolu Enfeksiyonu',
        'flu': 'Grip',
        'influenza': 'Grip',
        'common cold': 'Soğuk Algınlığı',
        'viral syndrome': 'Viral Enfeksiyon',
        'acute bronchitis': 'Akut Bronşit',
        'chronic obstructive pulmonary disease': 'KOAH',
        'copd': 'KOAH',
        'shortness of breath': 'Nefes Darlığı Sendromu',
        'hyperventilation': 'Hiperventilasyon',
        'hyperventilation syndrome': 'Hiperventilasyon Sendromu',
        
        # Sindirim sistemi
        'gastritis': 'Gastrit',
        'gastroenteritis': 'Gastroenterit',
        'peptic ulcer disease': 'Peptik Ülser',
        'peptic ulcer': 'Peptik Ülser',
        'irritable bowel syndrome': 'İrritabl Bağırsak Sendromu',
        'ibs': 'İrritabl Bağırsak Sendromu',
        'appendicitis': 'Apandisit',
        'gallbladder disease': 'Safra Kesesi Hastalığı',
        'acid reflux': 'Mide Ekşimesi',
        'gerd': 'Gastroözofageal Reflü',
        
        # Kas-iskelet sistemi
        'arthritis': 'Artrit',
        'osteoarthritis': 'Osteoartrit',
        'rheumatoid arthritis': 'Romatoid Artrit',
        'back pain': 'Sırt Ağrısı',
        'low back pain': 'Bel Ağrısı',
        'muscle strain': 'Kas Gerilmesi',
        'fibromyalgia': 'Fibromiyalji',
        'muscle spasm': 'Kas Spazmı',
        
        # Kardiyovasküler
        'heart attack': 'Kalp Krizi',
        'myocardial infarction': 'Miyokard İnfarktüsü',
        'hypertension': 'Hipertansiyon',
        'high blood pressure': 'Yüksek Tansiyon',
        'heart disease': 'Kalp Hastalığı',
        'coronary artery disease': 'Koroner Arter Hastalığı',
        'arrhythmia': 'Aritmi',
        'palpitation': 'Çarpıntı Sendromu',
        'tachycardia': 'Taşikardi',
        'atrial flutter': 'Atriyal Flutter',
        'fluid overload': 'Sıvı Yüklenmesi',
        
        # Böbrek ve üriner sistem
        'vesicoureteral reflux': 'Vezikoureteral Reflü',
        'urinary tract infection': 'İdrar Yolu Enfeksiyonu',
        'kidney disease': 'Böbrek Hastalığı',
        
        # Metabolik
        'diabetes': 'Diyabet',
        'diabetes mellitus': 'Diabetes Mellitus',
        'thyroid disease': 'Tiroid Hastalığı',
        'hyperthyroidism': 'Hipertiroid',
        'hypothyroidism': 'Hipotiroid',
        
        # Enfeksiyonlar
        'urinary tract infection': 'İdrar Yolu Enfeksiyonu',
        'uti': 'İdrar Yolu Enfeksiyonu',
        'skin infection': 'Cilt Enfeksiyonu',
        'bacterial infection': 'Bakteriyel Enfeksiyon',
        'viral infection': 'Viral Enfeksiyon',
        
        # Nörolojik
        'migraine': 'Migren',
        'headache': 'Baş Ağrısı',
        'tension headache': 'Gerilim Baş Ağrısı',
        'stroke': 'İnme',
        'seizure': 'Nöbet',
        'epilepsy': 'Epilepsi',
        
        # Diğer
        'allergy': 'Alerji',
        'allergic reaction': 'Alerjik Reaksiyon',
        'fatigue syndrome': 'Yorgunluk Sendromu',
        'chronic fatigue': 'Kronik Yorgunluk',
        'insomnia': 'Uykusuzluk',
        'sleep disorder': 'Uyku Bozukluğu',
        
        # Genel semptom grupları
        'chest pain': 'Göğüs Ağrısı Sendromu',
        'abdominal pain': 'Karın Ağrısı Sendromu',
        'nausea and vomiting': 'Bulantı Kusma Sendromu'
    }
    
    # Önce tam eşleşme dene
    if english_name in translations:
        print(f"DEBUG: Tam eşleşme bulundu: '{english_name}' -> '{translations[english_name]}'")
        return translations[english_name]
    
    # Kelime sınırlarına göre eşleşme dene (daha güvenli)
    import re
    for eng_key, tr_value in translations.items():
        # Tam kelime eşleşmesi için word boundaries kullan
        pattern = r'\b' + re.escape(eng_key) + r'\b'
        if re.search(pattern, english_name, re.IGNORECASE):
            print(f"DEBUG: Kelime eşleşmesi bulundu: '{eng_key}' in '{english_name}' -> '{tr_value}'")
            return tr_value
    
    # Normal çeviri tablosunu kullan
    english_lower = str(english_name).lower()
    result = translations.get(english_lower, english_name.replace('_', ' ').title())
    print(f"DEBUG: '{english_name}' -> '{result}'")  # Debug log
    return result

def get_follow_up_questions(predicted_disease, current_symptoms):
    """Hastalığa göre ek Türkçe sorular oluştur"""
    
    # Hastalık kategorilerine göre sorular
    respiratory_questions = [
        "Öksürüğünüz kuru mu yoksa balgamlı mı?",
        "Nefes alırken ses çıkıyor mu?",
        "Göğsünüzde sıkışma hissi var mı?",
        "Yüksek yerden indiğinizde nefes darlığınız artıyor mu?"
    ]
    
    digestive_questions = [
        "Yemeklerden sonra şikayetleriniz artıyor mu?",
        "Karın ağrınız hangi bölgede?",
        "Tuvalete gitme alışkanlığınızda değişiklik var mı?",
        "Mide yanması hissediyor musunuz?"
    ]
    
    neurological_questions = [
        "Baş ağrınız nabız gibi atıyor mu?",
        "Işığa karşı hassasiyetiniz var mı?",
        "Görme probleminiz var mı?",
        "Uyuşma veya karıncalanma hissediyor musunuz?"
    ]
    
    cardiovascular_questions = [
        "Göğüs ağrınız eforla artıyor mu?",
        "Kalp çarpıntınız düzenli mi?",
        "Ayaklarınızda şişlik var mı?",
        "Nefes darlığınız yatarken artıyor mu?"
    ]
    
    general_questions = [
        "Şikayetleriniz ne zaman başladı?",
        "Ateşiniz var mı? Kaç derece?",
        "İştahınızda azalma var mı?",
        "Gece uykusuz kalıyor musunuz?"
    ]
    
    # Hastalık türüne göre soru seçimi
    disease_lower = predicted_disease.lower()
    
    if any(term in disease_lower for term in ['pneumonia', 'bronchitis', 'asthma', 'respiratory']):
        questions = respiratory_questions
    elif any(term in disease_lower for term in ['gastritis', 'peptic', 'digestive', 'abdominal']):
        questions = digestive_questions
    elif any(term in disease_lower for term in ['migraine', 'headache', 'neurological']):
        questions = neurological_questions
    elif any(term in disease_lower for term in ['heart', 'cardiac', 'cardiovascular']):
        questions = cardiovascular_questions
    else:
        questions = general_questions
    
    # Mevcut semptomlara göre filtrele
    current_symptom_text = ' '.join(current_symptoms).lower()
    filtered_questions = []
    
    for question in questions:
        # Zaten cevaplanan sorular olup olmadığını kontrol et
        question_lower = question.lower()
        if 'öksürük' in question_lower and 'cough' in current_symptom_text:
            continue
        if 'ateş' in question_lower and 'fever' in current_symptom_text:
            continue
        if 'karın' in question_lower and 'abdominal' in current_symptom_text:
            continue
            
        filtered_questions.append(question)
    
    # En fazla 7 soru döndür (güncellendi)
    return filtered_questions[:7]

def get_differential_questions(top_predictions, current_symptoms):
    """Top hastalıkları birbirinden ayıran spesifik semptom soruları"""
    
    if len(top_predictions) < 2:
        return []
    
    # Mevcut semptomları lowercase'e çevir
    current_text = ' '.join(current_symptoms).lower()
    
    # Hastalık-semptom ayırıcı sorular (her soru kesin bir semptom ekler)
    differential_questions = {
        # Solunum sistemi
        ('pneumonia', 'bronchitis'): [
            {"question": "38.5°C ve üzeri ateşiniz var mı?", "symptom": "high fever"},
            {"question": "Sarı-yeşil renkli balgam çıkarıyor musunuz?", "symptom": "purulent sputum"},
            {"question": "Derin nefes aldığınızda göğsünüz ağrıyor mu?", "symptom": "pleuritic chest pain"}
        ],
        ('asthma', 'bronchitis'): [
            {"question": "Nefes verirken hırıltı sesi çıkıyor mu?", "symptom": "wheezing"},
            {"question": "Gece nefes darlığınız artıyor mu?", "symptom": "nocturnal dyspnea"},
            {"question": "Soğuk hava ya da alerjen temasında semptomlar artıyor mu?", "symptom": "exercise induced dyspnea"}
        ],
        ('pneumonia', 'asthma'): [
            {"question": "Ani başlayan yüksek ateşiniz var mı?", "symptom": "acute fever"},
            {"question": "Göğsünüzde keskin, bıçak saplanır gibi ağrı var mı?", "symptom": "sharp chest pain"},
            {"question": "Genel durumunuz çok kötüleşti mi?", "symptom": "malaise"}
        ],
        
        # Sindirim sistemi
        ('gastritis', 'peptic ulcer'): [
            {"question": "Aç karına şiddetli ağrınız var mı?", "symptom": "epigastric pain"},
            {"question": "Gece uyandıran karın ağrısı oluyor mu?", "symptom": "nocturnal pain"},
            {"question": "Yemek yediğinizde ağrı azalıyor mu?", "symptom": "pain relief with food"}
        ],
        ('gastritis', 'gerd'): [
            {"question": "Yattığınızda boğazınıza ekşi su geliyor mu?", "symptom": "acid regurgitation"},
            {"question": "Göğsünüzde yanma hissi var mı?", "symptom": "heartburn"},
            {"question": "Ses kısıklığınız var mı?", "symptom": "hoarseness"}
        ],
        
        # Nörolojik
        ('migraine', 'tension headache'): [
            {"question": "Işığa karşı aşırı hassasiyetiniz var mı?", "symptom": "photophobia"},
            {"question": "Sese karşı aşırı hassasiyetiniz var mı?", "symptom": "phonophobia"},
            {"question": "Baş ağrınız tek tarafınızda mı?", "symptom": "unilateral headache"}
        ],
        ('migraine', 'sinusitis'): [
            {"question": "Yüzünüzde şişlik var mı?", "symptom": "facial swelling"},
            {"question": "Burun tıkanıklığınız var mı?", "symptom": "nasal congestion"},
            {"question": "Eğildiğinizde ağrı artıyor mu?", "symptom": "postural headache"}
        ],
        
        # Kardiyovasküler
        ('heart attack', 'panic attack'): [
            {"question": "Göğüs ağrınız sol kolunuza yayılıyor mu?", "symptom": "radiating chest pain"},
            {"question": "Çenenizde ağrı var mı?", "symptom": "jaw pain"},
            {"question": "Soğuk terleme yapıyor musunuz?", "symptom": "cold sweating"}
        ],
        ('heart attack', 'gastritis'): [
            {"question": "Nefes darlığınız var mı?", "symptom": "shortness of breath"},
            {"question": "Bulantınız var mı?", "symptom": "nausea"},
            {"question": "Göğsünüzde ağırlık hissi var mı?", "symptom": "chest heaviness"}
        ]
    }
    
    # Genel semptom soruları (herhangi bir hastalık için)
    general_symptom_questions = [
        {"question": "Ateşiniz var mı?", "symptom": "fever"},
        {"question": "Bulantınız var mı?", "symptom": "nausea"},
        {"question": "Kusma yapıyor musunuz?", "symptom": "vomiting"},
        {"question": "Aşırı yorgunluk hissediyor musunuz?", "symptom": "fatigue"},
        {"question": "İştahsızlığınız var mı?", "symptom": "loss of appetite"},
        {"question": "Gece terlemesi yapıyor musunuz?", "symptom": "night sweats"},
        {"question": "Kilo kaybınız var mı?", "symptom": "weight loss"},
        {"question": "Uyku probleminiz var mı?", "symptom": "insomnia"},
        {"question": "Baş dönmeniz oluyor mu?", "symptom": "dizziness"},
        {"question": "Kas ağrılarınız var mı?", "symptom": "muscle pain"},
        {"question": "Eklem ağrılarınız var mı?", "symptom": "joint pain"},
        {"question": "Cildinizde döküntü var mı?", "symptom": "skin rash"}
    ]
    
    # İlk 3 hastalığın isimlerini al
    diseases = [pred['disease'].lower() for pred in top_predictions[:3]]
    questions_to_ask = []
    
    # Hastalık çiftleri için spesifik sorular bul
    for i in range(len(diseases)):
        for j in range(i + 1, len(diseases)):
            disease1, disease2 = diseases[i], diseases[j]
            
            # Doğrudan eşleşme ara
            for (d1, d2), question_list in differential_questions.items():
                if ((d1 in disease1 or disease1 in d1) and (d2 in disease2 or disease2 in d2)) or \
                   ((d1 in disease2 or disease2 in d1) and (d2 in disease1 or disease1 in d2)):
                    questions_to_ask.extend(question_list)
    
    # Eğer spesifik sorular yoksa, genel semptom soruları ekle
    if not questions_to_ask:
        questions_to_ask = general_symptom_questions[:6]  # İlk 6 genel soru
    
    # Mevcut semptomlara göre filtrele
    filtered_questions = []
    for q_data in questions_to_ask:
        symptom = q_data['symptom'].lower()
        
        # Zaten var olan semptomları atlat
        if any(s in current_text for s in [symptom, symptom.replace('_', ' '), symptom.replace(' ', '_')]):
            continue
            
        if q_data not in filtered_questions:
            filtered_questions.append(q_data)
    
    # En fazla 7 soru döndür (güncellendi)
    return filtered_questions[:7]

@app.route('/')
def index():
    """Ana sayfa"""
    # Model ve cache'i yükle
    if not model_data:
        load_model()
    if not cache_loaded:
        load_disease_symptom_cache()
    
    return render_template('index_v3.html')

@app.route('/analyze', methods=['POST'])
def analyze_symptoms():
    """Semptom analizi"""
    try:
        if not model_data:
            return jsonify({'error': 'Model yüklenmedi'})
        
        data = request.get_json()
        symptoms_text = data.get('symptoms', '').strip()
        
        if not symptoms_text:
            return jsonify({'error': 'Semptom metni boş'})
        
        # Semptom eşleştirme
        mapping = create_comprehensive_symptom_mapping()
        text_lower = symptoms_text.lower()
        symptom_cols = model_data['symptom_columns']
        
        # Binary vector oluştur
        symptom_vector = np.zeros(len(symptom_cols))
        matched_symptoms = []
        
        for turkish_phrases, english_symptoms in mapping.items():
            if turkish_phrases in text_lower:
                for eng_symptom in english_symptoms:
                    if eng_symptom in symptom_cols and eng_symptom not in matched_symptoms:
                        matched_symptoms.append(eng_symptom)
                        idx = symptom_cols.index(eng_symptom)
                        symptom_vector[idx] = 1
        
        if len(matched_symptoms) == 0:
            return jsonify({
                'error': 'Hiç semptom tespit edilemedi. Lütfen daha detaylı yazın.',
                'matched_symptoms': [],
                'symptom_count': 0
            })
        
        # Model tahmini
        model = model_data['model']
        prediction = model.predict([symptom_vector])[0]
        prediction_proba = model.predict_proba([symptom_vector])[0]
        
        # Semptom bazlı güven hesaplama
        symptom_count = len(matched_symptoms)
        max_symptoms = 10  # Maksimum beklenen semptom sayısı
        
        # En yüksek olasılıklar
        classes = model.classes_
        top_indices = np.argsort(prediction_proba)[::-1][:5]
        
        predictions = []
        for i in top_indices:
            disease = classes[i]
            base_prob = prediction_proba[i]
            
            # Semptom bazlı güven hesaplama
            # Daha fazla semptom = daha yüksek güven
            symptom_confidence = min(100, (symptom_count / max_symptoms) * 100)
            adjusted_confidence = (base_prob * 100) + (symptom_confidence * 0.3)
            adjusted_confidence = min(100, adjusted_confidence)
            
            disease_tr = get_turkish_disease_name(disease)
            
            predictions.append({
                'disease': str(disease),
                'disease_tr': str(disease_tr),
                'confidence': round(float(adjusted_confidence), 1),
                'base_ml_confidence': round(float(base_prob * 100), 1),
                'symptom_boost': round(float(symptom_confidence * 0.3), 1),
                'matching_symptoms': symptom_count,  # Eşleşen semptom sayısı
                'total_user_symptoms': symptom_count  # Kullanıcının toplam semptom sayısı
            })
        
        # Ana sonuç
        main_disease = str(prediction)
        main_confidence = float(predictions[0]['confidence']) if predictions else 0.0
        main_disease_tr = str(get_turkish_disease_name(prediction))
        
        # Düşük güven kontrolü ve Türkçe soru (güven eşiği %50'ye düşürüldü)
        needs_more_info = main_confidence < 50 or symptom_count < 2
        follow_up_questions = []
        question_type = "normal"
        
        if needs_more_info:
            # Önce ayırıcı tanı soruları dene
            differential_qs = get_differential_questions(predictions, matched_symptoms)
            
            if differential_qs:  # Ayırıcı sorular bulunduysa
                follow_up_questions = [q['question'] for q in differential_qs]
                question_type = "differential"
            else:  # Ayırıcı soru yoksa normal kategori soruları
                normal_qs = get_follow_up_questions(prediction, matched_symptoms)
                follow_up_questions = normal_qs
                question_type = "categorical"
        
        return jsonify({
            'recommended_disease': main_disease_tr,
            'recommended_disease_en': main_disease,
            'confidence': round(main_confidence, 1),
            'predictions': predictions,
            'matched_symptoms': [str(s) for s in matched_symptoms],
            'symptom_count': len(matched_symptoms),
            'needs_more_info': bool(needs_more_info),
            'follow_up_questions': [str(q) for q in (follow_up_questions or [])],
            'question_type': question_type,
            'confidence_explanation': {
                'symptom_based': True,
                'symptom_count': int(symptom_count),
                'confidence_boost': f"Semptom sayısı ({symptom_count}) bazlı güven artışı uygulandı"
            }
        })
        
    except Exception as e:
        return jsonify({'error': f'Analiz hatası: {str(e)}'})

@app.route('/test_symptoms', methods=['POST'])
def test_symptoms():
    """Semptom testi"""
    try:
        data = request.get_json()
        symptoms_text = data.get('symptoms', '').strip()
        
        if not symptoms_text:
            return jsonify({'error': 'Semptom metni boş'})
        
        # Semptom eşleştirme
        mapping = create_comprehensive_symptom_mapping()
        text_lower = symptoms_text.lower()
        
        matched_symptoms = []
        for turkish_phrases, english_symptoms in mapping.items():
            if turkish_phrases in text_lower:
                for eng_symptom in english_symptoms:
                    if eng_symptom not in matched_symptoms:
                        matched_symptoms.append(eng_symptom)
        
        return jsonify({
            'total_matches': len(matched_symptoms),
            'matched_symptoms': matched_symptoms,
            'symptom_scores': {symptom: 100 for symptom in matched_symptoms}
        })
        
    except Exception as e:
        return jsonify({'error': f'Test hatası: {str(e)}'})

@app.route('/answer_question', methods=['POST'])
def answer_question():
    """Evet/Hayır sorusuna verilen cevabı işle - 7 soruya kadar veya %50 güvene kadar devam et"""
    try:
        data = request.get_json()
        answer = data.get('answer', '').lower()  # 'yes' veya 'no'
        question = data.get('question', '')
        current_symptoms = data.get('current_symptoms', '')
        question_count = data.get('question_count', 0)  # Soru sayacı
        
        print(f"DEBUG: answer_question çağrıldı")
        print(f"DEBUG: Cevap: {answer}")
        print(f"DEBUG: Soru: {question}")
        print(f"DEBUG: Mevcut semptomlar: {current_symptoms}")
        print(f"DEBUG: Mevcut soru sayısı: {question_count}")
        
        if not question or not answer:
            return jsonify({'error': 'Soru ve cevap gerekli'})
        
        # Soru sayısını artır
        question_count += 1
        print(f"DEBUG: Yeni soru sayısı: {question_count}")
        
        # Evet cevabına göre dataset semptomu arka planda ekle
        added_symptoms = []
        all_symptoms = current_symptoms
        
        if answer in ['yes', 'evet', 'e', 'y']:
            print(f"DEBUG: EVET cevabı alındı, dataset semptomu ekleniyor")
            dataset_symptoms = map_question_to_dataset_symptoms(question)
            print(f"DEBUG: Dataset semptomları: {dataset_symptoms}")
            added_symptoms = dataset_symptoms
            
            # Mevcut semptomlarla yeni semptomu birleştir (arka planda)
            if dataset_symptoms:
                if all_symptoms:
                    all_symptoms += ", " + ", ".join(dataset_symptoms)
                else:
                    all_symptoms = ", ".join(dataset_symptoms)
                
                print(f"DEBUG: Tüm semptomlar (arka plan): '{all_symptoms}'")
        else:
            print(f"DEBUG: HAYIR cevabı alındı, semptom eklenmeyecek")
        
        # Her durumda analiz yap (EVET ise yeni semptomlarla, HAYIR ise mevcut semptomlarla)
        analysis_result = None
        max_confidence = 0
        
        if all_symptoms.strip():  # Sadece semptom varsa analiz yap
            analysis_result = analyze_symptoms_internal(all_symptoms)
            
            # Güven eşiği kontrolü (%50)
            if analysis_result.get('predictions'):
                max_confidence = max([pred.get('confidence', 0) for pred in analysis_result['predictions']])
            
            print(f"DEBUG: En yüksek güven: {max_confidence}%")
        
        # Ana response verisi hazırla
        response_data = {
            'success': True,
            'background_symptoms': all_symptoms,
            'added_symptoms': added_symptoms,
            'question_answered': question,
            'question_count': question_count,
            'max_confidence': float(max_confidence),
            'questions_completed': bool(question_count >= 7),
            'confidence_threshold_reached': bool(max_confidence >= 50)
        }
        
        # Analiz sonucu varsa ekle
        if analysis_result:
            response_data['analysis_result'] = analysis_result
        
        # Devam etmeli mi kontrol et: 7 sorudan az VE güven %50'den az
        should_continue_questions = question_count < 7 and max_confidence < 50 and all_symptoms.strip()
        
        if should_continue_questions:
            print(f"DEBUG: Soru sorma devam edecek (sayı: {question_count}/7, güven: {max_confidence}%)")
            
            # Yeni soru üret
            new_questions = []
            if analysis_result and analysis_result.get('predictions'):
                matched_symptoms = analysis_result.get('matched_symptoms', [])
                predictions = analysis_result.get('predictions', [])
                
                # Önce ayırıcı tanı soruları dene
                differential_qs = get_differential_questions(predictions, matched_symptoms)
                
                if differential_qs:  # Ayırıcı sorular bulunduysa
                    new_questions = [q['question'] for q in differential_qs[:3]]  # En fazla 3 soru
                    response_data['question_type'] = "differential"
                    print(f"DEBUG: Ayırıcı tanı soruları bulundu: {len(new_questions)} adet")
                else:  # Ayırıcı soru yoksa normal kategori soruları
                    if predictions:
                        normal_qs = get_follow_up_questions(predictions[0]['disease'], matched_symptoms)
                        new_questions = normal_qs[:3]  # En fazla 3 soru
                        print(f"DEBUG: Normal takip soruları bulundu: {len(new_questions)} adet")
                    response_data['question_type'] = "categorical"
            
            response_data['next_questions'] = new_questions
            response_data['needs_more_info'] = bool(len(new_questions) > 0)
            
            if len(new_questions) == 0:
                print(f"DEBUG: Yeni soru bulunamadı, soru sorma bitiyor")
        else:
            print(f"DEBUG: Soru sorma bitti - sebep: soru sayısı={question_count}/7, güven={max_confidence}%, semptom var={bool(all_symptoms.strip())}")
            response_data['next_questions'] = []
            response_data['needs_more_info'] = bool(False)
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"DEBUG: answer_question hatası: {str(e)}")
        return jsonify({'error': f'Soru cevaplama hatası: {str(e)}'})

def map_question_to_dataset_symptoms(question):
    """Sorudan direkt dataset semptomlarına eşleştirme (ProProject 1 tarzı)"""
    print(f"DEBUG: Dataset semptom eşleştirme - soru: '{question}'")
    # Türkçe karakterler için özel lower() işlemi
    question_lower = question.replace('İ', 'i').replace('I', 'ı').lower()
    print(f"DEBUG: Lower case yapılmış soru: '{question_lower}'")
    
    # Dataset semptomlara direkt eşleştirme
    dataset_symptom_map = {
        # Sindirim sistemi - DİREKT DATASET SEMPTOMLARı
        'bulantı': ['nausea'],
        'bulantım var': ['nausea'],
        'midem bulanıyor': ['nausea'],
        'kusma': ['vomiting'],
        'kusuyorum': ['vomiting'],
        'kusmak istiyorum': ['nausea'],
        'mide ağrısı': ['stomach pain'],
        'karın ağrısı': ['abdominal pain'],
        'ishal': ['diarrhea'],
        'kabızlık': ['constipation'],
        
        # Solunum sistemi
        'öksürük': ['cough'],
        'kuru öksürük': ['dry cough'],
        'balgamlı öksürük': ['mucoid sputum'],
        'nefes darlığı': ['breathlessness'],
        'hırıltı': ['wheezing'],
        'boğaz ağrısı': ['throat irritation'],
        
        # Ağrı sistemi
        'baş ağrısı': ['headache'],
        'göğüs ağrısı': ['chest pain'],
        'sırt ağrısı': ['back pain'],
        'boyun ağrısı': ['neck pain'],
        'eklem ağrısı': ['joint pain'],
        'kas ağrısı': ['muscle pain'],
        
        # Genel belirtiler
        'ateş': ['high fever'],
        'yüksek ateş': ['high fever'],
        'üşüme': ['chills'],
        'titreme': ['shivering'],
        'yorgunluk': ['fatigue'],
        'halsizlik': ['weakness'],
        'baş dönmesi': ['dizziness'],
        'terleme': ['sweating'],
        
        # Cilt
        'döküntü': ['skin rash'],
        'kaşıntı': ['itching'],
        'kızarıklık': ['redness of skin'],
        'şişlik': ['swelling of lymph nodes'],
        
        # Özel durumlar
        'uykusuzluk': ['restlessness'],
        'iştahsızlık': ['loss of appetite'],
        'iştahsızlığınız': ['loss of appetite'],
        'iştah': ['loss of appetite'],
        'kilo kaybı': ['weight loss'],
        'gece terlemesi': ['sweating'],
        'gece terleme': ['sweating']
    }
    
    detected_symptoms = []
    
    # Doğrudan eşleştirme ara
    for keyword, symptoms in dataset_symptom_map.items():
        if keyword in question_lower:
            detected_symptoms.extend(symptoms)
            print(f"DEBUG: '{keyword}' bulundu -> {symptoms}")
    
    # Tekrarları kaldır
    result = list(set(detected_symptoms))
    print(f"DEBUG: Dataset semptom sonucu: {result}")
    return result

def analyze_symptoms_internal(symptoms_text):
    """İç analiz fonksiyonu - tekrar analiz için"""
    try:
        if not symptoms_text or not symptoms_text.strip():
            return {'error': 'Semptom metni boş'}
        
        print(f"DEBUG: analyze_symptoms_internal gelen text: '{symptoms_text}'")
        
        # Eğer gelen text İngilizce semptom listesi ise (virgülle ayrılmış), 
        # hem Türkçe hemde İngilizce kısımları eşleştir
        text_lower = symptoms_text.lower()
        if ',' in symptoms_text:
            # Karışık liste - hem Türkçe hem İngilizce olabilir
            print(f"DEBUG: Karışık semptom listesi algılandı")
            parts = [s.strip() for s in symptoms_text.split(',') if s.strip()]
            
            matched_symptoms = []
            mapping = create_comprehensive_symptom_mapping()
            
            for part in parts:
                part_lower = part.lower()
                print(f"DEBUG: Part işleniyor: '{part}'")
                
                # Eğer İngilizce semptom gibi görünüyorsa (Türkçe karakter yok) direkt ekle
                if not any(char in 'çğıöşü' for char in part_lower):
                    # Dataset semptomunu direkt ekle
                    if part_lower not in matched_symptoms:
                        matched_symptoms.append(part_lower)
                        print(f"DEBUG: İngilizce/Dataset semptom eklendi: {part_lower}")
                else:
                    # Türkçe kısmı için normal eşleştirme yap
                    for turkish_phrases, english_symptoms in mapping.items():
                        if turkish_phrases in part_lower:
                            for eng_symptom in english_symptoms:
                                if eng_symptom not in matched_symptoms:
                                    matched_symptoms.append(eng_symptom)
                                    print(f"DEBUG: Türkçe eşleştirme: {turkish_phrases} -> {eng_symptom}")
        else:
            # Sadece Türkçe metin - normal eşleştirme yap
            mapping = create_comprehensive_symptom_mapping()
            
            matched_symptoms = []
            for turkish_phrases, english_symptoms in mapping.items():
                if turkish_phrases in text_lower:
                    for eng_symptom in english_symptoms:
                        if eng_symptom not in matched_symptoms:
                            matched_symptoms.append(eng_symptom)
        
        print(f"DEBUG: Eşleşen semptomlar: {matched_symptoms}")
        
        if not matched_symptoms:
            return {'error': 'Semptom bulunamadı'}
        
        # Model tahminleri
        model = load_model()
        symptom_vector = create_symptom_vector(matched_symptoms)
        
        predictions = model.predict_proba([symptom_vector])[0]
        classes = model.classes_
        
        # Semptom sayısına göre güven artırma
        symptom_count = len(matched_symptoms)
        
        results = []
        for i, prob in enumerate(predictions):
            disease_en = classes[i]
            disease_tr = get_turkish_disease_name(disease_en)
            ml_confidence = prob * 100
            
            # Bu hastalığın dataset'teki tipik semptomlarını bul
            disease_symptoms = get_disease_typical_symptoms(disease_en)
            
            # Bizim semptomlarımızdan kaç tanesi bu hastalığa uyuyor
            our_symptoms_set = set(matched_symptoms)
            disease_symptoms_set = set(disease_symptoms)
            
            # Gerçek eşleşme hesaplama
            actually_matching = len(our_symptoms_set.intersection(disease_symptoms_set))
            non_matching = len(our_symptoms_set - disease_symptoms_set)
            total_disease_symptoms = len(disease_symptoms)
            
            print(f"DEBUG: {disease_en} - Bizim: {len(our_symptoms_set)}, Hastalık: {total_disease_symptoms}, Eşleşen: {actually_matching}, Uymazan: {non_matching}")
            
            # Boost hesaplama - YENİ BALANCED SYSTEM
            if total_disease_symptoms > 0:
                # Kullanıcının semptom kapsaması: bizim semptomlarımızdan kaçı karşılandı
                user_symptom_coverage = actually_matching / len(our_symptoms_set) if len(our_symptoms_set) > 0 else 0
                
                # Hastalığın semptom kapsaması: hastalığın semptomlarından kaçı yakalandı  
                disease_symptom_coverage = actually_matching / total_disease_symptoms if total_disease_symptoms > 0 else 0
                
                # İki coverage'ın minimum'unu al (en kısıtlayıcı olan)
                balanced_coverage = min(user_symptom_coverage, disease_symptom_coverage)
                
                # Balanced bonus hesaplama
                matching_bonus = balanced_coverage * 60  # Max %60 bonus
                
                print(f"DEBUG: {disease_en} - Kullanıcı kapsama: {user_symptom_coverage:.2f}, Hastalık kapsama: {disease_symptom_coverage:.2f}, Balanced: {balanced_coverage:.2f}")
                
                # Uymayanlar için çok hafif ceza (eski sistem)
                non_matching_penalty = (non_matching / total_disease_symptoms) * 60 * 0.02  # Max %1.2 ceza
                net_boost = matching_bonus - non_matching_penalty
            else:
                net_boost = 0
                balanced_coverage = 0
            
            # İlk confidence hesaplama
            boosted_confidence = min(ml_confidence + max(0, net_boost), 100)
            
            # Semptom sayısı bonusu - Fazla semptom yakalayan hastalıklara ekstra puan
            symptom_count_bonus = 0
            if actually_matching >= 4:  # 4 veya daha fazla semptom yakaladıysa
                # Her fazla semptom için güçlü bonus
                extra_symptoms = actually_matching - 3  # 3'ün üzerindeki semptomlar
                symptom_count_bonus = min(extra_symptoms * 3.0, 15.0)  # Her fazla semptom için %3, max %15
                boosted_confidence = min(boosted_confidence + symptom_count_bonus, 100)
                print(f"DEBUG: {disease_en} - {actually_matching} semptom yakaladı, +{symptom_count_bonus:.1f} bonus")
            
            if boosted_confidence > 10:  # Minimum %10 eşik
                results.append({
                    'disease': str(disease_en),
                    'disease_tr': str(disease_tr),
                    'confidence': round(boosted_confidence, 1),
                    'original_confidence': round(ml_confidence, 1),
                    'matching_symptoms': actually_matching,  # Gerçek eşleşen sayı
                    'expected_symptoms': total_disease_symptoms,  # Hastalığın toplam semptomu
                    'matching_ratio': round((actually_matching / total_disease_symptoms) * 100, 1) if total_disease_symptoms > 0 else 0,
                    'our_symptoms': len(our_symptoms_set),  # Bizim toplam semptomumuz
                    'symptom_boost': round(net_boost, 1),   # Net boost (bonus - ceza)
                    'bonus': round(matching_bonus, 1) if total_disease_symptoms > 0 else 0,  # Sadece bonus kısmı
                    'penalty': round(non_matching_penalty, 1) if total_disease_symptoms > 0 else 0,  # Sadece ceza kısmı
                    'symptom_count_bonus': round(symptom_count_bonus, 1)  # Semptom sayısı bonusu
                })
        
        # Güvene göre sırala
        results.sort(key=lambda x: x['confidence'], reverse=True)
        results = results[:5]  # Top 5
        
        # Ana hastalık bilgisi
        main_disease_tr = results[0]['disease_tr'] if results else 'Belirsiz'
        main_disease_en = results[0]['disease'] if results else 'Unknown'
        main_confidence = results[0]['confidence'] if results else 0
        
        return {
            'recommended_disease': main_disease_tr,
            'recommended_disease_en': main_disease_en,
            'confidence': main_confidence,
            'total_matches': len(matched_symptoms),
            'matched_symptoms': matched_symptoms,
            'predictions': results,
            'symptom_boost': sum([r.get('symptom_boost', 0) for r in results]) / len(results) if results else 0,  # Ortalama boost
            'symptom_count': len(matched_symptoms)
        }
        
    except Exception as e:
        print(f"DEBUG: Analiz hatası: {str(e)}")
        return {'error': f'Analiz hatası: {str(e)}'}

def create_symptom_vector(matched_symptoms):
    """Eşleşen semptomlardan feature vector oluştur"""
    try:
        global model_data
        if model_data is None:
            load_model()
            
        if model_data and 'model' in model_data:
            # Model data'sından symptom columns'ları al
            feature_names = model_data['symptom_columns']
            print(f"DEBUG: Feature names bulundu, toplam: {len(feature_names)}")
            
            symptom_vector = [0] * len(feature_names)
            
            matched_count = 0
            for i, feature in enumerate(feature_names):
                if feature in matched_symptoms:
                    symptom_vector[i] = 1
                    matched_count += 1
                    print(f"DEBUG: Semptom eşleşti: {feature}")
                    
            print(f"DEBUG: Vector oluşturuldu: {matched_count}/{len(feature_names)} semptom aktif")
            return symptom_vector
        else:
            print("DEBUG: Model data bulunamadı")
            return [0] * 377  # Varsayılan boyut
    except Exception as e:
        print(f"DEBUG: Vector oluşturma hatası: {str(e)}")
        return [0] * 377  # Varsayılan boyut

def map_question_to_symptoms(question):
    """Soruyu semptomlara çevir - Yeni sistem: Doğrudan semptom ekleme"""
    print(f"DEBUG: map_question_to_symptoms çağrıldı - soru: '{question}'")
    question_lower = question.lower()
    print(f"DEBUG: Küçük harfli soru: '{question_lower}'")
    
    # Doğrudan semptom eşleştirme sözlüğü
    direct_symptom_map = {
        # Ateş
        'ateş': 'fever',
        'yüksek ateş': 'high fever',
        '38.5': 'high fever',
        'ani başlayan': 'acute fever',
        
        # Ağrı
        'göğüs ağrı': 'chest pain',
        'keskin': 'sharp chest pain',
        'bıçak saplanır': 'sharp chest pain',
        'kol': 'radiating chest pain',
        'çene': 'jaw pain',
        'tek taraf': 'unilateral headache',
        'karın ağrı': 'abdominal pain',
        'aç karn': 'epigastric pain',
        'gece uyandıran': 'nocturnal pain',
        'ağırlık hissi': 'chest heaviness',
        'kas ağrı': 'muscle pain',
        'eklem ağrı': 'joint pain',
        
        # Solunum
        'nefes darlığı': 'shortness of breath',
        'hırıltı': 'wheezing',
        'gece nefes': 'nocturnal dyspnea',
        'balgam': 'sputum production',
        'sarı-yeşil': 'purulent sputum',
        'burun tıkanık': 'nasal congestion',
        
        # Sindirim
        'bulantı': 'nausea',
        'kusma': 'vomiting',
        'ekşi su': 'acid regurgitation',
        'yanma': 'heartburn',
        'yemek': 'pain relief with food',
        'mide': 'gastric pain',
        
        # Nörolojik
        'ışık': 'photophobia',
        'ses hassas': 'phonophobia',
        'baş döndür': 'dizziness',
        'görme': 'visual disturbance',
        
        # Genel
        'yorgun': 'fatigue',
        'halsiz': 'malaise',
        'iştah': 'loss of appetite',
        'kilo': 'weight loss',
        'uyu': 'insomnia',
        'terleme': 'sweating',
        'soğuk ter': 'cold sweating',
        'gece ter': 'night sweats',
        'şiş': 'swelling',
        'döküntü': 'skin rash',
        'ses kısık': 'hoarseness'
    }
    
    # Sorudaki anahtar kelimeleri bul ve semptoma çevir
    detected_symptoms = []
    
    for keyword, symptom in direct_symptom_map.items():
        if keyword in question_lower:
            detected_symptoms.append(symptom)
    
    # Özel durumlar
    if 'pozisyon' in question_lower and 'yat' in question_lower:
        detected_symptoms.append('postural symptoms')
    
    if 'eğil' in question_lower:
        detected_symptoms.append('postural headache')
        
    if 'allerjen' in question_lower or 'soğuk hava' in question_lower:
        detected_symptoms.append('exercise induced dyspnea')
    
    if 'yüz' in question_lower and 'şiş' in question_lower:
        detected_symptoms.append('facial swelling')
    
    # Tekrarları kaldır
    result = list(set(detected_symptoms))
    print(f"DEBUG: map_question_to_symptoms sonucu: {result}")
    return result

def get_turkish_symptom_name(english_symptom):
    """İngilizce semptom adını Türkçeye çevir"""
    symptom_translations = {
        'fever': 'ateş',
        'high fever': 'yüksek ateş',
        'acute fever': 'ani başlayan ateş',
        'chest pain': 'göğüs ağrısı',
        'sharp chest pain': 'keskin göğüs ağrısı',
        'radiating chest pain': 'yayılan göğüs ağrısı',
        'chest heaviness': 'göğüste ağırlık hissi',
        'jaw pain': 'çene ağrısı',
        'unilateral headache': 'tek taraflı baş ağrısı',
        'abdominal pain': 'karın ağrısı',
        'epigastric pain': 'mide ağrısı',
        'nocturnal pain': 'gece ağrısı',
        'muscle pain': 'kas ağrısı',
        'joint pain': 'eklem ağrısı',
        'shortness of breath': 'nefes darlığı',
        'nocturnal dyspnea': 'gece nefes darlığı',
        'exercise induced dyspnea': 'eforla artan nefes darlığı',
        'wheezing': 'hırıltı',
        'sputum production': 'balgam çıkarma',
        'purulent sputum': 'sarı-yeşil balgam',
        'nasal congestion': 'burun tıkanıklığı',
        'nausea': 'bulantı',
        'vomiting': 'kusma',
        'acid regurgitation': 'ekşi su gelişi',
        'heartburn': 'mide yanması',
        'pain relief with food': 'yemekle geçen ağrı',
        'gastric pain': 'mide ağrısı',
        'photophobia': 'ışığa hassasiyet',
        'phonophobia': 'sese hassasiyet',
        'dizziness': 'baş dönmesi',
        'visual disturbance': 'görme bozukluğu',
        'fatigue': 'yorgunluk',
        'malaise': 'halsizlik',
        'loss of appetite': 'iştahsızlık',
        'weight loss': 'kilo kaybı',
        'insomnia': 'uykusuzluk',
        'sweating': 'terleme',
        'cold sweating': 'soğuk terleme',
        'night sweats': 'gece terlemesi',
        'swelling': 'şişlik',
        'facial swelling': 'yüz şişliği',
        'skin rash': 'cilt döküntüsü',
        'hoarseness': 'ses kısıklığı',
        'postural symptoms': 'pozisyonla ilgili belirtiler',
        'postural headache': 'pozisyonla artan baş ağrısı'
    }
    
    return symptom_translations.get(english_symptom, english_symptom)
    """Soruyu semptomlara çevir - Yeni sistem: Doğrudan semptom ekleme"""
    question_lower = question.lower()
    
    # Doğrudan semptom eşleştirme sözlüğü
    direct_symptom_map = {
        # Ateş
        'ateş': 'fever',
        'yüksek ateş': 'high fever',
        '38.5': 'high fever',
        'ani başlayan': 'acute fever',
        
        # Ağrı
        'göğüs ağrı': 'chest pain',
        'keskin': 'sharp chest pain',
        'bıçak saplanır': 'sharp chest pain',
        'kol': 'radiating chest pain',
        'çene': 'jaw pain',
        'tek taraf': 'unilateral headache',
        'karın ağrı': 'abdominal pain',
        'aç karn': 'epigastric pain',
        'gece uyandıran': 'nocturnal pain',
        'ağırlık hissi': 'chest heaviness',
        'kas ağrı': 'muscle pain',
        'eklem ağrı': 'joint pain',
        
        # Solunum
        'nefes darlığı': 'shortness of breath',
        'hırıltı': 'wheezing',
        'gece nefes': 'nocturnal dyspnea',
        'balgam': 'sputum production',
        'sarı-yeşil': 'purulent sputum',
        'burun tıkanık': 'nasal congestion',
        
        # Sindirim
        'bulantı': 'nausea',
        'kusma': 'vomiting',
        'ekşi su': 'acid regurgitation',
        'yanma': 'heartburn',
        'yemek': 'pain relief with food',
        'mide': 'gastric pain',
        
        # Nörolojik
        'ışık': 'photophobia',
        'ses hassas': 'phonophobia',
        'baş döndür': 'dizziness',
        'görme': 'visual disturbance',
        
        # Genel
        'yorgun': 'fatigue',
        'halsiz': 'malaise',
        'iştah': 'loss of appetite',
        'kilo': 'weight loss',
        'uyu': 'insomnia',
        'terleme': 'sweating',
        'soğuk ter': 'cold sweating',
        'gece ter': 'night sweats',
        'şiş': 'swelling',
        'döküntü': 'skin rash',
        'ses kısık': 'hoarseness'
    }
    
    # Sorudaki anahtar kelimeleri bul ve semptoma çevir
    detected_symptoms = []
    
    for keyword, symptom in direct_symptom_map.items():
        if keyword in question_lower:
            detected_symptoms.append(symptom)
    
    # Özel durumlar
    if 'pozisyon' in question_lower and 'yat' in question_lower:
        detected_symptoms.append('postural symptoms')
    
    if 'eğil' in question_lower:
        detected_symptoms.append('postural headache')
        
    if 'allerjen' in question_lower or 'soğuk hava' in question_lower:
        detected_symptoms.append('exercise induced dyspnea')
    
    if 'yüz' in question_lower and 'şiş' in question_lower:
        detected_symptoms.append('facial swelling')
    
    # Tekrarları kaldır
    return list(set(detected_symptoms))

@app.route('/model_info')
def model_info():
    """Model bilgileri"""
    try:
        if not model_data:
            return jsonify({'error': 'Model yüklenmedi'})
        
        return jsonify({
            'test_accuracy': model_data.get('test_accuracy', 0),
            'cv_score': model_data.get('test_accuracy', 0),  # Basit modelde CV yok
            'total_symptoms': model_data.get('total_symptoms', 0),
            'total_diseases': model_data.get('total_diseases', 0),
            'version': model_data.get('version', 'N/A'),
            'model_type': model_data.get('model_type', 'N/A')
        })
        
    except Exception as e:
        return jsonify({'error': f'Model bilgisi alınamadı: {str(e)}'})

if __name__ == '__main__':
    print("🚀 ProProject 3 Flask Uygulaması Başlıyor...")
    
    # Model yükle
    model_result = load_model()
    if model_result:
        print("✅ Model hazır!")
    
    # Cache yükle
    cache_result = load_disease_symptom_cache()
    if cache_result:
        print("✅ Hastalık-semptom cache'i hazır!")
        
    print("\n🌐 Web arayüzü çalışıyor:")
    print("   http://localhost:5000")
    print("\n📱 Kullanım:")
    print("   - Web arayüzünden semptomlarınızı yazın")
    print("   - AI analizi sonucunu görün")
    print("\n⏹️  Durdurmak için: Ctrl+C")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
