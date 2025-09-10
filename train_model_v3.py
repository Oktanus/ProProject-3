import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import CountVectorizer
import pickle
import warnings
import os
import re
warnings.filterwarnings('ignore')

# Türkçe NLP için gelişmiş kütüphaneleri import etmeye çalışalım
try:
    import stanza
    STANZA_AVAILABLE = True
    print("Stanza kütüphanesi bulundu - gelişmiş Türkçe NLP kullanılacak")
except ImportError:
    STANZA_AVAILABLE = False
    print("Stanza bulunamadı - temel NLP kullanılacak")

# Temel Türkçe stopwords
TR_STOPWORDS = {
    "ve", "ile", "de", "da", "mi", "mı", "mu", "mü", "gibi", "çok", "az", "bir", "bu", "şu", "o",
    "çünkü", "fakat", "ancak", "veya", "ya", "yani", "ki", "için", "sonra", "önce", "daha", "en",
    "ben", "sen", "o", "biz", "siz", "onlar", "var", "yok", "değil", "ama", "hem", "ya da", "olan",
    "iken", "ise", "eğer", "nasıl", "neden", "ne", "hangi", "kim", "nereden", "nereye", "kadar"
}

class TurkishNLPProcessor:
    def __init__(self):
        self.stanza_nlp = None
        
        # Stanza modelini initialize et
        if STANZA_AVAILABLE:
            try:
                stanza.download('tr', verbose=False)
                self.stanza_nlp = stanza.Pipeline('tr', processors='tokenize,pos,lemma', verbose=False, use_gpu=False)
                print("Stanza Türkçe modeli başarıyla yüklendi")
            except Exception as e:
                print(f"Stanza yüklenemedi: {e}")
                self.stanza_nlp = None

    def normalize_text(self, text: str) -> str:
        """Metni normalize et"""
        if not text:
            return ""
        
        text = text.lower().strip()
        text = re.sub(r'[^\w\sçğıöşüÇĞIİÖŞÜ]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def tokenize_and_lemmatize(self, text: str) -> list:
        """Metni tokenize et ve lemmatize et"""
        if not text:
            return []
        
        text = self.normalize_text(text)
        
        if self.stanza_nlp:
            try:
                doc = self.stanza_nlp(text)
                tokens = []
                for sent in doc.sentences:
                    for word in sent.words:
                        lemma = word.lemma if word.lemma else word.text
                        if len(lemma) > 1 and lemma not in TR_STOPWORDS:
                            tokens.append(lemma)
                return tokens
            except Exception as e:
                print(f"Stanza lemmatization hatası: {e}")
        
        tokens = [t for t in re.split(r'\s+', text) if t and len(t) > 1 and t not in TR_STOPWORDS]
        return tokens

# Global NLP processor
nlp_processor = TurkishNLPProcessor()

# SEMPTOM EŞLEŞTİRME SÖZLÜĞÜ - ProProject 3 format için güncellenmiş
SYMPTOM_MAPPING = {
    # Genel semptomlar
    "itching": ["kaşıntı", "kaşınma", "kaşınıyor", "kaşıntım var"],
    "skin_rash": ["döküntü", "cilt döküntüsü", "deri döküntüsü", "kızarıklık"],
    "nodal_skin_eruptions": ["ciltte çıkıntılar", "cilt kabarıklıkları", "deri çıkıntıları"],
    "continuous_sneezing": ["sürekli hapşırık", "hapşırma", "hapşırıyorum", "hapşırık"],
    "shivering": ["titreme", "üşüme", "titriyorum", "titriyor"],
    "chills": ["üşüme nöbeti", "ürperme", "üşüyorum"],
    "joint_pain": ["eklem ağrısı", "eklem ağrı", "eklemler ağrıyor", "artralji"],
    "stomach_pain": ["mide ağrısı", "karın ağrısı", "midem ağrıyor"],
    "acidity": ["asit", "mide asidi", "ekşi su", "asitli"],
    "ulcers_on_tongue": ["dil yarası", "dilde yara", "aft"],
    "muscle_wasting": ["kas erimesi", "kas kaybı", "zayıflama"],
    "vomiting": ["kusma", "kusmuk", "kusuyorum"],
    "burning_micturition": ["idrar yaparken yanma", "işeme yanması"],
    "spotting_urination": ["lekeli idrar", "kanlı idrar"],
    "fatigue": ["yorgunluk", "halsizlik", "bitkinlik", "yorgun"],
    "weight_gain": ["kilo alımı", "şişmanlama", "kilo alma"],
    "anxiety": ["kaygı", "endişe", "gerginlik", "kaygılı", "endişeli"],
    "cold_hands_and_feets": ["soğuk el ayak", "el ayak üşümesi"],
    "mood_swings": ["ruh hali değişimleri", "sinirlilik"],
    "weight_loss": ["kilo kaybı", "zayıflama", "kilo verme"],
    "restlessness": ["huzursuzluk", "rahat duramama"],
    "lethargy": ["uyuşukluk", "durgunluk", "tembellik"],
    "patches_in_throat": ["boğazda lekeler", "boğaz lekeleri"],
    "irregular_sugar_level": ["şeker düzensizliği", "kan şekeri"],
    "cough": ["öksürük", "öksür", "öksürüyorum"],
    "high_fever": ["yüksek ateş", "ateş", "hararet"],
    "sunken_eyes": ["çökük gözler", "gözlerde çöküklük"],
    "breathlessness": ["nefes darlığı", "nefes alamama", "soluk darlığı"],
    "sweating": ["terleme", "aşırı terleme", "ter"],
    "dehydration": ["susuzluk", "su kaybı", "kuruluk"],
    "indigestion": ["sindirim bozukluğu", "hazımsızlık"],
    "headache": ["baş ağrısı", "başağrı", "başım ağrıyor"],
    "yellowish_skin": ["sarı renk", "sarılık", "ikter"],
    "dark_urine": ["koyu idrar", "kahverengi idrar"],
    "nausea": ["bulantı", "mide bulantısı", "bulantım var"],
    "loss_of_appetite": ["iştahsızlık", "iştah kaybı", "yemek istememe"],
    "pain_behind_the_eyes": ["göz arkası ağrı", "göz arkasında ağrı"],
    "back_pain": ["bel ağrısı", "sırt ağrısı", "belim ağrıyor"],
    "constipation": ["kabızlık", "konstipasyon", "tuvalete çıkamama"],
    "abdominal_pain": ["karın ağrısı", "batın ağrısı"],
    "diarrhoea": ["ishal", "diyare", "sulu dışkı"],
    "mild_fever": ["hafif ateş", "düşük ateş"],
    "yellow_urine": ["sarı idrar", "sarımsı idrar"],
    "yellowing_of_eyes": ["gözlerin sarı", "göz sarılığı"],
    "acute_liver_failure": ["karaciğer yetmezliği", "karaciğer sorunu"],
    "fluid_overload": ["sıvı fazlalığı", "ödem"],
    "swelling_of_stomach": ["karın şişmesi", "karın distansiyonu"],
    "swelled_lymph_nodes": ["şişmiş lenf bezleri", "lenf düğümü"],
    "malaise": ["genel rahatsızlık", "kendini kötü hissetme"],
    "blurred_and_distorted_vision": ["bulanık görme", "görme bozukluğu"],
    "phlegm": ["balgam", "tükrük", "balgamlı"],
    "throat_irritation": ["boğaz tahrişi", "boğaz yanması"],
    "redness_of_eyes": ["göz kızarıklığı", "kızarmış gözler"],
    "sinus_pressure": ["sinüs baskısı", "sinüs ağrısı"],
    "runny_nose": ["burun akıntısı", "nezle"],
    "congestion": ["tıkanıklık", "burun tıkanıklığı"],
    "chest_pain": ["göğüs ağrısı", "göğüs ağrı", "göğsümde ağrı"],
    "weakness_in_limbs": ["uzuv zayıflığı", "kol bacak güçsüzlüğü"],
    "fast_heart_rate": ["hızlı kalp atışı", "taşikardi", "kalp çarpıntısı"],
    "pain_during_bowel_movements": ["dışkı yaparken ağrı", "defekasyon ağrısı"],
    "pain_in_anal_region": ["anüs ağrısı", "makat ağrısı"],
    "bloody_stool": ["kanlı dışkı", "dışkıda kan"],
    "irritation_in_anus": ["anüs tahrişi", "makat yanması"],
    "neck_pain": ["boyun ağrısı", "boynum ağrıyor"],
    "dizziness": ["baş dönmesi", "sersemlik", "vertigo"],
    "cramps": ["kramp", "kasılma", "spazm"],
    "bruising": ["morarma", "çürük", "ezik"],
    "obesity": ["obezite", "şişmanlık", "aşırı kilolu"],
    "swollen_legs": ["şişmiş bacaklar", "bacak ödemi"],
    "swollen_blood_vessels": ["şişmiş damarlar", "damar şişmesi"],
    "puffy_face_and_eyes": ["şişmiş yüz", "göz şişmesi"],
    "enlarged_thyroid": ["tiroid büyümesi", "guatr"],
    "brittle_nails": ["kırılgan tırnaklar", "tırnak kırılması"],
    "swollen_extremeties": ["uç organ şişmesi", "el ayak şişmesi"],
    "excessive_hunger": ["aşırı açlık", "çok yemek yeme"],
    "extra_marital_contacts": ["cinsel temas", "riskli ilişki"],
    "drying_and_tingling_lips": ["dudak kuruluğu", "dudak karıncalanması"],
    "slurred_speech": ["konuşma bozukluğu", "peltek konuşma"],
    "knee_pain": ["diz ağrısı", "dizim ağrıyor"],
    "hip_joint_pain": ["kalça ağrısı", "kalça eklem ağrısı"],
    "muscle_weakness": ["kas zayıflığı", "kas güçsüzlüğü"],
    "stiff_neck": ["boyun sertliği", "boyun kasılması"],
    "swelling_joints": ["eklem şişmesi", "şişmiş eklemler"],
    "movement_stiffness": ["hareket kısıtlılığı", "sertlik"],
    "spinning_movements": ["dönme hissi", "döner misin"],
    "loss_of_balance": ["denge kaybı", "dengesizlik"],
    "unsteadiness": ["dengesizlik", "sallanma"],
    "weakness_of_one_body_side": ["yarı felç", "tek taraf zayıflık"],
    "loss_of_smell": ["koku kaybı", "koklayamama"],
    "bladder_discomfort": ["mesane rahatsızlığı", "mesane sorunu"],
    "foul_smell_of_urine": ["idrar kokusu", "kötü idrar kokusu"],
    "continuous_feel_of_urine": ["sürekli idrar hissi", "idrar sıkışması"],
    "passage_of_gases": ["gaz çıkarma", "rüzgar"],
    "internal_itching": ["iç kaşıntı", "içten kaşıntı"],
    "toxic_look_typhos": ["hasta görünüm", "yorgun yüz"],
    "depression": ["depresyon", "üzüntü", "mutsuzluk"],
    "irritability": ["sinirlilik", "öfke", "asabilik"],
    "muscle_pain": ["kas ağrısı", "miyalji", "kas ağrı"],
    "altered_sensorium": ["bilinç bulanıklığı", "konfüzyon"],
    "red_spots_over_body": ["vücutta kızıl lekeler", "döküntü"],
    "belly_pain": ["karın ağrısı", "karın ağrı"],
    "abnormal_menstruation": ["düzensiz adet", "menstrüel bozukluk"],
    "dischromic_patches": ["renk değişimi", "leke"],
    "watering_from_eyes": ["gözyaşı", "gözden su gelme"],
    "increased_appetite": ["iştah artışı", "çok yemek yeme"],
    "polyuria": ["sık idrar", "çok idrar"],
    "family_history": ["aile öyküsü", "kalıtsal"],
    "mucoid_sputum": ["mukuslu balgam", "yapışkan balgam"],
    "rusty_sputum": ["paslanmış balgam", "kanlı balgam"],
    "lack_of_concentration": ["konsantrasyon eksikliği", "dikkat dağınıklığı"],
    "visual_disturbances": ["görme bozuklukları", "görme sorunu"],
    "receiving_blood_transfusion": ["kan nakli", "transfüzyon"],
    "receiving_unsterile_injections": ["steril olmayan enjeksiyon"],
    "coma": ["koma", "bilinçsizlik"],
    "stomach_bleeding": ["mide kanaması", "mide kanı"],
    "distention_of_abdomen": ["karın şişkinliği", "karın gerginliği"],
    "history_of_alcohol_consumption": ["alkol öyküsü", "alkol kullanımı"],
    "fluid_overload": ["sıvı yüklenmesi", "aşırı sıvı"],
    "blood_in_sputum": ["balgamda kan", "kanlı balgam"],
    "prominent_veins_on_calf": ["bacakta belirgin damarlar"],
    "palpitations": ["çarpıntı", "kalp çarpıntısı", "kalp çarpıyor"],
    "painful_walking": ["yürürken ağrı", "yürüme ağrısı"],
    "pus_filled_pimples": ["iltihaplı sivilce", "irinli sivilce"],
    "blackheads": ["siyah nokta", "comedone"],
    "scurring": ["yara izi", "skar"],
    "skin_peeling": ["deri soyulması", "kabuklanma"],
    "silver_like_dusting": ["gümüş rengi pul"],
    "small_dents_in_nails": ["tırnak çukuru", "tırnak deliği"],
    "inflammatory_nails": ["iltihaplı tırnak", "tırnak iltihabı"],
    "blister": ["su toplanması", "blister"],
    "red_sore_around_nose": ["burun çevresi yara", "burun kızarıklığı"],
    "yellow_crust_ooze": ["sarı kabuk", "sarı akıntı"],
    "prognosis": ["prognoz", "hastalık seyri"],
}

def enhanced_symptom_matching(user_input: str) -> dict:
    """
    Gelişmiş Türkçe->İngilizce semptom eşleştirme fonksiyonu
    """
    print(f"\n🔍 DEBUG: Gelen Türkçe metin: '{user_input}'")
    
    text = user_input.lower().strip()
    print(f"📝 Temizlenmiş metin: '{text}'")
    
    # NLP ile analiz
    processed_tokens = nlp_processor.tokenize_and_lemmatize(text)
    print(f"🧠 NLP tokens: {processed_tokens}")
    
    # Basit tokenizasyon
    simple_words = text.split()
    all_words = list(set(processed_tokens + simple_words))
    print(f"🔤 Tüm kelimeler: {all_words}")
    
    # Eşleşen semptomları bul
    matches = {}
    
    print(f"\n🎯 Semptom eşleştirme analizi:")
    print(f"📊 Toplam semptom türü sayısı: {len(SYMPTOM_MAPPING)}")
    
    eşleşme_sayısı = 0
    for eng_symptom, turkish_variants in SYMPTOM_MAPPING.items():
        found_matches = []
        max_score = 0
        
        for variant in turkish_variants:
            score = 0
            
            # Tam kelime eşleşmesi
            if variant in text:
                score = 100
                found_matches.append(f"'{variant}' (tam)")
            # Kelime bazlı eşleşme
            elif variant.split():
                variant_words = variant.split()
                matching_words = [w for w in variant_words if w in all_words]
                if len(matching_words) == len(variant_words) and len(variant_words) > 0:
                    score = 90
                    found_matches.append(f"'{variant}' (kelime)")
                elif len(matching_words) > 0:
                    score = 70 * (len(matching_words) / len(variant_words))
                    if score > 50:
                        found_matches.append(f"'{variant}' (kısmi: {len(matching_words)}/{len(variant_words)})")
            
            max_score = max(max_score, score)
        
        if max_score > 60:
            matches[eng_symptom] = max_score
            eşleşme_sayısı += 1
            print(f"  ✅ {eng_symptom} → {found_matches} (Score: {max_score:.1f})")
    
    print(f"\n📈 SONUÇ: {eşleşme_sayısı} semptom eşleşmesi bulundu")
    print(f"🎯 Eşleşen semptomlar: {list(matches.keys())}")
    
    return matches

def load_and_prepare_data():
    """ProProject 3 dataset'ini yükle ve hazırla"""
    print("📊 ProProject 3 dataset'i yükleniyor...")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    
    try:
        df = pd.read_csv(dataset_path)
        print(f"✅ Dataset yüklendi: {len(df)} satır, {len(df.columns)} sütun")
        print(f"📝 Sütunlar: {df.columns.tolist()}")
        
        # Dataset yapısını analiz et
        print(f"\n📈 Dataset Analizi:")
        print(f"   - Toplam veri: {len(df)} satır")
        if 'disease' in df.columns:
            print(f"   - Toplam hastalık: {df['disease'].nunique()}")
            print(f"   - En sık hastalıklar:")
            top_diseases = df['disease'].value_counts().head()
            for disease, count in top_diseases.items():
                print(f"     * {disease}: {count} vaka")
        
        return df
        
    except Exception as e:
        print(f"❌ Dataset yüklenemedi: {e}")
        return None

def prepare_features_and_labels(df):
    """Features ve labels hazırla"""
    print("\n🔧 Features ve labels hazırlanıyor...")
    
    # Semptomları virgülle ayır ve tüm unique semptomları bul
    all_symptoms = set()
    symptom_lists = []
    
    for idx, row in df.iterrows():
        if pd.notna(row['symptoms']):
            symptoms = [s.strip() for s in str(row['symptoms']).split(',')]
            symptom_lists.append(symptoms)
            all_symptoms.update(symptoms)
        else:
            symptom_lists.append([])
    
    all_symptoms = sorted(list(all_symptoms))
    print(f"📊 Toplam unique semptom: {len(all_symptoms)}")
    print(f"🔤 Örnek semptomlar: {all_symptoms[:10]}")
    
    # Binary matrix oluştur
    X_binary = []
    for symptoms in symptom_lists:
        binary_vector = [1 if symptom in symptoms else 0 for symptom in all_symptoms]
        X_binary.append(binary_vector)
    
    X = pd.DataFrame(X_binary, columns=all_symptoms)
    y = df['disease']
    
    print(f"✅ Binary matrix hazırlandı: {X.shape}")
    print(f"📋 Label sayısı: {len(y)}")
    
    return X, y, all_symptoms

def train_optimized_model(X, y, all_symptoms):
    """Optimized model eğitimi - overfitting önlemeli"""
    print("\n🚀 Optimized Random Forest modeli eğitiliyor...")
    
    # Label encoding
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Train-test split - %30 test data
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    print(f"📊 Eğitim verisi: {X_train.shape}")
    print(f"📊 Test verisi: {X_test.shape}")
    
    # ANTI-OVERFITTING PARAMETRELERİ
    print("\n🛡️ ANTI-OVERFITTING MOD AKTİF")
    print("Parametreler:")
    print("  - n_estimators: 100 (balanced)")
    print("  - max_depth: 15 (moderate depth)")
    print("  - min_samples_split: 10 (anti-overfit)")
    print("  - min_samples_leaf: 5 (generalization)")
    print("  - max_features: 'sqrt' (feature subsampling)")
    print("  - ccp_alpha: 0.01 (pruning)")
    
    model = RandomForestClassifier(
        n_estimators=100,           # Balanced tree count
        max_depth=15,               # Moderate depth
        min_samples_split=10,       # Anti-overfitting
        min_samples_leaf=5,         # Better generalization
        max_features='sqrt',        # Feature subsampling
        bootstrap=True,
        oob_score=True,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        ccp_alpha=0.01,            # Pruning for generalization
        verbose=1
    )
    
    # Cross-validation ile model performansını ölç
    print("\n📈 Cross-validation ile model değerlendiriliyor...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"🎯 5-fold CV skorları: {cv_scores}")
    print(f"📊 Ortalama CV skoru: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Model eğitimi
    print("\n🔥 Model eğitimi başladı...")
    import time
    start_time = time.time()
    
    model.fit(X_train, y_train)
    
    end_time = time.time()
    training_time = end_time - start_time
    print(f"✅ Eğitim tamamlandı! Süre: {training_time:.1f} saniye")
    
    # Model değerlendirmesi
    print("\n📈 Model performansı değerlendiriliyor...")
    
    # Train accuracy
    train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    print(f"🏋️ Train accuracy: {train_accuracy:.4f}")
    
    # Test accuracy
    test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_pred)
    print(f"🎯 Test accuracy: {test_accuracy:.4f}")
    
    # OOB Score
    if hasattr(model, 'oob_score_'):
        print(f"📊 OOB score: {model.oob_score_:.4f}")
    
    # Overfitting kontrolü
    overfitting_gap = train_accuracy - test_accuracy
    print(f"\n🔍 Overfitting Analizi:")
    print(f"   📉 Train-Test Gap: {overfitting_gap:.4f}")
    
    if overfitting_gap > 0.1:
        print(f"   ⚠️  UYARI: Overfitting tespit edildi! (Gap > 0.1)")
        print(f"   💡 Öneriler: Model complexity azaltılabilir")
    elif overfitting_gap > 0.05:
        print(f"   🟡 Hafif overfitting var (Gap > 0.05)")
    else:
        print(f"   ✅ Model iyi generalize ediyor!")
    
    # Feature importance
    feature_importance = model.feature_importances_
    top_features_idx = np.argsort(feature_importance)[-15:][::-1]
    
    print(f"\n🎯 EN ÖNEMLİ 15 SEMPTOM:")
    for i, idx in enumerate(top_features_idx):
        symptom_name = all_symptoms[idx]
        importance = feature_importance[idx]
        print(f"  {i+1:2d}. {symptom_name:<25} - {importance:.4f}")
    
    # Model kaydet
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'disease_model_v3.pkl')
    
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'label_encoder': le,
            'all_symptoms': all_symptoms,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importance': feature_importance
        }, f)
    
    print(f"\n💾 Model başarıyla kaydedildi: {model_path}")
    print(f"🏆 Model Özeti:")
    print(f"   - Test Accuracy: {test_accuracy:.4f}")
    print(f"   - CV Score: {cv_scores.mean():.4f}")
    print(f"   - Toplam hastalık: {len(le.classes_)}")
    print(f"   - Toplam semptom: {len(all_symptoms)}")
    
    return model, le, all_symptoms, test_accuracy

def predict_disease_hybrid(user_symptoms: str, model_data=None):
    """Hibrit hastalık tahmini - hem ML hem semptom analizi"""
    print(f"\n🤖 PROProject 3 - HİBRİT TAHMİN SİSTEMİ")
    
    # Model verilerini yükle
    if model_data is None:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, 'disease_model_v3.pkl')
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            print("✅ Model yüklendi")
        except FileNotFoundError:
            return "❌ Model dosyası bulunamadı. Önce modeli eğitin."
    
    model = model_data['model']
    le = model_data['label_encoder']
    all_symptoms = model_data['all_symptoms']
    
    # Semptom eşleştirme
    matches = enhanced_symptom_matching(user_symptoms)
    
    if not matches:
        return {"error": "Hiç semptom tanımlanamadı"}
    
    user_symptom_set = set(matches.keys())
    print(f"✅ Bulunan semptomlar ({len(user_symptom_set)}): {list(user_symptom_set)}")
    
    # ML model ile tahmin
    print(f"\n🧠 ML MODEL TAHMİNİ:")
    binary_vector = [1 if symptom in user_symptom_set else 0 for symptom in all_symptoms]
    
    if sum(binary_vector) == 0:
        print("❌ Hiç semptom modelde bulunamadı")
        return {"error": "Semptomlar modelde tanımlı değil"}
    
    feature_vector = pd.DataFrame([binary_vector], columns=all_symptoms)
    model_probabilities = model.predict_proba(feature_vector)[0]
    top_ml_indices = np.argsort(model_probabilities)[-5:][::-1]
    
    ml_predictions = []
    for idx in top_ml_indices:
        disease = le.inverse_transform([idx])[0]
        prob = model_probabilities[idx]
        ml_predictions.append({
            'disease': disease,
            'probability': prob,
            'confidence': prob * 100
        })
    
    print("🎯 ML Tahminleri:")
    for i, pred in enumerate(ml_predictions, 1):
        print(f"  {i}. {pred['disease']:<30} - {pred['confidence']:.1f}%")
    
    # En iyi tahmin
    best_prediction = ml_predictions[0] if ml_predictions else None
    
    return {
        'method': 'proproject_3_hybrid',
        'ml_predictions': ml_predictions,
        'recommended_disease': best_prediction['disease'] if best_prediction else None,
        'confidence': best_prediction['confidence'] if best_prediction else 0,
        'matched_symptoms': matches,
        'input_text': user_symptoms,
        'analysis': {
            'symptom_count': len(user_symptom_set),
            'model_accuracy': model_data.get('test_accuracy', 0),
            'cv_score': model_data.get('cv_mean', 0)
        }
    }

def test_system():
    """Sistem testleri"""
    print("🧪 ProProject 3 Sistem Testi")
    print("=" * 50)
    
    # Test semptomları
    test_cases = [
        "Başım çok ağrıyor, ateşim var, öksürüyorum ve yorgun hissediyorum",
        "Karın ağrım var, bulantı ve kusma, ishal",
        "Kaşıntım var, ciltte döküntü, sürekli hapşırık",
        "Eklem ağrıları, yorgunluk, kilo kaybı"
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🎯 Test {i}: {test_case}")
        result = predict_disease_hybrid(test_case)
        
        if isinstance(result, dict) and 'recommended_disease' in result:
            print(f"🏆 Önerilen: {result['recommended_disease']}")
            print(f"📊 Güven: {result['confidence']:.1f}%")
        else:
            print(f"❌ Sonuç: {result}")

if __name__ == "__main__":
    print("🚀 ProProject 3 - Gelişmiş Hastalık Tahmin Sistemi")
    print("=" * 60)
    
    # 1. Dataset yükle
    df = load_and_prepare_data()
    if df is None:
        exit(1)
    
    # 2. Features hazırla
    X, y, all_symptoms = prepare_features_and_labels(df)
    
    # 3. Model eğit
    model, le, all_symptoms, accuracy = train_optimized_model(X, y, all_symptoms)
    
    # 4. Sistem test et
    print("\n" + "=" * 60)
    test_system()
    
    print(f"\n🎉 ProProject 3 sistemi hazır!")
    print(f"💫 Test accuracy: {accuracy:.4f}")
    print(f"🔬 Toplam hastalık: {len(le.classes_)}")
    print(f"🧬 Toplam semptom: {len(all_symptoms)}")
