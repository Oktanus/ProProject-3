from flask import Flask, render_template, request, jsonify
import pickle
import os
from train_model_v3 import predict_disease_hybrid, enhanced_symptom_matching

app = Flask(__name__)

# Model verilerini global olarak yükle
MODEL_DATA = None

def load_model():
    """Model verilerini yükle"""
    global MODEL_DATA
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'disease_model_v3.pkl')
        with open(model_path, 'rb') as f:
            MODEL_DATA = pickle.load(f)
        print("✅ Model başarıyla yüklendi")
        return True
    except Exception as e:
        print(f"❌ Model yüklenemedi: {e}")
        return False

# Türkçe hastalık çevirileri
DISEASE_TRANSLATIONS = {
    'Fungal infection': 'Mantar Enfeksiyonu',
    'Allergy': 'Alerji',
    'GERD': 'Reflü (GERD)',
    'Chronic cholestasis': 'Kronik Safra Yolu Tıkanıklığı',
    'Drug Reaction': 'İlaç Reaksiyonu',
    'Peptic ulcer diseae': 'Mide Ülseri',
    'AIDS': 'AIDS',
    'Diabetes': 'Diyabet',
    'Gastroenteritis': 'Gastroenterit',
    'Bronchial Asthma': 'Bronşiyal Astım',
    'Hypertension': 'Hipertansiyon (Yüksek Tansiyon)',
    'Migraine': 'Migren',
    'Cervical spondylosis': 'Boyun Fitığı',
    'Paralysis (brain hemorrhage)': 'Felç (Beyin Kanaması)',
    'Jaundice': 'Sarılık',
    'Malaria': 'Sıtma',
    'Chicken pox': 'Su Çiçeği',
    'Dengue': 'Deng Ateşi',
    'Typhoid': 'Tifo',
    'hepatitis A': 'Hepatit A',
    'Hepatitis B': 'Hepatit B',
    'Hepatitis C': 'Hepatit C',
    'Hepatitis D': 'Hepatit D',
    'Hepatitis E': 'Hepatit E',
    'Alcoholic hepatitis': 'Alkolden Karaciğer İltihabı',
    'Tuberculosis': 'Verem (Tüberküloz)',
    'Common Cold': 'Soğuk Algınlığı',
    'Pneumonia': 'Zatürre (Pnömoni)',
    'Dimorphic hemmorhoids(piles)': 'Hemoroid (Basur)',
    'Heart attack': 'Kalp Krizi',
    'Varicose veins': 'Varis',
    'Hypothyroidism': 'Tiroid Eksikliği',
    'Hyperthyroidism': 'Tiroid Fazlalığı',
    'Hypoglycemia': 'Düşük Kan Şekeri',
    'Osteoarthristis': 'Eklem İltihabı',
    'Arthritis': 'Artrit (Eklem Hastalığı)',
    '(vertigo) Paroymsal  Positional Vertigo': 'Vertigo (Baş Dönmesi)',
    'Acne': 'Akne (Sivilce)',
    'Urinary tract infection': 'İdrar Yolu Enfeksiyonu',
    'Psoriasis': 'Sedef Hastalığı',
    'Impetigo': 'İmpetigo (Cilt Enfeksiyonu)'
}

def translate_disease(disease_name):
    """Hastalık adını Türkçe'ye çevir"""
    return DISEASE_TRANSLATIONS.get(disease_name, disease_name)

@app.route('/')
def index():
    """Ana sayfa"""
    return render_template('index_v3.html')

@app.route('/analyze', methods=['POST'])
def analyze_symptoms():
    """Semptom analizi endpoint'i"""
    try:
        data = request.get_json()
        user_symptoms = data.get('symptoms', '').strip()
        
        if not user_symptoms:
            return jsonify({'error': 'Lütfen semptomlarınızı giriniz.'})
        
        # Model yüklü değilse yükle
        if MODEL_DATA is None:
            if not load_model():
                return jsonify({'error': 'Model yüklenemedi. Lütfen tekrar deneyin.'})
        
        # Tahmin yap
        result = predict_disease_hybrid(user_symptoms, MODEL_DATA)
        
        if isinstance(result, str):
            return jsonify({'error': result})
        
        if 'error' in result:
            return jsonify({'error': result['error']})
        
        # Sonuçları hazırla
        predictions = []
        for pred in result.get('ml_predictions', [])[:5]:
            turkish_name = translate_disease(pred['disease'])
            predictions.append({
                'disease': pred['disease'],
                'disease_tr': turkish_name,
                'confidence': round(pred['confidence'], 1)
            })
        
        # Eşleşen semptomları hazırla
        matched_symptoms = list(result.get('matched_symptoms', {}).keys())
        
        response = {
            'success': True,
            'predictions': predictions,
            'recommended_disease': translate_disease(result.get('recommended_disease', '')),
            'recommended_disease_en': result.get('recommended_disease', ''),
            'confidence': round(result.get('confidence', 0), 1),
            'matched_symptoms': matched_symptoms,
            'symptom_count': result.get('analysis', {}).get('symptom_count', 0),
            'model_accuracy': round(result.get('analysis', {}).get('model_accuracy', 0) * 100, 1),
            'input_text': user_symptoms
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Analiz hatası: {e}")
        return jsonify({'error': f'Analiz sırasında hata oluştu: {str(e)}'})

@app.route('/test_symptoms', methods=['POST'])
def test_symptoms():
    """Sadece semptom eşleştirmeyi test et"""
    try:
        data = request.get_json()
        user_symptoms = data.get('symptoms', '').strip()
        
        if not user_symptoms:
            return jsonify({'error': 'Lütfen semptomlarınızı giriniz.'})
        
        # Sadece semptom eşleştirme
        matches = enhanced_symptom_matching(user_symptoms)
        
        response = {
            'success': True,
            'matched_symptoms': list(matches.keys()),
            'symptom_scores': matches,
            'total_matches': len(matches),
            'input_text': user_symptoms
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Semptom test hatası: {e}")
        return jsonify({'error': f'Semptom testi sırasında hata oluştu: {str(e)}'})

@app.route('/model_info')
def model_info():
    """Model bilgilerini döndür"""
    try:
        if MODEL_DATA is None:
            if not load_model():
                return jsonify({'error': 'Model yüklenemedi'})
        
        info = {
            'model_loaded': True,
            'total_diseases': len(MODEL_DATA['label_encoder'].classes_),
            'total_symptoms': len(MODEL_DATA['all_symptoms']),
            'test_accuracy': round(MODEL_DATA.get('test_accuracy', 0) * 100, 1),
            'cv_score': round(MODEL_DATA.get('cv_mean', 0) * 100, 1),
            'cv_std': round(MODEL_DATA.get('cv_std', 0) * 100, 1)
        }
        
        return jsonify(info)
        
    except Exception as e:
        return jsonify({'error': f'Model bilgisi alınamadı: {str(e)}'})

if __name__ == '__main__':
    print("🚀 ProProject 3 Flask Uygulaması Başlatılıyor...")
    
    # Model yükle
    if load_model():
        print(f"📊 Model Bilgileri:")
        print(f"   - Toplam hastalık: {len(MODEL_DATA['label_encoder'].classes_)}")
        print(f"   - Toplam semptom: {len(MODEL_DATA['all_symptoms'])}")
        print(f"   - Test accuracy: {MODEL_DATA.get('test_accuracy', 0):.4f}")
        print(f"   - CV score: {MODEL_DATA.get('cv_mean', 0):.4f}")
    else:
        print("⚠️  Model yüklenemedi, uygulama başlatılıyor ama tahmin yapılamayacak.")
    
    print("\n🌐 Uygulama başlatılıyor...")
    print("📱 Tarayıcınızda şu adrese gidin: http://localhost:5000")
    print("🛑 Durdurmak için Ctrl+C")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
