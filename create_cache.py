#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Disease-Symptom Cache Generator
Dataset'ten hastalık-semptom ilişkilerini çıkarıp JSON dosyasına kaydeder.
"""

import pandas as pd
import json
import os
from datetime import datetime

def create_disease_symptom_cache():
    """Dataset'ten hastalık-semptom cache'i oluştur"""
    
    print("🔄 Dataset'ten hastalık-semptom cache'i oluşturuluyor...")
    
    try:
        # Dataset'i yükle
        csv_path = "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
        
        if not os.path.exists(csv_path):
            print(f"❌ Dataset bulunamadı: {csv_path}")
            return False
        
        df = pd.read_csv(csv_path)
        disease_col = df.columns[0]  # İlk sütun hastalık
        symptom_cols = df.columns[1:].tolist()  # Geri kalan sütunlar semptomlar
        
        print(f"📊 Dataset yüklendi - {len(df)} satır, {len(symptom_cols)} semptom")
        
        # Tüm hastalıkların listesini al
        unique_diseases = df[disease_col].unique()
        print(f"🏥 Toplam {len(unique_diseases)} farklı hastalık bulundu")
        
        disease_cache = {}
        
        for i, disease in enumerate(unique_diseases):
            if pd.isna(disease):
                continue
                
            print(f"⚕️  {i+1}/{len(unique_diseases)}: {disease}")
            
            # Bu hastalığa ait satırları filtrele
            disease_rows = df[df[disease_col] == disease]
            total_patients = len(disease_rows)
            
            if total_patients == 0:
                continue
            
            # Bu hastalık için en yaygın semptomları bul
            symptom_frequencies = {}
            
            for symptom in symptom_cols:
                # Bu semptomu olan hasta sayısı (1 olan satırlar)
                symptom_count = disease_rows[symptom].sum()
                frequency = symptom_count / total_patients
                
                # En az %20 sıklıkla görülen semptomları al
                if frequency >= 0.2:  # %20 eşiği
                    symptom_frequencies[symptom] = round(frequency, 3)
            
            # Frekansa göre sırala
            sorted_symptoms = sorted(symptom_frequencies.items(), key=lambda x: x[1], reverse=True)
            
            # Cache'e kaydet
            disease_cache[disease.lower()] = {
                'original_name': disease,
                'total_patients': total_patients,
                'symptoms': dict(sorted_symptoms),
                'top_symptoms': [symptom for symptom, freq in sorted_symptoms[:15]]
            }
            
            print(f"   💡 {len(sorted_symptoms)} semptom (≥20% sıklık)")
        
        # Cache'i JSON dosyasına kaydet
        cache_data = {
            'created_at': datetime.now().isoformat(),
            'total_diseases': len(disease_cache),
            'total_records': len(df),
            'frequency_threshold': 0.2,
            'diseases': disease_cache
        }
        
        cache_file = 'disease_symptom_cache.json'
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Cache oluşturuldu: {cache_file}")
        print(f"📈 Toplam {len(disease_cache)} hastalık cache'lendi")
        
        # Cache boyutunu göster
        cache_size = os.path.getsize(cache_file) / 1024  # KB
        print(f"📁 Cache dosya boyutu: {cache_size:.1f} KB")
        
        return True
        
    except Exception as e:
        print(f"❌ Cache oluşturma hatası: {str(e)}")
        return False

if __name__ == "__main__":
    create_disease_symptom_cache()
