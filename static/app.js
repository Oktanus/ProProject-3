/**
 * ProProject 3 - AI Disease Prediction System JavaScript
 * Interactive diagnosis system with symptom analysis and question-based refinement
 */

// Global değişkenler
let isAnalyzing = false;

// DOM elementleri
const symptomInput = document.getElementById('symptomInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const testBtn = document.getElementById('testBtn');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const noResults = document.getElementById('noResults');
const modelInfo = document.getElementById('modelInfo');

// Sayfa yüklendiğinde çalışacak kod
document.addEventListener('DOMContentLoaded', function() {
    // Model bilgilerini yükle
    loadModelInfo();

    // Event listeners
    analyzeBtn.addEventListener('click', analyzeSymptoms);
    testBtn.addEventListener('click', testSymptoms);
    
    // Enter ile gönderim
    symptomInput.addEventListener('keydown', function(e) {
        if (e.ctrlKey && e.key === 'Enter') {
            analyzeSymptoms();
        }
    });

    // Rastgele örnek gösterme
    setTimeout(() => {
        if (!symptomInput.value.trim()) {
            const randomExample = exampleSymptoms[Math.floor(Math.random() * exampleSymptoms.length)];
            symptomInput.placeholder = `Örnek: ${randomExample}`;
        }
    }, 3000);
});

// Model bilgilerini yükle
async function loadModelInfo() {
    try {
        const response = await fetch('/model_info');
        const data = await response.json();
        
        if (data.error) {
            modelInfo.innerHTML = `<i class="fas fa-exclamation-triangle"></i> ${data.error}`;
            modelInfo.style.background = '#fed7d7';
            modelInfo.style.color = '#c53030';
        } else {
            modelInfo.innerHTML = `
                <h4><i class="fas fa-info-circle"></i> Model Bilgileri</h4>
                <div style="display: flex; justify-content: space-around; margin-top: 15px; flex-wrap: wrap;">
                    <div><strong>${data.total_diseases}</strong><br>Hastalık</div>
                    <div><strong>${data.total_symptoms}</strong><br>Semptom</div>
                    <div><strong>%${data.test_accuracy}</strong><br>Test Doğruluğu</div>
                    <div><strong>%${data.cv_score}</strong><br>CV Skoru</div>
                </div>
            `;
        }
    } catch (error) {
        modelInfo.innerHTML = `<i class="fas fa-times-circle"></i> Model bilgisi alınamadı`;
        modelInfo.style.background = '#fed7d7';
        modelInfo.style.color = '#c53030';
    }
}

// Ana semptom analizi fonksiyonu
async function analyzeSymptoms() {
    const symptoms = symptomInput.value.trim();
    
    if (!symptoms) {
        showError('Lütfen semptomlarınızı giriniz.');
        return;
    }

    if (isAnalyzing) return;

    setAnalyzing(true);
    
    // İlk semptomları arka plan değişkenine kaydet
    window.currentSymptoms = symptoms;
    window.backgroundSymptoms = symptoms;
    
    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ symptoms: symptoms })
        });

        const data = await response.json();
        
        if (data.error) {
            showError(data.error);
        } else {
            showResults(data);
        }
        
    } catch (error) {
        showError('Analiz sırasında bir hata oluştu. Lütfen tekrar deneyin.');
        console.error('Error:', error);
    } finally {
        setAnalyzing(false);
    }
}

// Semptom testi fonksiyonu
async function testSymptoms() {
    const symptoms = symptomInput.value.trim();
    
    if (!symptoms) {
        showError('Lütfen semptomlarınızı giriniz.');
        return;
    }

    setAnalyzing(true);
    
    try {
        const response = await fetch('/test_symptoms', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ symptoms: symptoms })
        });

        const data = await response.json();
        
        if (data.error) {
            showError(data.error);
        } else {
            showSymptomTest(data);
        }
        
    } catch (error) {
        showError('Semptom testi sırasında bir hata oluştu.');
        console.error('Error:', error);
    } finally {
        setAnalyzing(false);
    }
}

// Analiz durumunu yönet
function setAnalyzing(analyzing) {
    isAnalyzing = analyzing;
    analyzeBtn.disabled = analyzing;
    testBtn.disabled = analyzing;
    
    if (analyzing) {
        loading.style.display = 'block';
        noResults.style.display = 'none';
        results.style.display = 'none';
    } else {
        loading.style.display = 'none';
    }
}

// Analiz sonuçlarını göster
function showResults(data) {
    console.log('DEBUG: showResults called with data:', data);
    console.log('DEBUG: needs_more_info:', data.needs_more_info);
    console.log('DEBUG: follow_up_questions:', data.follow_up_questions);
    
    noResults.style.display = 'none';
    results.style.display = 'block';
    
    let html = '';
    
    // Ana sonuç kartı
    html += `
        <div class="result-card">
            <div class="disease-name">${data.recommended_disease}</div>
            <div class="disease-name-en">${data.recommended_disease_en}</div>
            <div class="confidence">%${data.confidence}</div>
            <div style="font-size: 0.9rem; color: #718096;">
                <i class="fas fa-check-circle"></i> ${data.symptom_count} semptom tespit edildi
                ${data.confidence_explanation ? `<br><i class="fas fa-info-circle"></i> ${data.confidence_explanation.confidence_boost}` : ''}
            </div>
        </div>
    `;
    
    // Düşük güven uyarısı ve sorular
    if (data.needs_more_info && data.follow_up_questions && data.follow_up_questions.length > 0) {
        let questionTitle = "Daha Kesin Sonuç İçin";
        let questionIcon = "fas fa-question-circle";
        let questionDesc = `Güven oranı düşük (${data.confidence}%). Daha kesin sonuç için şu soruları cevaplayın:`;
        
        // Soru tipine göre başlık değiştir
        if (data.question_type === "differential") {
            questionTitle = "Hastalıkları Ayırt Etmek İçin";
            questionIcon = "fas fa-stethoscope";
            questionDesc = `Bu hastalıkları birbirinden ayırt etmek için şu önemli soruları cevaplayın:`;
        } else if (data.question_type === "categorical") {
            questionTitle = "Kategori Bazlı Sorular";
            questionIcon = "fas fa-list-ul";
        }
        
        html += `
            <div class="follow-up-questions">
                <h4 style="margin-bottom: 15px; color: #d69e2e;">
                    <i class="${questionIcon}"></i> ${questionTitle}
                </h4>
                <div class="interactive-questions">
                    <p style="margin-bottom: 15px; font-weight: 500; color: #2d3748;">
                        ${questionDesc}
                    </p>
                    <div id="interactive-questions-container">
        `;
        
        // İlk soruyu göster
        if (data.follow_up_questions.length > 0) {
            html += `
                <div class="question-item" data-question-index="0">
                    <div class="question-text">${data.follow_up_questions[0]}</div>
                    <div class="question-buttons">
                        <button class="question-btn yes" onclick="answerQuestion(0, 'yes', '${data.follow_up_questions[0]}')">
                            <i class="fas fa-check"></i> Evet
                        </button>
                        <button class="question-btn no" onclick="answerQuestion(0, 'no', '${data.follow_up_questions[0]}')">
                            <i class="fas fa-times"></i> Hayır
                        </button>
                    </div>
                </div>
            `;
        }
        
        html += `
                    </div>
                    <div id="question-progress" style="margin-top: 15px; font-size: 0.9rem; color: #718096;">
                        Soru 1 / ${data.follow_up_questions.length}
                    </div>
                </div>
            </div>
        `;
        
        // Soruları global değişkende sakla
        window.currentQuestions = data.follow_up_questions;
        window.currentQuestionIndex = 0;
        window.currentSymptoms = data.matched_symptoms.join(', ');
    }
    
    // Tüm tahminler
    if (data.predictions && data.predictions.length > 0) {
        html += `
            <div class="prediction-list">
                <h4 style="margin-bottom: 15px; color: #4a5568;">
                    <i class="fas fa-list-ol"></i> Tüm Tahminler
                </h4>
        `;
        
        data.predictions.forEach((pred, index) => {
            const isTop = index === 0;
            html += `
                <div class="prediction-item ${isTop ? 'top' : ''}">
                    <span class="prediction-rank">${index + 1}.</span>
                    <div class="prediction-disease">
                        <div class="prediction-disease-tr">${pred.disease_tr}</div>
                        <div class="prediction-disease-en">${pred.disease}</div>
                        <div style="font-size: 0.8rem; color: #718096; margin-top: 4px;">
                            ${pred.matching_symptoms ? `<i class="fas fa-check-circle"></i> ${pred.matching_symptoms}` : ''}${pred.expected_symptoms ? `/${pred.expected_symptoms} semptom` : ''}
                            ${pred.matching_ratio ? ` (${pred.matching_ratio}%)` : ''}
                            <br>
                            ${pred.original_confidence ? `ML: %${pred.original_confidence}` : ''}
                            ${pred.bonus ? ` • Bonus: +%${pred.bonus}` : ''}
                            ${pred.penalty ? ` • Ceza: -%${pred.penalty}` : ''}
                            ${pred.symptom_boost ? ` • Net: %${pred.symptom_boost}` : ''}
                            ${pred.symptom_count_bonus ? ` • Sem+: +%${pred.symptom_count_bonus}` : ''}
                        </div>
                    </div>
                    <div class="prediction-confidence">%${pred.confidence}</div>
                </div>
            `;
        });
        
        html += '</div>';
    }
    
    // Tespit edilen semptomlar
    if (data.matched_symptoms && data.matched_symptoms.length > 0) {
        html += `
            <div class="matched-symptoms">
                <h4 style="margin-bottom: 10px; color: #4a5568;">
                    <i class="fas fa-search"></i> Tespit Edilen Semptomlar
                </h4>
                <div>
        `;
        
        data.matched_symptoms.forEach(symptom => {
            html += `<span class="symptom-tag">${symptom}</span>`;
        });
        
        html += '</div></div>';
    }
    
    results.innerHTML = html;
}

// Semptom test sonuçlarını göster
function showSymptomTest(data) {
    noResults.style.display = 'none';
    results.style.display = 'block';
    
    let html = `
        <div class="result-card">
            <div class="disease-name">Semptom Testi Sonucu</div>
            <div class="confidence">${data.total_matches} semptom</div>
            <div style="font-size: 0.9rem; color: #718096;">
                <i class="fas fa-vial"></i> Sadece semptom eşleştirme testi
            </div>
        </div>
    `;
    
    if (data.matched_symptoms && data.matched_symptoms.length > 0) {
        html += `
            <div class="matched-symptoms">
                <h4 style="margin-bottom: 10px; color: #4a5568;">
                    <i class="fas fa-check-circle"></i> Tespit Edilen Semptomlar
                </h4>
                <div>
        `;
        
        data.matched_symptoms.forEach(symptom => {
            const score = data.symptom_scores[symptom] || 0;
            html += `<span class="symptom-tag" title="Skor: ${score}">${symptom}</span>`;
        });
        
        html += '</div></div>';
    } else {
        html += `
            <div class="error">
                <i class="fas fa-exclamation-triangle"></i>
                Hiç semptom tespit edilemedi. Lütfen semptomlarınızı daha detaylı yazın.
            </div>
        `;
    }
    
    results.innerHTML = html;
}

// Hata mesajlarını göster
function showError(message) {
    noResults.style.display = 'none';
    results.style.display = 'block';
    results.innerHTML = `
        <div class="error">
            <i class="fas fa-exclamation-triangle"></i>
            ${message}
        </div>
    `;
}

// Genel mesaj gösterme
function showMessage(message, type = 'info') {
    const colors = {
        success: '#48bb78',
        info: '#4299e1',
        warning: '#ed8936',
        error: '#f56565'
    };
    
    const icons = {
        success: 'fas fa-check-circle',
        info: 'fas fa-info-circle',
        warning: 'fas fa-exclamation-triangle',
        error: 'fas fa-times-circle'
    };

    const messageDiv = document.createElement('div');
    messageDiv.innerHTML = `
        <div style="
            position: fixed;
            top: 20px;
            right: 20px;
            background: ${colors[type]};
            color: white;
            padding: 15px 20px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            z-index: 10000;
            animation: slideIn 0.3s ease;
        ">
            <i class="${icons[type]}"></i> ${message}
        </div>
    `;
    
    document.body.appendChild(messageDiv);
    
    setTimeout(() => {
        messageDiv.remove();
    }, 4000);
}

// Interaktif soru-cevap fonksiyonları
async function answerQuestion(questionIndex, answer, questionText) {
    try {
        console.log('answerQuestion başladı:', { questionIndex, answer, questionText });
        
        // Butonları devre dışı bırak
        const buttons = document.querySelectorAll(`[data-question-index="${questionIndex}"] .question-btn`);
        buttons.forEach(btn => btn.disabled = true);
        
        // Soru sayacını başlat veya güncelle
        if (!window.questionCount) {
            window.questionCount = 0;
        }
        
        // Cevabı işle
        const response = await fetch('/answer_question', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                answer: answer,
                question: questionText,
                current_symptoms: window.backgroundSymptoms || window.currentSymptoms || '',
                question_count: window.questionCount
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        console.log('Backend response:', data);
        
        if (data.error) {
            showError(data.error);
            return;
        }
        
        // Soru sayacını güncelle
        window.questionCount = data.question_count || window.questionCount + 1;
        
        // Arka plan semptomlarını güncelle (text input'a yazmadan)
        if (data.background_symptoms) {
            window.backgroundSymptoms = data.background_symptoms;
        }
        
        // Cevabı göster
        showQuestionResult(questionIndex, answer, data.added_symptoms, window.questionCount);
        
        // Otomatik yeniden analiz varsa göster - Kısa gecikmeyle ama hızlı
        if (data.analysis_result) {
            setTimeout(() => {
                showResults(data.analysis_result);
            }, 300);
        }
        
        // Devam kontrolü
        const shouldStop = data.confidence_threshold_reached || data.questions_completed || !data.needs_more_info;
        
        if (shouldStop) {
            setTimeout(() => {
                let message = '';
                if (data.confidence_threshold_reached) {
                    message = `Güven eşiği (%${data.max_confidence}) aşıldı! Tanı tamamlandı.`;
                } else if (data.questions_completed) {
                    message = `7 soru tamamlandı! Mevcut analiz sonuçları gösteriliyor.`;
                } else {
                    message = `Yeterli bilgi toplandı. Tanı tamamlandı.`;
                }
                
                showMessage(message, 'success');
                
                // Soruları gizle
                const questionsContainer = document.getElementById('interactive-questions-container');
                if (questionsContainer) {
                    questionsContainer.style.display = 'none';
                }
            }, 1000);
            return;
        }
        
        // Yeni sorular varsa devam et
        if (data.next_questions && data.next_questions.length > 0) {
            setTimeout(() => {
                // Yeni soruları window.currentQuestions'a ekle ve göster
                if (!window.currentQuestions) {
                    window.currentQuestions = [];
                }
                
                // Mevcut soruları temizle ve yenilerini ekle
                window.currentQuestions = data.next_questions;
                window.currentQuestionIndex = -1; // showNextQuestion'da artacak
                
                showNextQuestion();
            }, 1500);
        } else {
            // Yeni soru yok, bitir
            setTimeout(() => {
                showMessage(`Soru sorma tamamlandı (${window.questionCount}/7 soru soruldu).`, 'info');
                const questionsContainer = document.getElementById('interactive-questions-container');
                if (questionsContainer) {
                    questionsContainer.style.display = 'none';
                }
            }, 1000);
        }
        
    } catch (error) {
        console.error('answerQuestion Error:', error);
        showError(`Soru cevaplama sırasında bir hata oluştu: ${error.message}`);
        
        // Butonları tekrar aktif et
        const buttons = document.querySelectorAll(`[data-question-index="${questionIndex}"] .question-btn`);
        buttons.forEach(btn => btn.disabled = false);
    }
}

// Soru cevabı sonucunu göster
function showQuestionResult(questionIndex, answer, addedSymptoms, questionCount) {
    const questionItem = document.querySelector(`[data-question-index="${questionIndex}"]`);
    if (!questionItem) return;
    
    const isYes = answer === 'yes';
    const resultColor = isYes ? '#48bb78' : '#f56565';
    const resultIcon = isYes ? 'fas fa-check' : 'fas fa-times';
    const resultText = isYes ? 'Evet' : 'Hayır';
    
    let resultHtml = `
        <div style="display: flex; align-items: center; gap: 10px; color: ${resultColor};">
            <i class="${resultIcon}"></i>
            <span style="font-weight: 600;">${resultText}</span>
            ${questionCount ? `<span style="color: #666; font-size: 0.9em;">(${questionCount}/7)</span>` : ''}
        </div>
    `;
    
    if (isYes && addedSymptoms && addedSymptoms.length > 0) {
        resultHtml += `
            <div style="margin-top: 10px; font-size: 0.9rem; color: #4a5568;">
                <i class="fas fa-plus-circle" style="color: #48bb78;"></i>
                Eklenen semptomlar: ${addedSymptoms.join(', ')}
            </div>
        `;
    }
    
    questionItem.querySelector('.question-buttons').innerHTML = resultHtml;
}

// Sonraki soruyu göster
function showNextQuestion() {
    if (!window.currentQuestions || window.currentQuestionIndex === undefined) {
        console.log('showNextQuestion: Sorular bulunamadı');
        return;
    }
    
    window.currentQuestionIndex++;
    
    if (window.currentQuestionIndex >= window.currentQuestions.length) {
        // Bu batch'teki sorular bitti, backend'den yeni sorular bekle
        console.log('Bu batch\'teki sorular tamamlandı');
        return;
    }
    
    const container = document.getElementById('interactive-questions-container');
    const progress = document.getElementById('question-progress');
    
    if (!container || !progress) return;
    
    const nextQuestion = window.currentQuestions[window.currentQuestionIndex];
    const totalQuestionCount = window.questionCount || 0;
    
    // Yeni soru elemanını oluştur
    const questionElement = document.createElement('div');
    questionElement.className = 'question-item';
    questionElement.setAttribute('data-question-index', window.currentQuestionIndex);
    
    // Soru HTML'ini güvenli bir şekilde oluştur
    questionElement.innerHTML = `
        <div class="question-text">${nextQuestion}</div>
        <div class="question-buttons">
            <button class="question-btn yes">
                <i class="fas fa-check"></i> Evet
            </button>
            <button class="question-btn no">
                <i class="fas fa-times"></i> Hayır
            </button>
        </div>
    `;
    
    // Event listener'ları güvenli şekilde ekle
    const yesBtn = questionElement.querySelector('.yes');
    const noBtn = questionElement.querySelector('.no');
    
    yesBtn.addEventListener('click', () => {
        answerQuestion(window.currentQuestionIndex, 'yes', nextQuestion);
    });
    
    noBtn.addEventListener('click', () => {
        answerQuestion(window.currentQuestionIndex, 'no', nextQuestion);
    });
    
    container.appendChild(questionElement);
    progress.textContent = `Soru ${totalQuestionCount + 1} / 7 (max)`;
    
    // Yeni soruya scroll
    questionElement.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Tüm soruların tamamlandığını göster
function showAllQuestionsCompleted() {
    const container = document.getElementById('interactive-questions-container');
    const progress = document.getElementById('question-progress');
    
    if (!container || !progress) return;
    
    const completedHtml = `
        <div style="text-align: center; padding: 20px; background: #c6f6d5; border-radius: 8px; border-left: 4px solid #48bb78;">
            <i class="fas fa-check-circle" style="color: #48bb78; font-size: 2rem; margin-bottom: 10px;"></i>
            <h4 style="color: #22543d; margin-bottom: 10px;">Tüm Sorular Tamamlandı!</h4>
            <p style="color: #22543d; margin-bottom: 15px;">
                Güncellenmiş semptomlarınızla tekrar analiz yapmak için "Hastalık Analizi Yap" butonuna tıklayın.
            </p>
            <button class="btn btn-primary" onclick="analyzeSymptoms()" style="margin-top: 10px;">
                <i class="fas fa-sync-alt"></i> Yeniden Analiz Yap
            </button>
        </div>
    `;
    
    container.innerHTML = completedHtml;
    progress.textContent = `✅ ${window.currentQuestions.length} soru tamamlandı`;
}

// Örnek semptomları otomatik doldurma
const exampleSymptoms = [
    "Başım çok ağrıyor, ateşim var, öksürüyorum ve çok yorgun hissediyorum",
    "Karın ağrım var, bulantı ve kusma hissediyorum, ishale de çıkıyorum",
    "Ciltte kaşıntı var, döküntüler çıktı, sürekli hapşırıyorum",
    "Eklem ağrılarım var, yorgunluk, son zamanlarda kilo kaybım oldu",
    "Göğsümde ağrı var, nefes almakta zorlanıyorum, kalp çarpıntım var",
    "Son zamanlarda çok kaygılıyım ve sürekli endişeliyim. Kalp çarpıntım var, nefes alamıyorum, göğsümde sıkışma hissi var"
];
