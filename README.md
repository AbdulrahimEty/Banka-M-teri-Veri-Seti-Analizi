:

🏦 Banka Müşteri Kaybı (Churn) Analizi ve Tahmini
Bu proje, bir bankanın müşteri kaybetme (churn) nedenlerini anlamak ve makine öğrenmesi modelleri ile hangi 
müşterinin bankadan ayrılacağını tahmin etmek amacıyla geliştirilmiştir. 
Proje; veri temizleme, görselleştirme, özellik mühendisliği ve hiperparametre optimizasyonu süreçlerini kapsar.

🧐 Neler Keşfettim? (Analiz Bulguları)
Veriyi incelediğimde sadece sayılara değil, işin arkasındaki hikayeye de odaklandım. İşte öne çıkan bazı bulgular:

Yaş Faktörü: Müşteri kaybı ile yaş arasında güçlü bir korelasyon var. Özellikle 45 yaşındaki 
müşterilerde bankayı terk etme oranı zirve (peak) yapıyor.

Coğrafi Etki: Almanya'daki müşterilerin ayrılma yüzdesi, Fransa ve İspanya'daki müşterilere kıyasla belirgin 
şekilde daha fazla. Bu, Almanya pazarında özel bir rekabet veya hizmet sorunu olabileceğine işaret ediyor.

Aktiflik: Tahmin ettiğimiz gibi, bankayı aktif kullanan (Active Member) müşterilerin sadakati çok daha yüksek.

🛠️ Kullanılan Teknolojiler
Pandas & NumPy: Veri manipülasyonu ve temizliği.

Seaborn & Matplotlib: Veri görselleştirme ve korelasyon analizi.

Scikit-Learn: Makine öğrenmesi modelleri, ön işleme (StandardScaler, LabelEncoder) ve model seçimi.

🤖 Uygulanan Adımlar ve Modeller
Veri Temizleme: Analize etkisi olmayan customer_id gibi kolonlar temizlendi.

Ön İşleme: * Cinsiyet için Label Encoding yapıldı.

Ülke bilgisi için One-Hot Encoding (get_dummies) kullanılarak modelin anlayacağı sayısal yapıya geçildi.

Sayısal değerler StandardScaler ile ölçeklendirildi.

Model Yarıştırma: Aşağıdaki modeller aynı "test" verisi üzerinde yarıştırıldı:

Decision Tree

Random Forest (Şampiyon 🏆)

Logistic Regression

SVM (Support Vector Machines)

🚀 Hiperparametre Optimizasyonu (GridSearchCV)
Model başarısını daha da yukarı çekmek için Random Forest üzerinde GridSearchCV uyguladım. 
n_estimators, max_depth ve criterion gibi parametreler arasından en iyi kombinasyonu bularak modelin doğruluğunu 
optimize ettim.