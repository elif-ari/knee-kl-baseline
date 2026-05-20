🦴 Knee Recovery AI — Diz Protezi İyileşme Süreci Tahmini

Pamukkale Üniversitesi Bilgisayar Mühendisliği Lisans Tezi
Beyza Gökdemir & Elif Arı — Danışman: Dr. Öğr. Üyesi Fatmana Şentürk


📌 Proje Hakkında
Diz protezi ameliyatı geçiren hastaların iyileşme sürecini yapay zekâ ile tahmin eden çok katmanlı bir karar destek sistemidir. Sistem iki ana aşamadan oluşur:

KL Derecesi Tahmini — Diz röntgeni görüntüsünden Kellgren–Lawrence (KL0–KL4) osteoartrit şiddetini sınıflandırır.
İyileşme Süresi Tahmini — KL derecesi + hasta bilgileri (yaş, cinsiyet, BMI, komorbidite) kullanılarak tahmini iyileşme süresi hafta cinsinden hesaplanır.


🗂️ Repo Yapısı
knee-recovery-ai/
├── web/        # Next.js web uygulaması (TypeScript)
├── mobile/     # React Native mobil uygulama (Expo)
└── model/      # Python model geliştirme (PyTorch + XGBoost)

🧠 Model
BileşenDetayGörüntü ModeliEfficientNetV2-M tabanlı OrdinalNetSınıflandırma YaklaşımıOrdinal (KL0–KL4 sıralı yapı korunur)İyileşme TahminiXGBoost RegressorAçıklanabilirlikGrad-CAM ısı haritasıFinal Macro F10.7097
Model geliştirme sürecinde uygulanan teknikler: veri artırma (CLAHE, crop, rotate, brightness/contrast), label smoothing, Test Time Augmentation (TTA), CleanLab tabanlı etiket kalite analizi, WeightedRandomSampler ve erken durdurma.

🌐 Web Uygulaması (/web)
Next.js + TypeScript ile geliştirilmiştir.
Özellikler:

Kullanıcı kaydı ve oturum yönetimi (NextAuth + bcrypt)
Röntgen görüntüsü yükleme ve hasta bilgisi formu
KL derecesi + iyileşme süresi tahmin ekranı
Grad-CAM ısı haritası ile model açıklanabilirliği
İyileşme trendi dashboard

Teknolojiler: Next.js · TypeScript · Prisma ORM · SQLite · NextAuth
bashcd web
npm install
npm run dev

📱 Mobil Uygulama (/mobile)
React Native + Expo ile geliştirilmiştir.
Özellikler:

JWT tabanlı kimlik doğrulama (Expo SecureStore)
Galeriden veya kameradan röntgen seçimi (Expo ImagePicker)
İyileşme trendi ve günlük tavsiyeler dashboard

Teknolojiler: React Native · Expo · Expo Router · JWT
bashcd mobile
npm install
npx expo start

🤖 Model (/model)
Python + PyTorch ile geliştirilmiştir.
Özellikler:

EfficientNetV2-M tabanlı OrdinalNet eğitimi
CleanLab etiket kalite analizi
XGBoost Regressor ile iyileşme süresi tahmini
FastAPI ile model servis

Kurulum:
bashcd model
python -m venv .venv
.\.venv\Scripts\activate     # Windows
source .venv/bin/activate    # Linux/Mac
pip install -r requirements.txt
python main.py

📊 Sistem Mimarisi
Kullanıcı (Web / Mobil)
        ↓
   FastAPI Sunucusu
        ↓
┌───────────────────────────┐
│  Görüntü Sınıflandırma   │  ← EfficientNetV2-M OrdinalNet
│  KL0 / KL1 / KL2 / KL3 / KL4        │
└───────────┬───────────────┘
            ↓
┌───────────────────────────┐
│  İyileşme Süresi Tahmini │  ← XGBoost Regressor
│  (KL + Yaş + BMI + ...)  │
└───────────────────────────┘
            ↓
     Tahmin Sonucu + Grad-CAM

⚠️ Sınırlılıklar

İyileşme süresi tahmini gerçek klinik veri yerine kural tabanlı sentetik veri üzerinde geliştirilmiştir; klinik doğrulama yapılmamıştır.
Sistem, bağımsız tanı aracı değil; karar destek prototipi olarak değerlendirilmelidir.


🔮 Gelecek Çalışmalar

Pamukkale Üniversitesi Hastanesi'nden gerçek hasta verilerinin entegrasyonu
ConvNeXt / Vision Transformer mimarilerinin karşılaştırılması
Çok modlu hibrit derin öğrenme (görüntü + klinik veri birlikte)
Uzun dönemli iyileşme takibi için platform geliştirme


📄 Lisans
Bu proje akademik amaçlı geliştirilmiştir. Ticari kullanım için izin gereklidir.
