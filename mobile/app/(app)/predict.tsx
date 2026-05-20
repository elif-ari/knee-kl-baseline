import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  ScrollView,
  Image,
  Alert,
} from 'react-native';
import { useEffect, useState } from 'react';
import { useRouter } from 'expo-router';
import * as SecureStore from 'expo-secure-store';
import { API_URL } from '../../constants/api';
import * as ImagePicker from 'expo-image-picker';
import axios from 'axios';

type ProfileData = {
  id?: string;
  name?: string;
  email?: string;
  age?: number | string | null;
  birthDate?: string | null;
  gender?: string | null;
};

export default function PredictScreen() {
  const router = useRouter();

  const [image, setImage] = useState<{
    uri: string;
    name: string;
    type: string;
  } | null>(null);

  const [profileLoading, setProfileLoading] = useState(true);

  const [form, setForm] = useState({
    age: '',
    height: '',
    weight: '',
    sex: '',
    diabetes: '0',
    smoker: '0',
  });

  const bmi =
    form.height && form.weight && Number(form.height) > 0
      ? (Number(form.weight) / Math.pow(Number(form.height) / 100, 2)).toFixed(
        1,
      )
      : null;

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    loadProfileData();
  }, []);

  function calculateAge(birthDate: string) {
    const birth = new Date(birthDate);
    const today = new Date();

    let age = today.getFullYear() - birth.getFullYear();
    const monthDiff = today.getMonth() - birth.getMonth();

    if (
      monthDiff < 0 ||
      (monthDiff === 0 && today.getDate() < birth.getDate())
    ) {
      age -= 1;
    }

    return age;
  }

  function mapGenderToSex(gender?: string | null) {
    if (!gender) return '';

    const normalized = gender.toLowerCase();

    if (
      normalized === 'male' ||
      normalized === 'erkek' ||
      normalized === 'man'
    ) {
      return '1';
    }

    if (
      normalized === 'female' ||
      normalized === 'kadın' ||
      normalized === 'kadin' ||
      normalized === 'woman'
    ) {
      return '0';
    }

    return '';
  }

  function getGenderLabel(sex: string) {
    if (sex === '1') return 'Erkek';
    if (sex === '0') return 'Kadın';
    return '—';
  }

  async function loadProfileData() {
    try {
      setProfileLoading(true);

      const token = await SecureStore.getItemAsync('token');

      if (!token) {
        setError('Oturum bulunamadı. Lütfen tekrar giriş yapın.');
        return;
      }

      const res = await axios.get(`${API_URL}/api/me`, {
        headers: {
          Authorization: `Bearer ${token}`,
        },
      });

      const profile: ProfileData | null = res.data;

      console.log('PREDICT PROFILE DATA:', profile);

      const age = profile?.age;
      const birthDate = profile?.birthDate;
      const gender = profile?.gender;

      console.log('PREDICT PROFILE EXTRACTED:', {
        age,
        birthDate,
        gender,
      });

      const calculatedAge =
        age !== null && age !== undefined && String(age).length > 0
          ? String(age)
          : birthDate
            ? String(calculateAge(birthDate))
            : '';

      const mappedSex = mapGenderToSex(gender);

      setForm((prev) => ({
        ...prev,
        age: calculatedAge,
        sex: mappedSex,
      }));
    } catch (e: any) {
      console.log('PREDICT PROFILE URL:', `${API_URL}/api/me`);
      console.log('PREDICT PROFILE ERROR MESSAGE:', e?.message);
      console.log('PREDICT PROFILE ERROR STATUS:', e?.response?.status);
      console.log('PREDICT PROFILE ERROR DATA:', e?.response?.data);

      setError(
        e?.response?.data?.error ||
        e?.response?.data?.detail ||
        e?.response?.data?.message ||
        e?.message ||
        'Profil bilgileri alınamadı.',
      );
    } finally {
      setProfileLoading(false);
    }
  }

  async function pickFromGallery() {
    const { status } = await ImagePicker.requestMediaLibraryPermissionsAsync();

    if (status !== 'granted') {
      Alert.alert(
        'İzin gerekli',
        'Galeri erişimi için izin vermeniz gerekiyor.',
      );
      return;
    }

    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      quality: 0.8,
    });

    if (!result.canceled && result.assets[0]) {
      const asset = result.assets[0];

      setImage({
        uri: asset.uri,
        name: asset.fileName ?? 'xray.jpg',
        type: asset.mimeType ?? 'image/jpeg',
      });
    }
  }

  async function pickFromCamera() {
    const { status } = await ImagePicker.requestCameraPermissionsAsync();

    if (status !== 'granted') {
      Alert.alert(
        'İzin gerekli',
        'Kamera erişimi için izin vermeniz gerekiyor.',
      );
      return;
    }

    const result = await ImagePicker.launchCameraAsync({
      mediaTypes: ['images'],
      quality: 0.8,
    });

    if (!result.canceled && result.assets[0]) {
      const asset = result.assets[0];

      setImage({
        uri: asset.uri,
        name: asset.fileName ?? 'xray.jpg',
        type: asset.mimeType ?? 'image/jpeg',
      });
    }
  }

  function showImageOptions() {
    Alert.alert(
      'Görüntü Seç',
      'Röntgen görüntüsünü nereden yüklemek istersiniz?',
      [
        { text: 'Galeriden Seç', onPress: pickFromGallery },
        { text: 'Kamera ile Çek', onPress: pickFromCamera },
        { text: 'İptal', style: 'cancel' },
      ],
    );
  }

  async function handleSubmit() {
    if (!image) {
      setError('Lütfen bir röntgen görüntüsü seçin.');
      return;
    }

    if (!form.age || !form.sex) {
      setError(
        'Yaş veya cinsiyet bilgisi eksik. Lütfen profil bilgilerinizi kontrol edin.',
      );
      return;
    }

    if (!form.height || !form.weight) {
      setError('Lütfen boy ve kilo bilgilerini doldurun.');
      return;
    }

    if (!bmi) {
      setError('BMI hesaplanamadı. Lütfen boy ve kilo bilgilerini kontrol edin.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      const token = await SecureStore.getItemAsync('token');

      if (!token) {
        setError('Oturum bulunamadı. Lütfen tekrar giriş yapın.');
        return;
      }

      const formData = new FormData();

      const imageUri = image.uri;
      const rawName = image.name || imageUri.split('/').pop() || 'xray.jpg';

      const safeName = rawName.includes('.') ? rawName : `${rawName}.jpg`;

      const safeType =
        image.type && image.type.includes('/')
          ? image.type
          : safeName.toLowerCase().endsWith('.png')
            ? 'image/png'
            : 'image/jpeg';

      formData.append('image', {
        uri: imageUri,
        name: safeName,
        type: safeType,
      } as any);

      formData.append('age', String(form.age));
      formData.append('bmi', String(bmi));
      formData.append('sex', String(form.sex));
      formData.append('diabetes', String(form.diabetes));
      formData.append('smoker', String(form.smoker));

      console.log('ACTIVE API_URL:', API_URL);
      console.log('MOBILE PREDICT FULL URL:', `${API_URL}/api/predict`);
      console.log('MOBILE PREDICT PAYLOAD:', {
        url: `${API_URL}/api/predict`,
        age: form.age,
        sex: form.sex,
        sexLabel: getGenderLabel(form.sex),
        height: form.height,
        weight: form.weight,
        bmi,
        diabetes: form.diabetes,
        smoker: form.smoker,
        imageExists: !!image,
        imageUri,
        imageName: safeName,
        imageType: safeType,
      });

      const response = await fetch(`${API_URL}/api/predict`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
        },
        body: formData,
      });

      const responseText = await response.text();

      console.log('MOBILE PREDICT STATUS:', response.status);
      console.log('MOBILE PREDICT RAW RESPONSE:', responseText);

      let result: any = null;

      try {
        result = responseText ? JSON.parse(responseText) : null;
      } catch {
        throw new Error('Sunucudan geçersiz cevap geldi.');
      }

      if (!response.ok) {
        throw new Error(
          result?.error ||
          result?.detail ||
          result?.message ||
          `Tahmin isteği başarısız. Status: ${response.status}`,
        );
      }

      console.log('MOBILE PREDICT DATA:', result);

      if (result?.overlay_base64) {
        await SecureStore.setItemAsync('lastOverlay', result.overlay_base64);
      }

      router.push(
        `/(app)/result?score=${result.score}&durationMin=${result.durationMin}&durationMax=${result.durationMax}&confidence=${result.confidence}&id=${result.id}`,
      );
    } catch (e: any) {
      console.log('MOBILE PREDICT ERROR MESSAGE:', e?.message);
      console.log('MOBILE PREDICT ERROR:', e);

      setError(e?.message || 'Tahmin alınırken bağlantı hatası oluştu.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <Text style={styles.pageTitle}>Tahmin Al</Text>
      <Text style={styles.pageSub}>
        Röntgen görüntünüzü yükleyerek yapay zeka destekli iyileşme tahmini
        oluşturun.
      </Text>

      <TouchableOpacity style={styles.imagePicker} onPress={showImageOptions}>
        {image ? (
          <Image source={{ uri: image.uri }} style={styles.imagePreview} />
        ) : (
          <View style={styles.imagePlaceholder}>
            <Text style={styles.imageIcon}>🦴</Text>
            <Text style={styles.imagePickerText}>Röntgen görüntüsü yükle</Text>
            <Text style={styles.imagePickerSub}>Galeri veya kamera</Text>
          </View>
        )}
      </TouchableOpacity>

      {image ? (
        <TouchableOpacity
          onPress={showImageOptions}
          style={styles.changeImageBtn}
        >
          <Text style={styles.changeImageText}>Görüntüyü değiştir</Text>
        </TouchableOpacity>
      ) : null}

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Hasta Bilgileri</Text>

        {profileLoading ? (
          <View style={styles.profileLoadingBox}>
            <ActivityIndicator color="#1e8fa8" />
            <Text style={styles.profileLoadingText}>
              Profil bilgileri yükleniyor...
            </Text>
          </View>
        ) : null}

        <View style={styles.row}>
          <View style={styles.half}>
            <Text style={styles.label}>Yaş</Text>
            <View style={styles.readOnlyInput}>
              <Text
                style={[
                  styles.readOnlyText,
                  !form.age && styles.readOnlyPlaceholder,
                ]}
              >
                {form.age || '—'}
              </Text>
            </View>
          </View>

          <View style={styles.half}>
            <Text style={styles.label}>Cinsiyet</Text>
            <View style={styles.readOnlyInput}>
              <Text
                style={[
                  styles.readOnlyText,
                  !form.sex && styles.readOnlyPlaceholder,
                ]}
              >
                {getGenderLabel(form.sex)}
              </Text>
            </View>
          </View>
        </View>

        <View style={styles.row}>
          <View style={styles.half}>
            <Text style={styles.label}>Boy (cm)</Text>
            <TextInput
              style={styles.input}
              placeholder="175"
              placeholderTextColor="#a8c8d8"
              value={form.height}
              onChangeText={(v) => setForm({ ...form, height: v })}
              keyboardType="numeric"
            />
          </View>

          <View style={styles.half}>
            <Text style={styles.label}>Kilo (kg)</Text>
            <TextInput
              style={styles.input}
              placeholder="80"
              placeholderTextColor="#a8c8d8"
              value={form.weight}
              onChangeText={(v) => setForm({ ...form, weight: v })}
              keyboardType="numeric"
            />
          </View>
        </View>

        <View style={styles.bmiBox}>
          <Text style={styles.label}>BMI</Text>

          <View style={[styles.bmiValue, bmi ? styles.bmiValueActive : null]}>
            <Text
              style={[
                styles.bmiText,
                bmi ? styles.bmiTextActive : styles.bmiTextPassive,
              ]}
            >
              {bmi ?? '—'}
            </Text>

            {bmi ? (
              <View style={styles.bmiTag}>
                <Text
                  style={[
                    styles.bmiTagText,
                    Number(bmi) < 18.5
                      ? styles.bmiUnder
                      : Number(bmi) < 25
                        ? styles.bmiNormal
                        : Number(bmi) < 30
                          ? styles.bmiOver
                          : styles.bmiObese,
                  ]}
                >
                  {Number(bmi) < 18.5
                    ? 'Zayıf'
                    : Number(bmi) < 25
                      ? 'Normal'
                      : Number(bmi) < 30
                        ? 'Fazla kilolu'
                        : 'Obez'}
                </Text>
              </View>
            ) : null}
          </View>
        </View>

        <Text style={styles.label}>Diyabet</Text>
        <View style={styles.toggleRow}>
          {[
            { label: 'Yok', value: '0' },
            { label: 'Var', value: '1' },
          ].map((opt) => (
            <TouchableOpacity
              key={opt.value}
              style={[
                styles.toggleBtn,
                form.diabetes === opt.value && styles.toggleActive,
              ]}
              onPress={() => setForm({ ...form, diabetes: opt.value })}
            >
              <Text
                style={[
                  styles.toggleText,
                  form.diabetes === opt.value && styles.toggleTextActive,
                ]}
              >
                {opt.label}
              </Text>
            </TouchableOpacity>
          ))}
        </View>

        <Text style={styles.label}>Sigara</Text>
        <View style={styles.toggleRow}>
          {[
            { label: 'Hayır', value: '0' },
            { label: 'Evet', value: '1' },
          ].map((opt) => (
            <TouchableOpacity
              key={opt.value}
              style={[
                styles.toggleBtn,
                form.smoker === opt.value && styles.toggleActive,
              ]}
              onPress={() => setForm({ ...form, smoker: opt.value })}
            >
              <Text
                style={[
                  styles.toggleText,
                  form.smoker === opt.value && styles.toggleTextActive,
                ]}
              >
                {opt.label}
              </Text>
            </TouchableOpacity>
          ))}
        </View>
      </View>

      {error ? <Text style={styles.error}>{error}</Text> : null}

      <TouchableOpacity
        style={[styles.button, loading && { opacity: 0.6 }]}
        onPress={handleSubmit}
        disabled={loading}
      >
        {loading ? (
          <ActivityIndicator color="white" />
        ) : (
          <Text style={styles.buttonText}>Tahmin Al →</Text>
        )}
      </TouchableOpacity>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#f0f7fa' },

  content: { padding: 20, paddingBottom: 40 },

  pageTitle: {
    fontSize: 26,
    fontWeight: '800',
    color: '#1a3a4a',
    marginBottom: 4,
  },

  pageSub: {
    fontSize: 13,
    color: '#7a9eac',
    marginBottom: 20,
    lineHeight: 19,
  },

  imagePicker: {
    borderRadius: 16,
    overflow: 'hidden',
    marginBottom: 8,
    borderWidth: 1.5,
    borderColor: '#d0e8f0',
    borderStyle: 'dashed',
  },

  imagePlaceholder: {
    height: 160,
    backgroundColor: 'white',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
  },

  imageIcon: { fontSize: 36 },

  imagePickerText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#1e8fa8',
  },

  imagePickerSub: { fontSize: 12, color: '#7a9eac' },

  imagePreview: { width: '100%', height: 200 },

  changeImageBtn: { alignItems: 'center', marginBottom: 16 },

  changeImageText: {
    fontSize: 13,
    color: '#1e8fa8',
    textDecorationLine: 'underline',
  },

  card: {
    backgroundColor: 'white',
    borderRadius: 16,
    padding: 20,
    borderWidth: 1,
    borderColor: '#d8edf4',
    marginBottom: 16,
  },

  cardTitle: {
    fontSize: 16,
    fontWeight: '700',
    color: '#1a3a4a',
    marginBottom: 16,
  },

  profileLoadingBox: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: '#eef8fb',
    borderRadius: 12,
    padding: 10,
    marginBottom: 14,
  },

  profileLoadingText: {
    fontSize: 12,
    color: '#5a8fa0',
  },

  row: {
    flexDirection: 'row',
    gap: 12,
  },

  half: {
    flex: 1,
  },

  label: {
    fontSize: 13,
    fontWeight: '600',
    color: '#1a3a4a',
    marginBottom: 6,
  },

  input: {
    height: 46,
    borderWidth: 1.5,
    borderColor: '#d0e8f0',
    borderRadius: 12,
    paddingHorizontal: 14,
    fontSize: 14,
    color: '#1a3a4a',
    backgroundColor: '#f7fbfd',
    marginBottom: 14,
  },

  readOnlyInput: {
    height: 46,
    borderWidth: 1.5,
    borderColor: '#d0e8f0',
    borderRadius: 12,
    paddingHorizontal: 14,
    justifyContent: 'center',
    backgroundColor: '#eef8fb',
    marginBottom: 14,
  },

  readOnlyText: {
    fontSize: 14,
    color: '#1e6b82',
    fontWeight: '700',
  },

  readOnlyPlaceholder: {
    color: '#a8c8d8',
  },

  bmiBox: { marginBottom: 14 },

  bmiValue: {
    height: 46,
    borderWidth: 1.5,
    borderColor: '#d0e8f0',
    borderRadius: 12,
    paddingHorizontal: 14,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: '#f7fbfd',
  },

  bmiValueActive: {
    borderColor: '#1e8fa8',
    backgroundColor: '#eef8fb',
  },

  bmiText: {
    fontSize: 17,
    fontWeight: '600',
  },

  bmiTextActive: {
    color: '#1e6b82',
  },

  bmiTextPassive: {
    color: '#a8c8d8',
  },

  bmiTag: {
    paddingHorizontal: 10,
    paddingVertical: 2,
    borderRadius: 20,
    backgroundColor: '#f0f7fa',
  },

  bmiTagText: {
    fontSize: 11,
  },

  bmiUnder: {
    color: '#f59e0b',
  },

  bmiNormal: {
    color: '#1e8fa8',
  },

  bmiOver: {
    color: '#f97316',
  },

  bmiObese: {
    color: '#ef4444',
  },

  toggleRow: {
    flexDirection: 'row',
    gap: 10,
    marginBottom: 14,
  },

  toggleBtn: {
    flex: 1,
    height: 42,
    borderRadius: 12,
    borderWidth: 1.5,
    borderColor: '#d0e8f0',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#f7fbfd',
  },

  toggleActive: {
    backgroundColor: '#eef8fb',
    borderColor: '#1e8fa8',
  },

  toggleText: {
    fontSize: 14,
    color: '#5a8fa0',
    fontWeight: '500',
  },

  toggleTextActive: {
    color: '#1e8fa8',
    fontWeight: '700',
  },

  error: {
    fontSize: 12,
    color: '#dc2626',
    backgroundColor: '#fef2f2',
    padding: 10,
    borderRadius: 8,
    marginBottom: 12,
  },

  button: {
    height: 46,
    borderRadius: 23,
    backgroundColor: '#1e8fa8',
    alignItems: 'center',
    justifyContent: 'center',
  },

  buttonText: {
    color: 'white',
    fontWeight: '700',
    fontSize: 15,
  },
});