import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
} from "react-native";
import { useState } from "react";
import { useRouter } from "expo-router";
import axios from "axios";
import { API_URL } from "../../constants/api";

type Gender = "female" | "male" | "";

export default function RegisterScreen() {
  const router = useRouter();

  const [form, setForm] = useState({
    name: "",
    email: "",
    birthDate: "",
    gender: "" as Gender,
    password: "",
    passwordConfirm: "",
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function convertBirthDateToIso(value: string) {
    const parts = value.split(".");

    if (parts.length !== 3) {
      return null;
    }

    const [day, month, year] = parts;

    if (!day || !month || !year) {
      return null;
    }

    if (day.length !== 2 || month.length !== 2 || year.length !== 4) {
      return null;
    }

    const dayNumber = Number(day);
    const monthNumber = Number(month);
    const yearNumber = Number(year);

    if (
      Number.isNaN(dayNumber) ||
      Number.isNaN(monthNumber) ||
      Number.isNaN(yearNumber)
    ) {
      return null;
    }

    if (dayNumber < 1 || dayNumber > 31) {
      return null;
    }

    if (monthNumber < 1 || monthNumber > 12) {
      return null;
    }

    if (yearNumber < 1900 || yearNumber > new Date().getFullYear()) {
      return null;
    }

    return `${year}-${month}-${day}`;
  }
  function calculateAgeFromBirthDate(value: string) {
    const birth = new Date(value);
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

  function isPasswordValid(password: string) {
    const hasMinLength = password.length >= 8;
    const hasUppercase = /[A-ZÇĞİÖŞÜ]/.test(password);
    const hasNumber = /\d/.test(password);

    return hasMinLength && hasUppercase && hasNumber;
  }

  async function handleRegister() {
    if (
      !form.name ||
      !form.email ||
      !form.birthDate ||
      !form.gender ||
      !form.password ||
      !form.passwordConfirm
    ) {
      setError("Lütfen tüm alanları doldurun.");
      return;
    }

    if (form.password !== form.passwordConfirm) {
      setError("Şifreler eşleşmiyor.");
      return;
    }

    if (!isPasswordValid(form.password)) {
      setError(
        "Şifreniz en az 8 karakter, bir büyük harf ve bir rakam içermelidir.",
      );
      return;
    }

    const birthDateIso = convertBirthDateToIso(form.birthDate);

    if (!birthDateIso) {
      setError("Lütfen doğum tarihini gg.aa.yyyy formatında girin.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const age = calculateAgeFromBirthDate(birthDateIso);

      const payload = {
        name: form.name.trim(),
        email: form.email.trim().toLowerCase(),
        password: form.password,
        age,
        gender: form.gender,
      };

      console.log("REGISTER PAYLOAD:", payload);

      await axios.post(`${API_URL}/api/register`, payload);

      router.replace("/(auth)/login");
    } catch (e: any) {
      const msg =
        e?.response?.data?.error ??
        e?.response?.data?.message ??
        e?.message ??
        "Bir hata oluştu.";

      console.log("REGISTER ERROR:", msg, e?.response?.status);
      setError(Array.isArray(msg) ? msg.join("\n") : msg);
    } finally {
      setLoading(false);
    }
  }

  return (
    <KeyboardAvoidingView
      style={{ flex: 1 }}
      behavior={Platform.OS === "ios" ? "padding" : "height"}  // Android için "height" ekle
    >
      <ScrollView
        contentContainerStyle={styles.container}
        keyboardShouldPersistTaps="handled"
        automaticallyAdjustKeyboardInsets={true}  // ← bunu ekle
      >
        <Text style={styles.brand}>KNEED</Text>

        <Text style={styles.subtitle}>
          İyileşme yolculuğunuza bugün başlayın
        </Text>

        <View style={styles.card}>
          <Text style={styles.title}>Yeni Hesap Oluştur</Text>

          <Text style={styles.label}>Ad Soyad</Text>
          <TextInput
            style={styles.input}
            placeholder="Ayşe Yılmaz"
            placeholderTextColor="#a8c8d8"
            value={form.name}
            onChangeText={(v) => setForm({ ...form, name: v })}
          />

          <Text style={styles.label}>Email</Text>
          <TextInput
            style={styles.input}
            placeholder="ayse@email.com"
            placeholderTextColor="#a8c8d8"
            value={form.email}
            onChangeText={(v) => setForm({ ...form, email: v })}
            keyboardType="email-address"
            autoCapitalize="none"
          />

          <View style={styles.row}>
            <View style={styles.half}>
              <Text style={styles.label}>Doğum Tarihi</Text>
              <TextInput
                style={styles.input}
                placeholder="gg.aa.yyyy"
                placeholderTextColor="#a8c8d8"
                value={form.birthDate}
                onChangeText={(v) => setForm({ ...form, birthDate: v })}
                keyboardType="numbers-and-punctuation"
                maxLength={10}
              />
            </View>

            <View style={styles.half}>
              <Text style={styles.label}>Cinsiyet</Text>

              <View style={styles.genderRow}>
                <TouchableOpacity
                  style={[
                    styles.genderButton,
                    form.gender === "female" && styles.genderButtonActive,
                  ]}
                  onPress={() => setForm({ ...form, gender: "female" })}
                >
                  <Text
                    style={[
                      styles.genderText,
                      form.gender === "female" && styles.genderTextActive,
                    ]}
                  >
                    Kadın
                  </Text>
                </TouchableOpacity>

                <TouchableOpacity
                  style={[
                    styles.genderButton,
                    form.gender === "male" && styles.genderButtonActive,
                  ]}
                  onPress={() => setForm({ ...form, gender: "male" })}
                >
                  <Text
                    style={[
                      styles.genderText,
                      form.gender === "male" && styles.genderTextActive,
                    ]}
                  >
                    Erkek
                  </Text>
                </TouchableOpacity>
              </View>
            </View>
          </View>

          <View style={styles.row}>
            <View style={styles.half}>
              <Text style={styles.label}>Şifre</Text>
              <TextInput
                style={styles.input}
                placeholder="••••••••"
                placeholderTextColor="#a8c8d8"
                value={form.password}
                onChangeText={(v) => setForm({ ...form, password: v })}
                secureTextEntry
              />
            </View>

            <View style={styles.half}>
              <Text style={styles.label}>Şifre Tekrar</Text>
              <TextInput
                style={styles.input}
                placeholder="••••••••"
                placeholderTextColor="#a8c8d8"
                value={form.passwordConfirm}
                onChangeText={(v) =>
                  setForm({ ...form, passwordConfirm: v })
                }
                secureTextEntry
              />
            </View>
          </View>

          <View style={styles.infoBox}>
            <Text style={styles.infoText}>
              Şifreniz en az 8 karakter uzunluğunda olmalı, en az bir büyük harf
              ve bir rakam içermelidir.
            </Text>
          </View>

          {error ? <Text style={styles.error}>{error}</Text> : null}

          <TouchableOpacity
            style={[styles.button, loading && styles.buttonDisabled]}
            onPress={handleRegister}
            disabled={loading}
          >
            {loading ? (
              <ActivityIndicator color="white" />
            ) : (
              <Text style={styles.buttonText}>KAYIT OL</Text>
            )}
          </TouchableOpacity>
        </View>

        <TouchableOpacity onPress={() => router.push("/(auth)/login")}>
          <Text style={styles.link}>
            Zaten hesabın var mı? <Text style={styles.linkBold}>Giriş yap</Text>
          </Text>
        </TouchableOpacity>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: {
    flexGrow: 1,
    alignItems: "center",
    justifyContent: "center",
    padding: 24,
    backgroundColor: "#e8f4f8",
  },

  brand: {
    fontSize: 22,
    fontWeight: "800",
    color: "#1e6b82",
    marginBottom: 4,
  },

  subtitle: {
    fontSize: 13,
    color: "#5a8fa0",
    marginBottom: 24,
  },

  card: {
    width: "100%",
    backgroundColor: "white",
    borderRadius: 20,
    padding: 24,
    marginBottom: 16,
    shadowColor: "#1e6b82",
    shadowOpacity: 0.08,
    shadowRadius: 12,
    elevation: 3,
  },

  title: {
    fontSize: 20,
    fontWeight: "700",
    color: "#1a3a4a",
    marginBottom: 16,
  },

  row: {
    flexDirection: "row",
    gap: 12,
  },

  half: {
    flex: 1,
  },

  label: {
    fontSize: 13,
    fontWeight: "600",
    color: "#1a3a4a",
    marginBottom: 6,
  },

  input: {
    height: 46,
    borderWidth: 1.5,
    borderColor: "#d0e8f0",
    borderRadius: 12,
    paddingHorizontal: 14,
    fontSize: 14,
    color: "#1a3a4a",
    backgroundColor: "#f7fbfd",
    marginBottom: 14,
  },

  genderRow: {
    flexDirection: "row",
    gap: 8,
    marginBottom: 14,
  },

  genderButton: {
    flex: 1,
    height: 46,
    borderWidth: 1.5,
    borderColor: "#d0e8f0",
    borderRadius: 12,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#f7fbfd",
  },

  genderButtonActive: {
    backgroundColor: "#1e8fa8",
    borderColor: "#1e8fa8",
  },

  genderText: {
    fontSize: 13,
    fontWeight: "700",
    color: "#1a3a4a",
  },

  genderTextActive: {
    color: "white",
  },

  infoBox: {
    backgroundColor: "#eef8fb",
    borderWidth: 1,
    borderColor: "#c8e8f2",
    borderRadius: 12,
    padding: 12,
    marginBottom: 14,
  },

  infoText: {
    fontSize: 12,
    color: "#4a8a9e",
    lineHeight: 18,
  },

  error: {
    fontSize: 12,
    color: "#dc2626",
    backgroundColor: "#fef2f2",
    padding: 10,
    borderRadius: 8,
    marginBottom: 12,
  },

  button: {
    height: 46,
    borderRadius: 23,
    backgroundColor: "#1e8fa8",
    alignItems: "center",
    justifyContent: "center",
    marginTop: 4,
  },

  buttonDisabled: {
    opacity: 0.7,
  },

  buttonText: {
    color: "white",
    fontWeight: "800",
    fontSize: 14,
    letterSpacing: 1,
  },

  link: {
    fontSize: 13,
    color: "#7a9eac",
  },

  linkBold: {
    color: "#1e6b82",
    fontWeight: "600",
    textDecorationLine: "underline",
  },
});