import {
  Image,
  View,
  Text,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
} from 'react-native';
import { useState } from 'react';
import { useRouter } from 'expo-router';
import * as SecureStore from 'expo-secure-store';
import axios from 'axios';
import { API_URL } from '../../constants/api';

export default function LoginScreen() {
  const router = useRouter();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function handleLogin() {
    if (!email || !password) {
      setError('Lütfen tüm alanları doldurun.');
      return;
    }

    setLoading(true);
    setError('');

    try {
      const res = await axios.post(`${API_URL}/api/auth/mobile-login`, {
        email,
        password,
      });

      await SecureStore.setItemAsync('token', res.data.token);
      router.replace('/(app)/dashboard');
    } catch (e: any) {
      setError('Email veya şifre hatalı.');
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
        <View style={styles.logoSection}>
          <Image
            source={require('../../assets/logo-removebg-preview(1).png')}
            style={styles.logo}
            resizeMode="contain"
          />

          <Text style={styles.brand}>KNEED</Text>

          <Text style={styles.subtitle}>
            Yeniden hareket özgürlüğüne kavuşun
          </Text>
        </View>

        <View style={styles.card}>
          <Text style={styles.title}>Hoş Geldiniz</Text>

          <Text style={styles.cardSub}>
            Lütfen klinik hesabınızla giriş yapın.
          </Text>

          <Text style={styles.label}>Email</Text>
          <TextInput
            style={styles.input}
            placeholder="ayse@email.com"
            placeholderTextColor="#a8c8d8"
            value={email}
            onChangeText={setEmail}
            keyboardType="email-address"
            autoCapitalize="none"
          />

          <Text style={styles.label}>Şifre</Text>
          <TextInput
            style={styles.input}
            placeholder="••••••••"
            placeholderTextColor="#a8c8d8"
            value={password}
            onChangeText={setPassword}
            secureTextEntry
          />

          {error ? <Text style={styles.error}>{error}</Text> : null}

          <TouchableOpacity
            style={[styles.button, loading && styles.buttonDisabled]}
            onPress={handleLogin}
            disabled={loading}
          >
            {loading ? (
              <ActivityIndicator color="white" />
            ) : (
              <Text style={styles.buttonText}>Giriş yap</Text>
            )}
          </TouchableOpacity>
        </View>

        <TouchableOpacity onPress={() => router.push('/(auth)/register')}>
          <Text style={styles.link}>
            Hesabın yok mu? <Text style={styles.linkBold}>Kayıt ol</Text>
          </Text>
        </TouchableOpacity>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  flex: {
    flex: 1,
  },

  container: {
    flexGrow: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
    backgroundColor: '#e8f4f8',
  },

  logoSection: {
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 24,
  },

  logo: {
    width: 144,
    height: 144,
    marginBottom: 4,
  },

  brand: {
    fontSize: 24,
    fontWeight: '800',
    color: '#1e6b82',
    letterSpacing: -0.4,
    marginBottom: 4,
  },

  subtitle: {
    fontSize: 13,
    color: '#5a8fa0',
    textAlign: 'center',
  },

  card: {
    width: '100%',
    backgroundColor: 'white',
    borderRadius: 20,
    padding: 24,
    marginBottom: 16,
    shadowColor: '#1e6b82',
    shadowOpacity: 0.08,
    shadowRadius: 12,
    elevation: 3,
  },

  title: {
    fontSize: 20,
    fontWeight: '700',
    color: '#1a3a4a',
    marginBottom: 4,
  },

  cardSub: {
    fontSize: 13,
    color: '#7a9eac',
    marginBottom: 20,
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
    marginTop: 4,
  },

  buttonDisabled: {
    opacity: 0.7,
  },

  buttonText: {
    color: 'white',
    fontWeight: '700',
    fontSize: 15,
  },

  link: {
    fontSize: 13,
    color: '#7a9eac',
  },

  linkBold: {
    color: '#1e6b82',
    fontWeight: '600',
    textDecorationLine: 'underline',
  },
});