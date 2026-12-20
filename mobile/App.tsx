import React, { useState, useEffect } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  Modal,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as ImageManipulator from 'expo-image-manipulator';
import { Buffer } from 'buffer';

const jpeg = require('jpeg-js');

type TopCandidate = {
  nombre: string;
  confianza: number;
};

type SceneInfo = {
  hay_persona: boolean;
  personas_detectadas: number;
  hay_animal: boolean;
  animales: { animal: string; confianza: number }[];
  objetos: { objeto: string; confianza: number; ubicacion: string }[];
  resumen?: string;
};

type Result = {
  status: string;
  registrado: boolean;
  nombre: string | null;
  confianza: number;
  aviso: string;
  advertencia?: string | null;
  modelo?: string;
  top_candidatos?: TopCandidate[];
  escena?: SceneInfo | null;
};

export default function App() {
  const [url, setUrl] = useState('http://<IP_LOCAL>:8000');
  const [token, setToken] = useState('');
  const [consent, setConsent] = useState(true);
  const [matrixMode, setMatrixMode] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [photo, setPhoto] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [loading, setLoading] = useState(false);
  const [apiConnected, setApiConnected] = useState<boolean | null>(null);
  const [activeModel, setActiveModel] = useState<string>('Vision Transformer (ViT)');

  useEffect(() => {
    checkHealth(true);
  }, []);

  async function checkHealth(silent = false) {
    try {
      const cleanUrl = url.trim().replace(/\/$/, '');
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 5000);
      const response = await fetch(`${cleanUrl}/health`, {
        method: 'GET',
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (response.ok) {
        const data = await response.json();
        setApiConnected(true);
        if (data.active_model) setActiveModel(data.active_model);
        if (!silent) {
          Alert.alert(
            'Conectado',
            `Servidor activo.\nModelo: ${data.active_model || activeModel}\nClases: ${data.classes_count}`
          );
        }
      } else {
        setApiConnected(false);
        if (!silent) Alert.alert('Error', `El servidor respondió HTTP ${response.status}`);
      }
    } catch {
      setApiConnected(false);
      if (!silent) {
        Alert.alert(
          'Sin conexión',
          `No se pudo conectar a ${url}.\nRevisa que tu PC y celular estén en el mismo Wi-Fi.`
        );
      }
    }
  }

  async function capturePhoto(fromGallery: boolean) {
    if (!consent) {
      Alert.alert('Consentimiento requerido', 'Activa el consentimiento en Ajustes (⚙️).');
      setSettingsOpen(true);
      return;
    }
    if (!fromGallery) {
      const permission = await ImagePicker.requestCameraPermissionsAsync();
      if (!permission.granted) {
        Alert.alert('Permiso de cámara', 'Activa el permiso de cámara en los ajustes del teléfono.');
        return;
      }
    }
    const picker = fromGallery
      ? ImagePicker.launchImageLibraryAsync({
          mediaTypes: ImagePicker.MediaTypeOptions.Images,
          allowsEditing: false,
          quality: 0.9,
        })
      : ImagePicker.launchCameraAsync({
          mediaTypes: ImagePicker.MediaTypeOptions.Images,
          allowsEditing: false,
          quality: 0.9,
        });

    const picked = await picker;
    if (!picked.canceled && picked.assets.length > 0) {
      const uri = picked.assets[0].uri;
      setPhoto(uri);
      setResult(null);
      await analyzePhoto(uri);
    }
  }

  async function analyzePhoto(targetUri?: string) {
    const uri = targetUri || photo;
    if (!uri) return;
    setLoading(true);
    setResult(null);

    try {
      const cleanUrl = url.trim().replace(/\/$/, '');
      const abort = new AbortController();
      const timer = setTimeout(() => abort.abort(), 30000);
      let response: Response;

      if (matrixMode) {
        const manipulated = await ImageManipulator.manipulateAsync(
          uri,
          [{ resize: { width: 128, height: 128 } }],
          { format: ImageManipulator.SaveFormat.JPEG, compress: 0.9, base64: true }
        );
        if (!manipulated.base64) throw new Error('No se pudo procesar la imagen.');
        const rawBuffer = Buffer.from(manipulated.base64, 'base64');
        const decoded = jpeg.decode(rawBuffer, { useTArray: true });
        const pixels: number[] = new Array(128 * 128 * 3);
        for (let i = 0; i < 128 * 128; i++) {
          pixels[3 * i] = decoded.data[4 * i];
          pixels[3 * i + 1] = decoded.data[4 * i + 1];
          pixels[3 * i + 2] = decoded.data[4 * i + 2];
        }
        response = await fetch(`${cleanUrl}/predict`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-API-Key': token.trim(),
          },
          body: JSON.stringify({ width: 128, height: 128, channels: 3, pixels }),
          signal: abort.signal,
        });
      } else {
        const formData = new FormData();
        formData.append('file', {
          uri,
          name: 'scan.jpg',
          type: 'image/jpeg',
        } as any);
        response = await fetch(`${cleanUrl}/predict_photo`, {
          method: 'POST',
          headers: {
            'X-API-Key': token.trim(),
          },
          body: formData,
          signal: abort.signal,
        });
      }
      clearTimeout(timer);

      if (!response.ok) {
        const txt = await response.text();
        throw new Error(`Error ${response.status}: ${txt.slice(0, 140)}`);
      }
      const data = (await response.json()) as Result;
      setApiConnected(true);
      setResult(data);
    } catch (e: any) {
      setApiConnected(false);
      Alert.alert(
        'No se pudo analizar',
        'Verifica la conexión con el servidor en Ajustes (⚙️).\n\nDetalle: ' + String(e?.message || e)
      );
    } finally {
      setLoading(false);
    }
  }

  const confPct = result ? Math.round(result.confianza * 100) : 0;

  return (
    <SafeAreaView style={styles.page}>
      <StatusBar barStyle="light-content" backgroundColor="#06101E" />

      {/* Barra superior minimalista */}
      <View style={styles.topBar}>
        <View style={styles.brandRow}>
          <View style={styles.logoCircle}>
            <Text style={styles.logoText}>dV</Text>
          </View>
          <View>
            <Text style={styles.appName}>duocVision</Text>
            <View style={styles.statusRow}>
              <View
                style={[
                  styles.statusDot,
                  apiConnected === true
                    ? styles.dotOk
                    : apiConnected === false
                    ? styles.dotErr
                    : styles.dotWait,
                ]}
              />
              <Text style={styles.statusLabel}>
                {apiConnected === true
                  ? activeModel
                  : apiConnected === false
                  ? 'Sin conexión · toca ⚙️'
                  : 'Conectando...'}
              </Text>
            </View>
          </View>
        </View>

        <TouchableOpacity
          style={styles.gearBtn}
          onPress={() => setSettingsOpen(true)}
          accessibilityLabel="Ajustes"
        >
          <Text style={styles.gearIcon}>⚙️</Text>
        </TouchableOpacity>
      </View>

      <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
        {/* Visor principal de foto */}
        <TouchableOpacity
          style={styles.scannerCard}
          activeOpacity={0.85}
          onPress={() => capturePhoto(false)}
        >
          {photo ? (
            <Image source={{ uri: photo }} style={styles.previewImg} resizeMode="cover" />
          ) : (
            <View style={styles.emptyScanner}>
              <View style={styles.scanFrame}>
                <Text style={styles.scanEmoji}>📷</Text>
              </View>
              <Text style={styles.emptyTitle}>Toca para escanear</Text>
              <Text style={styles.emptyHint}>Identificación facial + análisis de escena</Text>
            </View>
          )}
          {loading && (
            <View style={styles.loadingOverlay}>
              <ActivityIndicator size="large" color="#5FDEDF" />
              <Text style={styles.loadingText}>Analizando rostro...</Text>
            </View>
          )}
        </TouchableOpacity>

        {/* Acciones limpias */}
        <View style={styles.actionsRow}>
          <TouchableOpacity
            style={styles.primaryBtn}
            onPress={() => capturePhoto(false)}
            disabled={loading}
          >
            <Text style={styles.primaryBtnText}>📷 Escanear</Text>
          </TouchableOpacity>

          <TouchableOpacity
            style={styles.secondaryBtn}
            onPress={() => capturePhoto(true)}
            disabled={loading}
          >
            <Text style={styles.secondaryBtnText}>🖼️ Galería</Text>
          </TouchableOpacity>
        </View>

        {/* Tarjeta de resultado limpia */}
        {result && (
          <View
            style={[
              styles.resultCard,
              result.registrado
                ? styles.resultOk
                : result.status === 'sin_rostro' || result.status === 'varios_rostros'
                ? styles.resultWarn
                : styles.resultNo,
            ]}
          >
            <View style={styles.resultTop}>
              <Text style={styles.resultBadge}>
                {result.registrado
                  ? 'IDENTIFICADO'
                  : result.status === 'sin_rostro'
                  ? 'SIN ROSTRO'
                  : result.status === 'varios_rostros'
                  ? 'VARIOS ROSTROS'
                  : 'NO REGISTRADO'}
              </Text>
              {result.confianza > 0 && (
                <Text style={styles.confBadge}>{confPct}%</Text>
              )}
            </View>

            <Text style={styles.resultName}>
              {result.nombre ||
                (result.status === 'sin_rostro'
                  ? 'No se detectó rostro'
                  : 'Persona no registrada')}
            </Text>

            {result.confianza > 0 && (
              <View style={styles.barTrack}>
                <View
                  style={[
                    styles.barFill,
                    {
                      width: `${Math.min(100, Math.max(4, confPct))}%`,
                      backgroundColor: result.registrado ? '#34D399' : '#F87171',
                    },
                  ]}
                />
              </View>
            )}

            <Text style={styles.resultHint}>{result.aviso}</Text>
            {result.advertencia ? (
              <Text style={styles.warnHint}>⚠️ {result.advertencia}</Text>
            ) : null}

            {/* Chips de escena (persona, animales, objetos) */}
            {result.escena && (
              <>
                {result.escena.resumen ? (
                  <Text style={styles.sceneSummary}>{result.escena.resumen}</Text>
                ) : null}
                <View style={styles.chipsWrap}>
                  <View style={styles.chip}>
                    <Text style={styles.chipText}>
                      {result.escena.hay_persona
                        ? `👤 ${result.escena.personas_detectadas} persona${
                            result.escena.personas_detectadas > 1 ? 's' : ''
                          }`
                        : '🚫 Sin personas'}
                    </Text>
                  </View>

                  {result.escena.animales.map((a, idx) => (
                    <View key={`an-${idx}`} style={[styles.chip, styles.chipAnimal]}>
                      <Text style={styles.chipText}>
                        🐾 {a.animal} ({Math.round(a.confianza * 100)}%)
                      </Text>
                    </View>
                  ))}

                  {result.escena.objetos.slice(0, 4).map((o, idx) => (
                    <View key={`ob-${idx}`} style={styles.chip}>
                      <Text style={styles.chipText}>
                        {o.ubicacion === 'cerca de la cara' ? '📍 ' : '• '}
                        {o.objeto}
                      </Text>
                    </View>
                  ))}
                </View>
              </>
            )}

            {/* Top candidatos compacto */}
            {result.top_candidatos && result.top_candidatos.length > 0 && (
              <View style={styles.topBox}>
                {result.top_candidatos.map((c, idx) => (
                  <View key={idx} style={styles.topRow}>
                    <Text style={styles.topName}>{c.nombre}</Text>
                    <Text style={styles.topVal}>{(c.confianza * 100).toFixed(1)}%</Text>
                  </View>
                ))}
              </View>
            )}
          </View>
        )}
      </ScrollView>

      {/* Modal de Ajustes (oculto para mantener la pantalla limpia) */}
      <Modal
        visible={settingsOpen}
        animationType="slide"
        transparent
        onRequestClose={() => setSettingsOpen(false)}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <View style={styles.modalHeader}>
              <Text style={styles.modalTitle}>Ajustes de Conexión</Text>
              <TouchableOpacity onPress={() => setSettingsOpen(false)}>
                <Text style={styles.closeBtn}>✕</Text>
              </TouchableOpacity>
            </View>

            <Text style={styles.fieldLabel}>Servidor Backend (IP y Puerto)</Text>
            <TextInput
              style={styles.input}
              value={url}
              onChangeText={(t: string) => {
                setUrl(t);
                setApiConnected(null);
              }}
              autoCapitalize="none"
              keyboardType="url"
              placeholder="http://<IP_LOCAL>:8000"
              placeholderTextColor="#64748B"
            />

            <Text style={styles.fieldLabel}>Token de acceso</Text>
            <TextInput
              style={styles.input}
              value={token}
              onChangeText={setToken}
              secureTextEntry
              autoCapitalize="none"
              placeholder="Configura tu API_TOKEN"
              placeholderTextColor="#64748B"
            />

            <View style={styles.switchRow}>
              <Text style={styles.switchLabel}>Consentimiento de uso académico</Text>
              <Switch
                value={consent}
                onValueChange={setConsent}
                thumbColor={consent ? '#5FDEDF' : '#94A3B8'}
                trackColor={{ false: '#334155', true: '#006CB5' }}
              />
            </View>

            <View style={styles.switchRow}>
              <Text style={styles.switchLabel}>Modo matriz 128×128 (pauta)</Text>
              <Switch
                value={matrixMode}
                onValueChange={setMatrixMode}
                thumbColor={matrixMode ? '#FFB800' : '#94A3B8'}
                trackColor={{ false: '#334155', true: '#7A5900' }}
              />
            </View>

            <TouchableOpacity
              style={styles.testBtn}
              onPress={() => checkHealth(false)}
            >
              <Text style={styles.testBtnText}>Probar conexión</Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={styles.saveBtn}
              onPress={() => {
                setSettingsOpen(false);
                checkHealth(true);
              }}
            >
              <Text style={styles.saveBtnText}>Listo</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  page: { flex: 1, backgroundColor: '#06101E' },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 20,
    paddingTop: 14,
    paddingBottom: 10,
  },
  brandRow: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  logoCircle: {
    width: 40,
    height: 40,
    borderRadius: 12,
    backgroundColor: '#006CB5',
    alignItems: 'center',
    justifyContent: 'center',
  },
  logoText: { color: '#FFFFFF', fontWeight: '900', fontSize: 16 },
  appName: { color: '#F8FAFC', fontSize: 20, fontWeight: '800', letterSpacing: -0.3 },
  statusRow: { flexDirection: 'row', alignItems: 'center', gap: 6, marginTop: 2 },
  statusDot: { width: 7, height: 7, borderRadius: 4 },
  dotOk: { backgroundColor: '#34D399' },
  dotErr: { backgroundColor: '#F87171' },
  dotWait: { backgroundColor: '#FBBF24' },
  statusLabel: { color: '#94A3B8', fontSize: 12, fontWeight: '500' },
  gearBtn: {
    width: 40,
    height: 40,
    borderRadius: 12,
    backgroundColor: '#0F1F36',
    alignItems: 'center',
    justifyContent: 'center',
  },
  gearIcon: { fontSize: 18 },
  content: { padding: 20, gap: 16, paddingBottom: 36 },
  scannerCard: {
    width: '100%',
    aspectRatio: 1,
    borderRadius: 24,
    backgroundColor: '#0D1C30',
    borderWidth: 1.5,
    borderColor: '#1E3A5F',
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
  },
  previewImg: { width: '100%', height: '100%' },
  emptyScanner: { alignItems: 'center', padding: 24 },
  scanFrame: {
    width: 84,
    height: 84,
    borderRadius: 24,
    backgroundColor: '#132A47',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 14,
  },
  scanEmoji: { fontSize: 36 },
  emptyTitle: { color: '#F8FAFC', fontSize: 18, fontWeight: '700' },
  emptyHint: { color: '#64748B', fontSize: 13, marginTop: 4, textAlign: 'center' },
  loadingOverlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(6, 16, 30, 0.72)',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
  },
  loadingText: { color: '#E2E8F0', fontSize: 14, fontWeight: '600' },
  actionsRow: { flexDirection: 'row', gap: 12 },
  primaryBtn: {
    flex: 2,
    backgroundColor: '#006CB5',
    paddingVertical: 16,
    borderRadius: 16,
    alignItems: 'center',
  },
  primaryBtnText: { color: '#FFFFFF', fontSize: 16, fontWeight: '800' },
  secondaryBtn: {
    flex: 1,
    backgroundColor: '#0F1F36',
    borderWidth: 1,
    borderColor: '#1E3A5F',
    paddingVertical: 16,
    borderRadius: 16,
    alignItems: 'center',
  },
  secondaryBtnText: { color: '#CBD5E1', fontSize: 15, fontWeight: '700' },
  resultCard: { borderRadius: 20, padding: 18, gap: 10 },
  resultOk: { backgroundColor: '#092B24', borderWidth: 1, borderColor: '#10B981' },
  resultNo: { backgroundColor: '#2E131B', borderWidth: 1, borderColor: '#EF4444' },
  resultWarn: { backgroundColor: '#2B210B', borderWidth: 1, borderColor: '#F59E0B' },
  resultTop: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  resultBadge: {
    color: '#94A3B8',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.2,
  },
  confBadge: { color: '#F8FAFC', fontSize: 14, fontWeight: '800' },
  resultName: { color: '#FFFFFF', fontSize: 24, fontWeight: '900' },
  barTrack: { height: 6, borderRadius: 3, backgroundColor: 'rgba(255,255,255,0.12)', overflow: 'hidden' },
  barFill: { height: '100%', borderRadius: 3 },
  resultHint: { color: '#CBD5E1', fontSize: 13, lineHeight: 18 },
  warnHint: { color: '#FCD34D', fontSize: 12 },
  sceneSummary: { color: '#E2E8F0', fontSize: 12, marginTop: 2, lineHeight: 17 },
  chipsWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 4 },
  chip: {
    backgroundColor: 'rgba(255,255,255,0.08)',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 20,
  },
  chipAnimal: { backgroundColor: 'rgba(245, 158, 11, 0.22)' },
  chipText: { color: '#E2E8F0', fontSize: 12, fontWeight: '600' },
  topBox: {
    borderTopWidth: 1,
    borderTopColor: 'rgba(255,255,255,0.1)',
    paddingTop: 10,
    gap: 4,
  },
  topRow: { flexDirection: 'row', justifyContent: 'space-between' },
  topName: { color: '#CBD5E1', fontSize: 12 },
  topVal: { color: '#94A3B8', fontSize: 12, fontWeight: '700' },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.65)',
    justifyContent: 'flex-end',
  },
  modalCard: {
    backgroundColor: '#0D1C30',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    padding: 22,
    gap: 12,
  },
  modalHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 4,
  },
  modalTitle: { color: '#F8FAFC', fontSize: 18, fontWeight: '800' },
  closeBtn: { color: '#94A3B8', fontSize: 20, padding: 4 },
  fieldLabel: { color: '#94A3B8', fontSize: 12, fontWeight: '600' },
  input: {
    backgroundColor: '#132A47',
    borderRadius: 12,
    padding: 12,
    color: '#F8FAFC',
    fontSize: 14,
  },
  switchRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 4,
  },
  switchLabel: { color: '#CBD5E1', fontSize: 13, flex: 1, paddingRight: 10 },
  testBtn: {
    backgroundColor: '#132A47',
    padding: 13,
    borderRadius: 12,
    alignItems: 'center',
    marginTop: 4,
  },
  testBtnText: { color: '#5FDEDF', fontWeight: '700', fontSize: 14 },
  saveBtn: {
    backgroundColor: '#006CB5',
    padding: 14,
    borderRadius: 12,
    alignItems: 'center',
  },
  saveBtnText: { color: '#FFFFFF', fontWeight: '800', fontSize: 15 },
});
