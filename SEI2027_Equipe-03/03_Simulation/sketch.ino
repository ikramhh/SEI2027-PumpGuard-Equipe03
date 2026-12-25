/*
 * =============================================================================
 *  Projet  : Maintenance prédictive d'une pompe industrielle
 *            par analyse vibratoire multicouche AIoT (Edge - Fog - Cloud)
 *  Fichier : 02_Code_Source/edge/sketch.ino            Jalon 3 (TinyML)
 *  Cible   : ESP32 DevKit C v4, simulé sous Wokwi
 *  Module  : Systèmes embarqués et IoT - M2 I2A - UMBB 2026-2027
 * =============================================================================
 *
 *  Exigences couvertes
 *  -------------------
 *  E2 : 3 tâches FreeRTOS (taskAcq, taskProc, taskCom), priorités justifiées,
 *       2 files (QueueHandle_t), 1 sémaphore binaire (ISR -> tâche),
 *       1 mutex (seuils partagés), 1 timer périodique (vTaskDelayUntil),
 *       1 interruption matérielle (bouton d'acquittement).
 *  E3 : 3 capteurs - MPU6050 (vibrations 3 axes), DHT22 (température palier),
 *       potentiomètre (courant moteur simulé) ; prétraitement (retrait de la
 *       gravité, filtre passe-bas exponentiel, RMS glissant, normalisation
 *       min-max) ; JSON horodaté (champ "ts", epoch ms synchronisé NTP).
 *  Edge : alerte de sécurité par règles / seuils (zones ISO 10816-3) à chaque
 *       échantillon (LED en < 50 ms) + diagnostic TinyML chaque seconde :
 *       perceptron 5-16-8-5 à poids int8 (modele_mlp.h, généré par
 *       ia/entrainer.py) qui classe la fenêtre de 1 s en normal, balourd,
 *       desalignement, cavitation ou surchauffe ; publication MQTT vers le Fog.
 *
 *  Fichiers du projet Wokwi : sketch.ino, modele_mlp.h, diagram.json, libraries.txt
 *
 *  Câblage (voir diagram.json)
 *  ---------------------------
 *   MPU6050  SDA -> GPIO21, SCL -> GPIO22, VCC -> 3V3, GND -> GND
 *   DHT22    SDA (data) -> GPIO15, VCC -> 3V3, GND -> GND
 *   Potentiomètre SIG -> GPIO34 (ADC1, compatible Wi-Fi)
 *   LED rouge  (alerte critique)  -> GPIO25 via 220 ohms
 *   LED jaune  (avertissement)    -> GPIO26 via 220 ohms
 *   Bouton d'acquittement         -> GPIO27 (pull-up interne, actif bas)
 *
 *  Topics MQTT (préfixe obligatoire m2i2a/equipe03/...)
 *  ----------------------------------------------------
 *   Publication  m2i2a/equipe03/edge/pompe01          télémétrie (1 msg/s)
 *   Publication  m2i2a/equipe03/edge/pompe01/alerte   alertes (sur événement)
 *   Publication  m2i2a/equipe03/edge/pompe01/statut   en_ligne / hors_ligne (LWT, retenu)
 *   Abonnement   m2i2a/equipe03/fog/pompe01/config    nouveaux seuils (flux descendant)
 *
 * =============================================================================
 */

#define ARDUINOJSON_USE_LONG_LONG 1

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <DHTesp.h>
#include <time.h>
#include <sys/time.h>
#include <math.h>
#include <string.h>
#include "modele_mlp.h"   // modèle TinyML (poids int8 + inférence), généré par ia/entrainer.py

// =============================================================================
// 1. Configuration générale
// =============================================================================
#define TEAM_ID     "equipe03"          // numéro de l équipe
#define DEVICE_ID   "pompe01"
#define FW_VERSION  "1.1.0-J3"

static const char*    WIFI_SSID    = "Wokwi-GUEST";
static const char*    WIFI_PASS    = "";
static const int      WIFI_CANAL   = 6;            // canal 6 : connexion rapide sous Wokwi
static const char*    MQTT_HOTE    = "broker.emqx.io";
static const uint16_t MQTT_PORT    = 1883;

#define TOPIC_BASE "m2i2a/" TEAM_ID "/edge/" DEVICE_ID
static const char* TOPIC_TELEMETRIE = TOPIC_BASE;
static const char* TOPIC_ALERTE     = TOPIC_BASE "/alerte";
static const char* TOPIC_STATUT     = TOPIC_BASE "/statut";
static const char* TOPIC_CONFIG     = "m2i2a/" TEAM_ID "/fog/" DEVICE_ID "/config";

// Broches
#define PIN_SDA        21
#define PIN_SCL        22
#define PIN_DHT        15
#define PIN_POT        34
#define PIN_LED_ROUGE  25
#define PIN_LED_JAUNE  26
#define PIN_BOUTON     27

// Cadencement
#define PERIODE_ACQ_MS   10     // 100 Hz : période de taskAcq (vTaskDelayUntil)
#define DHT_TOUS_N       200    // DHT22 lu toutes les 200 périodes = 2 s (limite du capteur)
#define FENETRE_N        100    // fenêtre d'agrégation = 100 échantillons = 1 s

// Filtres passe-bas exponentiels : y[n] = a.x[n] + (1-a).y[n-1]
#define ALPHA_VIB        0.30f  // fc ~ a.fs / (2.pi.(1-a)) ~ 6,8 Hz à 100 Hz
#define ALPHA_COURANT    0.10f  // fc ~ 1,8 Hz : lisse le bruit de l'ADC

// MPU6050 (accès registre direct par I2C, sans bibliothèque)
#define MPU_ADRESSE          0x68
#define MPU_REG_PWR_MGMT_1   0x6B
#define MPU_REG_ACCEL_CONFIG 0x1C
#define MPU_REG_ACCEL_XOUT_H 0x3B
#define MPU_REG_WHO_AM_I     0x75
#define MPU_LSB_PAR_G        16384.0f   // pleine échelle +/- 2 g

// Grandeurs physiques
#define G0              9.80665f    // m/s2
#define F_ROTATION_HZ   24.75f      // pompe 4 pôles à 1 485 tr/min
// Conversion d'une accélération RMS (g) en vitesse RMS (mm/s), hypothèse d'une
// vibration dominante à la fréquence de rotation : v = a / (2.pi.f)  -> ~63,1
#define K_G_VERS_MMS    (G0 * 1000.0f / (2.0f * PI * F_ROTATION_HZ))
#define VIB_MAX_MMS     11.2f       // borne haute de normalisation (zone D ISO 10816)
#define TEMP_MIN_C      20.0f       // bornes de normalisation de la température
#define TEMP_MAX_C      80.0f       // (80 °C = maximum mesurable par le DHT22)
#define I_PLEINE_ECH_A  20.0f       // potentiomètre 0..4095 -> 0..20 A
#define I_NOMINAL_A     10.0f       // courant nominal du moteur (plaque signalétique simulée)
#define I_ARRET_A       0.5f        // en dessous : pompe considérée à l'arrêt
#define HYSTERESIS      0.90f       // fin d'alerte quand toutes les grandeurs < 90 % du seuil
#define IA_CONF_MIN     0.60f       // confiance minimale pour qu'un défaut TinyML lève un avertissement

// =============================================================================
// 2. Types échangés entre les tâches
// =============================================================================
typedef struct {                // taskAcq -> taskProc (file qBrut), 36 octets
  uint32_t t_us;                // micros() à l'acquisition (mesure de latence)
  uint32_t n;                   // numéro d'échantillon
  float    ax, ay, az;          // accélérations en g
  float    temp_c;              // dernière température valide (NAN si absente)
  float    hum_pct;             // dernière humidité valide
  uint16_t adc_pot;             // ADC brut du courant simulé (0..4095)
  bool     mpu_ok;
} EchantillonBrut;

typedef enum { ETAT_NORMAL = 0, ETAT_AVERTISSEMENT = 1, ETAT_CRITIQUE = 2 } EtatPompe;
typedef enum { MSG_TELEMETRIE = 0, MSG_ALERTE = 1 } TypeMessage;

typedef struct {                // taskProc -> taskCom (file qSortie)
  TypeMessage type;
  uint32_t seq;
  int64_t  ts_ms;               // epoch ms (0 si NTP non encore synchronisé)
  uint32_t uptime_ms;
  float vib_rms_g, vib_pic_g, vib_crete, vib_vrms_mms, vib_inst_mms;
  float ax_moy, ay_moy, az_moy;
  float rms_x_g, rms_y_g, rms_z_g;   // RMS par axe sur 1 s (entrées du modèle TinyML)
  float temp_c, hum_pct, courant_a;
  float n_vib, n_temp, n_courant;
  uint8_t  etat;
  char     defaut[32];
  uint32_t lat_alerte_us;
  uint32_t pertes;
  uint32_t erreurs_i2c;
  uint32_t heap_libre;
  uint32_t version_seuils;
  char     ia_classe[16];       // classe prédite par le modèle TinyML ("" si non calculée)
  float    ia_conf;             // probabilité de la classe prédite (softmax)
  uint32_t ia_us;               // durée de l'inférence sur l'ESP32 [I]
} MessageSortant;

typedef struct {                // seuils partagés (protégés par mtxSeuils)
  float vib_avert_mms;          // ISO 10816-3, groupe 2, massif rigide : B/C = 2,8 mm/s
  float vib_crit_mms;           //                                       C/D = 4,5 mm/s
  float temp_avert_c;
  float temp_crit_c;
  float i_min_a;                // sous-intensité (marche à sec, cavitation)
  float i_max_avert_a;
  float i_max_crit_a;
  uint32_t version;
} Seuils;

// =============================================================================
// 3. Objets globaux et primitives FreeRTOS
// =============================================================================
static QueueHandle_t     qBrut     = NULL;  // taskAcq  -> taskProc (32 x 36 o)
static QueueHandle_t     qSortie   = NULL;  // taskProc -> taskCom  (20 messages = 20 s de tampon)
static SemaphoreHandle_t semAcquit = NULL;  // ISR bouton -> taskProc (sémaphore binaire)
static SemaphoreHandle_t mtxSeuils = NULL;  // taskCom (écrit) / taskProc (lit)

static TaskHandle_t hAcq = NULL, hProc = NULL, hCom = NULL;

static Seuils seuils = { 2.8f, 4.5f, 65.0f, 75.0f, 3.0f, 14.0f, 17.0f, 1 };

static volatile uint32_t pertesBrut   = 0;  // échantillons perdus (qBrut pleine)
static volatile uint32_t pertesSortie = 0;  // messages perdus (qSortie pleine)
static volatile uint32_t erreursI2C   = 0;

static DHTesp       dht;
static WiFiClient   clientTcp;
static PubSubClient mqtt(clientTcp);

// =============================================================================
// 4. Fonctions utilitaires
// =============================================================================
static inline float borner01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static inline float arrondi(float x, float pas) { return roundf(x / pas) * pas; }

// Horodatage absolu en ms depuis le 01/01/1970 (0 tant que NTP n'a pas répondu)
static int64_t horodatageEpochMs() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  if (tv.tv_sec < 1700000000) return 0;          // horloge non synchronisée
  return (int64_t)tv.tv_sec * 1000LL + (int64_t)(tv.tv_usec / 1000);
}

static void lireSeuils(Seuils& copie) {
  xSemaphoreTake(mtxSeuils, portMAX_DELAY);
  copie = seuils;
  xSemaphoreGive(mtxSeuils);
}

static bool ecrireRegistreMPU(uint8_t reg, uint8_t valeur) {
  Wire.beginTransmission(MPU_ADRESSE);
  Wire.write(reg);
  Wire.write(valeur);
  return Wire.endTransmission() == 0;
}

static bool initMPU() {
  if (!ecrireRegistreMPU(MPU_REG_PWR_MGMT_1, 0x00)) return false;   // sortie du mode veille
  ecrireRegistreMPU(MPU_REG_ACCEL_CONFIG, 0x00);                    // +/- 2 g
  Wire.beginTransmission(MPU_ADRESSE);
  Wire.write(MPU_REG_WHO_AM_I);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADRESSE, (uint8_t)1, (uint8_t)true) != 1) return false;
  uint8_t id = Wire.read();
  Serial.printf("[INIT] MPU6050 WHO_AM_I = 0x%02X\n", id);
  return id == 0x68;
}

// Lecture des 3 accélérations (6 octets à partir de ACCEL_XOUT_H), en g
static bool lireMPU(float& ax, float& ay, float& az) {
  Wire.beginTransmission(MPU_ADRESSE);
  Wire.write(MPU_REG_ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADRESSE, (uint8_t)6, (uint8_t)true) != 6) return false;
  int16_t rx = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t ry = (int16_t)((Wire.read() << 8) | Wire.read());
  int16_t rz = (int16_t)((Wire.read() << 8) | Wire.read());
  ax = rx / MPU_LSB_PAR_G;
  ay = ry / MPU_LSB_PAR_G;
  az = rz / MPU_LSB_PAR_G;
  return true;
}

// Classification de sécurité par règles (Jalon 2), conservée au Jalon 3 pour l'alerte
// critique instantanée ; le diagnostic fin est fait par le modèle TinyML (§ 7, e)
static EtatPompe classer(float vrms_mms, float temp_c, float courant_a, const Seuils& s) {
  bool tempOk = !isnan(temp_c);
  if (vrms_mms >= s.vib_crit_mms || (tempOk && temp_c >= s.temp_crit_c) ||
      courant_a >= s.i_max_crit_a) {
    return ETAT_CRITIQUE;
  }
  if (vrms_mms >= s.vib_avert_mms || (tempOk && temp_c >= s.temp_avert_c) ||
      courant_a >= s.i_max_avert_a || (courant_a > I_ARRET_A && courant_a < s.i_min_a)) {
    return ETAT_AVERTISSEMENT;
  }
  return ETAT_NORMAL;
}

// Hypothèse de défaut la plus probable (axe X = axial, Y et Z = radiaux)
static const char* diagnostiquer(float vrms_mms, float temp_c, float courant_a,
                                 float dx, float dy, float dz, const Seuils& s) {
  if (courant_a <= I_ARRET_A)                              return "pompe_arretee";
  if (!isnan(temp_c) && temp_c >= s.temp_avert_c)          return "surchauffe_palier";
  if (courant_a >= s.i_max_avert_a)                        return "surcharge_moteur";
  if (courant_a < s.i_min_a)                               return "marche_a_sec";
  if (vrms_mms >= s.vib_avert_mms) {
    if (courant_a < 0.85f * I_NOMINAL_A)                   return "cavitation_suspectee";
    if (fabsf(dx) > fabsf(dy) && fabsf(dx) > fabsf(dz))    return "desalignement_suspect";
    return "balourd_suspect";
  }
  return "aucun";
}

// =============================================================================
// 5. Interruption : bouton d'acquittement (front descendant)
// =============================================================================
void IRAM_ATTR isrBouton() {
  static TickType_t dernier = 0;
  TickType_t maintenant = xTaskGetTickCountFromISR();
  if ((maintenant - dernier) < pdMS_TO_TICKS(200)) return;   // anti-rebond 200 ms
  dernier = maintenant;
  BaseType_t tacheReveillee = pdFALSE;
  xSemaphoreGiveFromISR(semAcquit, &tacheReveillee);
  if (tacheReveillee == pdTRUE) portYIELD_FROM_ISR();
}

// =============================================================================
// 6. Tâche 1 - taskAcq : acquisition périodique à 100 Hz (priorité 3, la plus haute)
//    Timer périodique par vTaskDelayUntil : période fixe, sans dérive cumulée.
// =============================================================================
void taskAcq(void* param) {
  (void)param;
  TickType_t dernierReveil = xTaskGetTickCount();
  const TickType_t periode = pdMS_TO_TICKS(PERIODE_ACQ_MS);
  uint32_t n = 0;
  float tempC = NAN, humidite = NAN;

  for (;;) {
    vTaskDelayUntil(&dernierReveil, periode);

    EchantillonBrut e;
    e.t_us = micros();
    e.n = n;
    e.mpu_ok = lireMPU(e.ax, e.ay, e.az);
    if (!e.mpu_ok) {
      erreursI2C++;
      e.ax = 0.0f; e.ay = 0.0f; e.az = 1.0f;      // valeur neutre, signalée par mpu_ok
    }
    e.adc_pot = (uint16_t)analogRead(PIN_POT);

    if ((n % DHT_TOUS_N) == 0) {                   // DHT22 : 1 lecture toutes les 2 s
      TempAndHumidity th = dht.getTempAndHumidity();
      if (dht.getStatus() == DHTesp::ERROR_NONE) {
        tempC = th.temperature;
        humidite = th.humidity;
      }
    }
    e.temp_c = tempC;
    e.hum_pct = humidite;

    if (xQueueSend(qBrut, &e, 0) != pdTRUE) pertesBrut++;   // jamais bloquant
    n++;
  }
}

// =============================================================================
// 7. Tâche 2 - taskProc : prétraitement, détection, alerte locale (priorité 2)
// =============================================================================
void taskProc(void* param) {
  (void)param;
  EchantillonBrut e;
  Seuils s;
  bool  filtreInit = false;
  float vibFiltre = 0.0f, courantFiltre = 0.0f;

  // Accumulateurs de la fenêtre de 1 s
  double sommeCarres = 0.0, sx = 0.0, sy = 0.0, sz = 0.0, sCourant = 0.0;
  double sdx2 = 0.0, sdy2 = 0.0, sdz2 = 0.0;   // sommes des carrés par axe (RMS par axe)
  int    derniereClasseIA = -1;
  float  pic = 0.0f;
  uint16_t nFen = 0;

  bool critiqueActif = false;   // condition critique en cours (avec hystérésis)
  bool verrou = false;          // alarme mémorisée jusqu'à l'acquittement opérateur
  uint32_t derniereLatence = 0;
  uint32_t seq = 0;

  for (;;) {
    // (a) Acquittement opérateur signalé par l'ISR (sémaphore binaire, non bloquant)
    if (xSemaphoreTake(semAcquit, 0) == pdTRUE) {
      verrou = false;
      Serial.println("[PROC] Alerte acquittee par l'operateur (bouton -> ISR -> semaphore)");
    }

    // (b) Attente d'un échantillon (bloquant au plus 100 ms)
    if (xQueueReceive(qBrut, &e, pdMS_TO_TICKS(100)) != pdTRUE) continue;
    lireSeuils(s);

    // (c) Prétraitement
    //     Vecteur dynamique = accélération mesurée - gravité au repos (0, 0, 1 g)
    float dx = e.ax, dy = e.ay, dz = e.az - 1.0f;
    float vibInst = sqrtf(dx * dx + dy * dy + dz * dz);              // norme vibratoire (g)
    float courantInst = (e.adc_pot / 4095.0f) * I_PLEINE_ECH_A;       // ADC -> ampères
    if (!filtreInit) {
      vibFiltre = vibInst;
      courantFiltre = courantInst;
      filtreInit = true;
    } else {
      vibFiltre     = ALPHA_VIB * vibInst + (1.0f - ALPHA_VIB) * vibFiltre;
      courantFiltre = ALPHA_COURANT * courantInst + (1.0f - ALPHA_COURANT) * courantFiltre;
    }
    float vibInstMms = vibFiltre * K_G_VERS_MMS;

    // (d) Détection instantanée (chaque échantillon, toutes les 10 ms) -> alerte < 50 ms
    bool depasseCritique = (vibInstMms >= s.vib_crit_mms) ||
                           (!isnan(e.temp_c) && e.temp_c >= s.temp_crit_c) ||
                           (courantFiltre >= s.i_max_crit_a);
    bool sousHysteresis  = (vibInstMms < HYSTERESIS * s.vib_crit_mms) &&
                           (isnan(e.temp_c) || e.temp_c < HYSTERESIS * s.temp_crit_c) &&
                           (courantFiltre < HYSTERESIS * s.i_max_crit_a);

    if (!critiqueActif && depasseCritique) {
      critiqueActif = true;
      verrou = true;
      digitalWrite(PIN_LED_ROUGE, HIGH);                    // alerte locale immédiate
      derniereLatence = micros() - e.t_us;                  // capteur -> LED [I]

      MessageSortant a;
      memset(&a, 0, sizeof(a));
      a.type = MSG_ALERTE;
      a.seq = seq++;
      a.ts_ms = horodatageEpochMs();
      a.uptime_ms = millis();
      a.vib_inst_mms = vibInstMms;
      a.vib_vrms_mms = vibInstMms;
      a.ax_moy = e.ax; a.ay_moy = e.ay; a.az_moy = e.az;
      a.temp_c = e.temp_c;
      a.hum_pct = e.hum_pct;
      a.courant_a = courantFiltre;
      a.n_vib = borner01(vibInstMms / VIB_MAX_MMS);
      a.n_temp = isnan(e.temp_c) ? NAN : borner01((e.temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C));
      a.n_courant = borner01(courantFiltre / I_PLEINE_ECH_A);
      a.etat = ETAT_CRITIQUE;
      strncpy(a.defaut, diagnostiquer(vibInstMms, e.temp_c, courantFiltre, dx, dy, dz, s), sizeof(a.defaut) - 1);
      a.lat_alerte_us = derniereLatence;
      a.pertes = pertesBrut + pertesSortie;
      a.erreurs_i2c = erreursI2C;
      a.heap_libre = ESP.getFreeHeap();
      a.version_seuils = s.version;
      if (xQueueSendToFront(qSortie, &a, 0) != pdTRUE) pertesSortie++;   // l'alerte passe en tête
      Serial.printf("[PROC] ALERTE CRITIQUE (%s) : vib=%.2f mm/s T=%.1f C I=%.1f A, latence capteur->LED = %lu us\n",
                    a.defaut, vibInstMms, e.temp_c, courantFiltre, (unsigned long)derniereLatence);
    } else if (critiqueActif && sousHysteresis) {
      critiqueActif = false;
      MessageSortant f;
      memset(&f, 0, sizeof(f));
      f.type = MSG_ALERTE;
      f.seq = seq++;
      f.ts_ms = horodatageEpochMs();
      f.uptime_ms = millis();
      f.vib_inst_mms = vibInstMms;
      f.vib_vrms_mms = vibInstMms;
      f.temp_c = e.temp_c;
      f.hum_pct = e.hum_pct;
      f.courant_a = courantFiltre;
      f.n_temp = NAN;
      f.etat = ETAT_NORMAL;
      strncpy(f.defaut, "retour_normal", sizeof(f.defaut) - 1);
      f.version_seuils = s.version;
      if (xQueueSendToFront(qSortie, &f, 0) != pdTRUE) pertesSortie++;
      Serial.println("[PROC] Fin de condition critique (hysteresis 90 %)");
    }
    // LED rouge : allumée tant que la condition dure OU que l'alarme n'est pas acquittée
    digitalWrite(PIN_LED_ROUGE, (critiqueActif || verrou) ? HIGH : LOW);

    // (e) Agrégation sur 1 s : RMS, pic, facteur de crête, moyennes
    sommeCarres += (double)vibInst * vibInst;
    if (vibInst > pic) pic = vibInst;
    sx += e.ax; sy += e.ay; sz += e.az;
    sdx2 += (double)dx * dx; sdy2 += (double)dy * dy; sdz2 += (double)dz * dz;
    sCourant += courantInst;
    nFen++;

    if (nFen >= FENETRE_N) {
      float rms      = sqrtf((float)(sommeCarres / nFen));
      float vrms     = rms * K_G_VERS_MMS;
      float crete    = (rms > 1e-4f) ? (pic / rms) : 0.0f;
      float iMoy     = (float)(sCourant / nFen);
      float axm = (float)(sx / nFen), aym = (float)(sy / nFen), azm = (float)(sz / nFen);
      float rmsX = sqrtf((float)(sdx2 / nFen));
      float rmsY = sqrtf((float)(sdy2 / nFen));
      float rmsZ = sqrtf((float)(sdz2 / nFen));
      EtatPompe etat = classer(vrms, e.temp_c, iMoy, s);

      // (f) Diagnostic TinyML (Jalon 3) : mêmes entrées normalisées que dans
      //     04_Donnees/generer_dataset.py. Non calculé si la pompe est à l'arrêt
      //     ou si la température n'est pas encore disponible.
      int   classeIA = -1;
      float confIA = 0.0f;
      uint32_t dureeIA = 0;
      if (iMoy > I_ARRET_A && !isnan(e.temp_c)) {
        float x[MLP_N_ENTREES] = {
          borner01(rmsX * K_G_VERS_MMS / VIB_MAX_MMS),
          borner01(rmsY * K_G_VERS_MMS / VIB_MAX_MMS),
          borner01(rmsZ * K_G_VERS_MMS / VIB_MAX_MMS),
          borner01((e.temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C)),
          borner01(iMoy / I_PLEINE_ECH_A)
        };
        uint32_t t0 = micros();
        classeIA = mlpPredire(x, &confIA);
        dureeIA = micros() - t0;
        // Un défaut reconnu avec assez de confiance lève au moins un avertissement
        if (classeIA != 0 && confIA >= IA_CONF_MIN && etat == ETAT_NORMAL) etat = ETAT_AVERTISSEMENT;
        if (classeIA != derniereClasseIA) {
          Serial.printf("[IA] Classe TinyML : %s (confiance %.2f, inference %lu us)\n",
                        MLP_CLASSES[classeIA], confIA, (unsigned long)dureeIA);
          derniereClasseIA = classeIA;
        }
      }

      digitalWrite(PIN_LED_JAUNE, (etat == ETAT_AVERTISSEMENT) ? HIGH : LOW);

      MessageSortant m;
      memset(&m, 0, sizeof(m));
      m.type = MSG_TELEMETRIE;
      m.seq = seq++;
      m.ts_ms = horodatageEpochMs();
      m.uptime_ms = millis();
      m.vib_rms_g = rms;
      m.vib_pic_g = pic;
      m.vib_crete = crete;
      m.vib_vrms_mms = vrms;
      m.vib_inst_mms = vibInstMms;
      m.ax_moy = axm; m.ay_moy = aym; m.az_moy = azm;
      m.rms_x_g = rmsX; m.rms_y_g = rmsY; m.rms_z_g = rmsZ;
      m.temp_c = e.temp_c;
      m.hum_pct = e.hum_pct;
      m.courant_a = iMoy;
      // Normalisation min-max dans [0, 1] (entrées du futur modèle TinyML)
      m.n_vib = borner01(vrms / VIB_MAX_MMS);
      m.n_temp = isnan(e.temp_c) ? NAN : borner01((e.temp_c - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C));
      m.n_courant = borner01(iMoy / I_PLEINE_ECH_A);
      m.etat = (uint8_t)etat;
      strncpy(m.defaut, diagnostiquer(vrms, e.temp_c, iMoy, axm, aym, azm - 1.0f, s), sizeof(m.defaut) - 1);
      m.lat_alerte_us = derniereLatence;
      m.pertes = pertesBrut + pertesSortie;
      m.erreurs_i2c = erreursI2C;
      m.heap_libre = ESP.getFreeHeap();
      m.version_seuils = s.version;
      if (classeIA >= 0) strncpy(m.ia_classe, MLP_CLASSES[classeIA], sizeof(m.ia_classe) - 1);
      m.ia_conf = confIA;
      m.ia_us = dureeIA;
      if (xQueueSend(qSortie, &m, 0) != pdTRUE) pertesSortie++;   // file pleine = réseau absent > 20 s

      sommeCarres = 0.0; sx = sy = sz = 0.0; sCourant = 0.0; pic = 0.0f; nFen = 0;
      sdx2 = sdy2 = sdz2 = 0.0;
    }
  }
}

// =============================================================================
// 8. Communication : sérialisation JSON, MQTT, réception des seuils
// =============================================================================
static void ajouterFlottant(JsonDocument& d, const char* cle, float v, float pas) {
  if (isnan(v)) d[cle] = nullptr;                  // JSON valide : null plutôt que NaN
  else          d[cle] = arrondi(v, pas);
}

static size_t serialiser(const MessageSortant& m, char* tampon, size_t taille) {
  JsonDocument d;
  d["ts"]        = (m.ts_ms > 0) ? m.ts_ms : (int64_t)m.uptime_ms;
  d["ts_src"]    = (m.ts_ms > 0) ? "ntp" : "uptime";
  d["uptime_ms"] = m.uptime_ms;
  d["seq"]       = m.seq;
  d["equipe"]    = TEAM_ID;
  d["device"]    = DEVICE_ID;
  d["fw"]        = FW_VERSION;
  d["type"]      = (m.type == MSG_ALERTE) ? "alerte" : "telemetrie";
  ajouterFlottant(d, "vib_rms_g",    m.vib_rms_g,    0.0001f);
  ajouterFlottant(d, "vib_pic_g",    m.vib_pic_g,    0.0001f);
  ajouterFlottant(d, "vib_crete",    m.vib_crete,    0.01f);
  ajouterFlottant(d, "vib_vrms_mms", m.vib_vrms_mms, 0.01f);
  ajouterFlottant(d, "vib_inst_mms", m.vib_inst_mms, 0.01f);
  ajouterFlottant(d, "ax_g",         m.ax_moy,       0.001f);
  ajouterFlottant(d, "ay_g",         m.ay_moy,       0.001f);
  ajouterFlottant(d, "az_g",         m.az_moy,       0.001f);
  if (m.type == MSG_TELEMETRIE) {
    ajouterFlottant(d, "rms_x_g",    m.rms_x_g,      0.0001f);
    ajouterFlottant(d, "rms_y_g",    m.rms_y_g,      0.0001f);
    ajouterFlottant(d, "rms_z_g",    m.rms_z_g,      0.0001f);
  }
  ajouterFlottant(d, "temp_c",       m.temp_c,       0.1f);
  ajouterFlottant(d, "hum_pct",      m.hum_pct,      0.1f);
  ajouterFlottant(d, "courant_a",    m.courant_a,    0.01f);
  ajouterFlottant(d, "n_vib",        m.n_vib,        0.001f);
  ajouterFlottant(d, "n_temp",       m.n_temp,       0.001f);
  ajouterFlottant(d, "n_courant",    m.n_courant,    0.001f);
  d["etat"] = m.etat;
  d["etat_txt"] = (m.etat == ETAT_CRITIQUE) ? "CRITIQUE" : ((m.etat == ETAT_AVERTISSEMENT) ? "AVERTISSEMENT" : "NORMAL");
  d["defaut"] = m.defaut;
  d["lat_alerte_us"] = m.lat_alerte_us;
  d["pertes"] = m.pertes;
  d["err_i2c"] = m.erreurs_i2c;
  d["heap"] = m.heap_libre;
  d["v_seuils"] = m.version_seuils;
  if (m.type == MSG_TELEMETRIE) {               // résultat du modèle TinyML (Jalon 3)
    if (m.ia_classe[0]) d["ia_classe"] = m.ia_classe; else d["ia_classe"] = nullptr;
    ajouterFlottant(d, "ia_conf", m.ia_classe[0] ? m.ia_conf : NAN, 0.001f);
    d["ia_us"] = m.ia_us;
    d["ia_v"] = MLP_VERSION;
  }
  return serializeJson(d, tampon, taille);
}

// Flux descendant : le Fog publie (message retenu) de nouveaux seuils
static void callbackMqtt(char* topic, byte* charge, unsigned int longueur) {
  JsonDocument d;
  DeserializationError err = deserializeJson(d, charge, longueur);
  if (err) {
    Serial.printf("[COM] Config ignoree (JSON invalide : %s)\n", err.c_str());
    return;
  }
  xSemaphoreTake(mtxSeuils, portMAX_DELAY);
  seuils.vib_avert_mms = d["vib_avert_mms"] | seuils.vib_avert_mms;
  seuils.vib_crit_mms  = d["vib_crit_mms"]  | seuils.vib_crit_mms;
  seuils.temp_avert_c  = d["temp_avert_c"]  | seuils.temp_avert_c;
  seuils.temp_crit_c   = d["temp_crit_c"]   | seuils.temp_crit_c;
  seuils.i_min_a       = d["i_min_a"]       | seuils.i_min_a;
  seuils.i_max_avert_a = d["i_max_avert_a"] | seuils.i_max_avert_a;
  seuils.i_max_crit_a  = d["i_max_crit_a"]  | seuils.i_max_crit_a;
  seuils.version       = d["version"]       | (seuils.version + 1);
  Seuils copie = seuils;
  xSemaphoreGive(mtxSeuils);
  Serial.printf("[COM] Nouveaux seuils v%lu recus sur %s : vib %.1f/%.1f mm/s, T %.0f/%.0f C, I %.1f..%.1f/%.1f A\n",
                (unsigned long)copie.version, topic, copie.vib_avert_mms, copie.vib_crit_mms,
                copie.temp_avert_c, copie.temp_crit_c, copie.i_min_a, copie.i_max_avert_a, copie.i_max_crit_a);
}

static bool connecterMqtt() {
  char idClient[64];
  snprintf(idClient, sizeof(idClient), "m2i2a-%s-%s-%08lx", TEAM_ID, DEVICE_ID,
           (unsigned long)(ESP.getEfuseMac() & 0xFFFFFFFF));
  Serial.printf("[COM] Connexion MQTT a %s:%u (client %s)...\n", MQTT_HOTE, MQTT_PORT, idClient);
  // Last Will : le broker publie "hors_ligne" (retenu) si le nœud disparaît
  bool ok = mqtt.connect(idClient, NULL, NULL, TOPIC_STATUT, 1, true, "{\"statut\":\"hors_ligne\"}");
  if (!ok) {
    Serial.printf("[COM] Echec MQTT, code = %d (nouvel essai dans 3 s)\n", mqtt.state());
    return false;
  }
  char statut[96];
  snprintf(statut, sizeof(statut), "{\"statut\":\"en_ligne\",\"fw\":\"%s\",\"ip\":\"%s\"}",
           FW_VERSION, WiFi.localIP().toString().c_str());
  mqtt.publish(TOPIC_STATUT, statut, true);
  mqtt.subscribe(TOPIC_CONFIG, 1);
  Serial.printf("[COM] MQTT connecte. Publication sur %s, abonnement a %s\n", TOPIC_TELEMETRIE, TOPIC_CONFIG);
  return true;
}

// =============================================================================
// 9. Tâche 3 - taskCom : Wi-Fi, NTP, MQTT (priorité 1, la plus basse)
//    Les opérations réseau sont lentes et bloquantes : elles ne doivent jamais
//    retarder l'acquisition ni l'alerte locale. Pendant une coupure, les
//    messages restent dans qSortie (tampon de 20 s).
// =============================================================================
void taskCom(void* param) {
  (void)param;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS, WIFI_CANAL);
  Serial.printf("[COM] Connexion au Wi-Fi %s...\n", WIFI_SSID);

  mqtt.setServer(MQTT_HOTE, MQTT_PORT);
  mqtt.setCallback(callbackMqtt);
  mqtt.setBufferSize(1024);       // les messages JSON dépassent les 256 o par défaut
  mqtt.setKeepAlive(15);

  bool wifiAnnonce = false;
  uint32_t dernierEssaiWifi = millis();
  uint32_t dernierEssaiMqtt = 0;
  uint32_t dernierBilan = 0;
  MessageSortant m;
  char tampon[900];

  for (;;) {
    // --- Wi-Fi ---
    if (WiFi.status() != WL_CONNECTED) {
      wifiAnnonce = false;
      if (millis() - dernierEssaiWifi > 10000) {
        Serial.println("[COM] Wi-Fi perdu, nouvelle tentative...");
        WiFi.disconnect();
        WiFi.begin(WIFI_SSID, WIFI_PASS, WIFI_CANAL);
        dernierEssaiWifi = millis();
      }
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }
    if (!wifiAnnonce) {
      wifiAnnonce = true;
      Serial.printf("[COM] Wi-Fi connecte, IP = %s\n", WiFi.localIP().toString().c_str());
      configTime(0, 0, "pool.ntp.org", "time.google.com");   // horodatage UTC
    }

    // --- MQTT ---
    if (!mqtt.connected()) {
      if (millis() - dernierEssaiMqtt > 3000) {
        dernierEssaiMqtt = millis();
        connecterMqtt();
      }
      vTaskDelay(pdMS_TO_TICKS(100));
      continue;
    }
    mqtt.loop();

    // --- Publication des messages produits par taskProc ---
    if (xQueueReceive(qSortie, &m, pdMS_TO_TICKS(50)) == pdTRUE) {
      size_t n = serialiser(m, tampon, sizeof(tampon));
      const char* topic = (m.type == MSG_ALERTE) ? TOPIC_ALERTE : TOPIC_TELEMETRIE;
      bool ok = mqtt.publish(topic, (const uint8_t*)tampon, (unsigned int)n, false);
      if (ok) {
        Serial.printf("[COM] PUB %s (%u o) %s\n", topic, (unsigned)n, tampon);
      } else {
        Serial.printf("[COM] Echec de publication sur %s, message remis en file\n", topic);
        xQueueSendToFront(qSortie, &m, 0);
        vTaskDelay(pdMS_TO_TICKS(100));
      }
    }

    // --- Bilan des ressources toutes les 10 s (preuve [M] RAM et piles) ---
    if (millis() - dernierBilan > 10000) {
      dernierBilan = millis();
      Serial.printf("[SYS] heap libre = %u o (min %u o) | pile libre min : acq %u o, proc %u o, com %u o | pertes = %lu\n",
                    (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMinFreeHeap(),
                    (unsigned)(uxTaskGetStackHighWaterMark(hAcq) * sizeof(StackType_t)),
                    (unsigned)(uxTaskGetStackHighWaterMark(hProc) * sizeof(StackType_t)),
                    (unsigned)(uxTaskGetStackHighWaterMark(hCom) * sizeof(StackType_t)),
                    (unsigned long)(pertesBrut + pertesSortie));
    }
  }
}

// =============================================================================
// 10. setup() et loop()
// =============================================================================
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println("=== Pompe01 - Noeud Edge AIoT (Jalon 3, TinyML " MLP_VERSION ") - " FW_VERSION " ===");

  pinMode(PIN_LED_ROUGE, OUTPUT);
  pinMode(PIN_LED_JAUNE, OUTPUT);
  pinMode(PIN_BOUTON, INPUT_PULLUP);
  digitalWrite(PIN_LED_ROUGE, HIGH);              // test des LED au démarrage
  digitalWrite(PIN_LED_JAUNE, HIGH);
  delay(300);
  digitalWrite(PIN_LED_ROUGE, LOW);
  digitalWrite(PIN_LED_JAUNE, LOW);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  if (!initMPU()) Serial.println("[INIT] ERREUR : MPU6050 absent ou muet (verifier le cablage I2C)");

  dht.setup(PIN_DHT, DHTesp::DHT22);
  analogReadResolution(12);

  qBrut     = xQueueCreate(32, sizeof(EchantillonBrut));
  qSortie   = xQueueCreate(20, sizeof(MessageSortant));
  semAcquit = xSemaphoreCreateBinary();
  mtxSeuils = xSemaphoreCreateMutex();
  if (!qBrut || !qSortie || !semAcquit || !mtxSeuils) {
    Serial.println("[INIT] ERREUR : creation des objets FreeRTOS impossible");
    while (true) delay(1000);
  }

  attachInterrupt(digitalPinToInterrupt(PIN_BOUTON), isrBouton, FALLING);

  // Priorités : acquisition (3) > traitement (2) > communication (1)
  // Acquisition et traitement sur le cœur 1 ; réseau sur le cœur 0 (pile Wi-Fi).
  xTaskCreatePinnedToCore(taskAcq,  "taskAcq",  4096, NULL, 3, &hAcq,  1);
  xTaskCreatePinnedToCore(taskProc, "taskProc", 4096, NULL, 2, &hProc, 1);
  xTaskCreatePinnedToCore(taskCom,  "taskCom",  8192, NULL, 1, &hCom,  0);

  Serial.printf("[INIT] Taches creees. Seuils v%lu : vib %.1f/%.1f mm/s, T %.0f/%.0f C, I max %.1f/%.1f A\n",
                (unsigned long)seuils.version, seuils.vib_avert_mms, seuils.vib_crit_mms,
                seuils.temp_avert_c, seuils.temp_crit_c, seuils.i_max_avert_a, seuils.i_max_crit_a);
}

void loop() {
  vTaskDelay(portMAX_DELAY);   // tout le travail est fait par les 3 tâches FreeRTOS
}
