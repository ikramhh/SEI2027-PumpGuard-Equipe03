// =============================================================================
//  Fichier : 02_Code_Source/edge/modele_mlp.h        GÉNÉRÉ par ia/entrainer.py
//  Modèle  : perceptron multicouche 5-16-8-5, ReLU, poids quantifiés int8
//  Version : j3-1 | exactitude test float 98.89 % | int8 98.89 %
//  Entrées : f_vib_x, f_vib_y, f_vib_z, f_temp, f_courant (normalisées dans [0, 1])
//  Sorties : normal, balourd, desalignement, cavitation, surchauffe
//  Ne pas modifier à la main : relancer entrainer.py puis recopier ce fichier.
// =============================================================================
#pragma once
#include <stdint.h>
#include <math.h>

#define MLP_VERSION "j3-1"
#define MLP_N_ENTREES 5
#define MLP_N_CLASSES 5
static const char* const MLP_CLASSES[MLP_N_CLASSES] = { "normal", "balourd", "desalignement", "cavitation", "surchauffe" };

// Couche 1 : 5 -> 16  (poids[sortie][entrée], valeur réelle = poids x echelle)
static const float   MLP_E1 = 1.477697026e-02f;
static const int8_t  MLP_W1[16][5] = {
  { -104,   53,   21,   65,   97 },
  {   73, -119,   -7,  -77,   58 },
  {   65,   51,   21,  -24,  -69 },
  {   -4,    1,  -16,   63,   87 },
  {    0,    0,    0,    0,    0 },
  {    0,    0,    0,    0,    0 },
  {    0,    0,    0,    0,    0 },
  {  127,   59,   58,  -11,  -25 },
  {   66,  -85,   -2,   10,   55 },
  {  127,   95,   45,   -4,   31 },
  {  -37,   -8,   27,   30,  -96 },
  { -105,   -1,  -14,   48,   70 },
  {  -80,  -42,   -9,   39,  -37 },
  {    0,    0,    0,    0,    0 },
  {   36,   91,   69,  -10,  -58 },
  {  -71,   84,   48,    0,  -25 }
};
static const float   MLP_B1[16] = { -4.2883885e-01f, 7.1039021e-01f, 8.4111750e-01f, 8.3349937e-01f, -2.3140721e-01f, -3.5491589e-01f, -2.8602365e-01f, 7.0955384e-01f, 5.0014693e-01f, -1.0085054e-01f, 9.5310611e-01f, 1.6684724e-01f, 6.9202983e-01f, -4.7205329e-01f, 4.6968082e-01f, 5.6243014e-01f };

// Couche 2 : 16 -> 8  (poids[sortie][entrée], valeur réelle = poids x echelle)
static const float   MLP_E2 = 1.554229204e-02f;
static const int8_t  MLP_W2[8][16] = {
  {  -10,  -59,   78,   15,    0,    0,    0,  101,  -42,   94,   82,    0,  -57,    0,   88,   44 },
  {    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0 },
  {    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0 },
  {  -91,  111,   37,   26,    0,    0,    0,   70,   80,   41,  -11,  -37,  -34,    0,  -19,  -48 },
  {   90,   24,  -63,   34,    0,    0,    0,   20,   27,  115, -127,   32,  -90,    0,  -36,  -58 },
  {   78,  -46,  -95,   72,    0,    0,    0,  -67,   22, -101,   33,   68,   42,    0,  -74,   20 },
  {  104,  -11,   -3,    0,    0,    0,    0,   15,   -1,   48, -113,   24,  -67,    0,   -2,   32 },
  {    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0,    0 }
};
static const float   MLP_B2[8] = { 7.5158663e-02f, -3.3468550e-01f, -1.3822822e-01f, 5.8659351e-01f, -3.2055363e-01f, 4.5735067e-01f, -1.1928556e-01f, -4.3391401e-01f };

// Couche 3 : 8 -> 5  (poids[sortie][entrée], valeur réelle = poids x echelle)
static const float   MLP_E3 = 1.381634083e-02f;
static const int8_t  MLP_W3[5][8] = {
  { -117,    0,    0,  110,  -52,   80,  -94,    0 },
  {   58,    0,    0,  -99,   61,  -39,   87,    0 },
  {  -50,    0,    0,   89,  108,  -59,    5,    0 },
  {   77,    0,    0,   31, -119,  -60,  -90,    0 },
  { -108,    0,    0, -120,   10,  127,  -11,    0 }
};
static const float   MLP_B3[5] = { 5.7727367e-01f, -4.0157035e-02f, -1.1791846e+00f, 4.7678137e-01f, -7.4580050e-01f };

// Inférence : renvoie l'indice de la classe prédite et sa probabilité (softmax)
static int mlpPredire(const float x[MLP_N_ENTREES], float* confiance) {
  float h1[16], h2[8], z[5];
  for (int o = 0; o < 16; o++) {
    float s = 0.0f;
    for (int i = 0; i < MLP_N_ENTREES; i++) s += (float)MLP_W1[o][i] * x[i];
    s = s * MLP_E1 + MLP_B1[o];
    h1[o] = s > 0.0f ? s : 0.0f;                       // ReLU
  }
  for (int o = 0; o < 8; o++) {
    float s = 0.0f;
    for (int i = 0; i < 16; i++) s += (float)MLP_W2[o][i] * h1[i];
    s = s * MLP_E2 + MLP_B2[o];
    h2[o] = s > 0.0f ? s : 0.0f;
  }
  int meilleure = 0;
  for (int o = 0; o < 5; o++) {
    float s = 0.0f;
    for (int i = 0; i < 8; i++) s += (float)MLP_W3[o][i] * h2[i];
    z[o] = s * MLP_E3 + MLP_B3[o];
    if (z[o] > z[meilleure]) meilleure = o;
  }
  float somme = 0.0f;                                  // softmax stable
  for (int o = 0; o < 5; o++) somme += expf(z[o] - z[meilleure]);
  if (confiance) *confiance = 1.0f / somme;
  return meilleure;
}
