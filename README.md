# PumpGuard AI – Équipe 03

**Maintenance prédictive d'une pompe industrielle par analyse vibratoire multicouches AIoT (Edge – Fog – Cloud)**

Master 2 Intelligence Artificielle Appliquée (I2A) – UMBB – Module Systèmes embarqués et IoT (Dr. Djerbi) – 2026-2027

## Équipe
| Membre | Rôle |
|---|---|
| BENNEOUI Yousra | Cheffe de projet, architecture, Fog/Docker, Gantt |
| MOUSSAOUI Douaa | Firmware ESP32 / FreeRTOS, simulation Wokwi |
| BELLIL Ikram | IA, tests et preuves |
| MERABIA Meriem | Communication, sécurité Mosquitto, API Cloud |

## Architecture
- **Edge** : ESP32 simulé sous Wokwi (MPU6050, DHT22, potentiomètre), FreeRTOS, MQTT
- **Fog** : Docker (Mosquitto, Node-RED, service Python : score de santé + tampon SQLite)
- **Cloud** : API REST FastAPI + SQLite

## Simulation Wokwi
https://wokwi.com/projects/481856460956575745

## Arborescence
- `SEI2027_Equipe-03/01_Rapport` : rapport
- `SEI2027_Equipe-03/02_Code_Source` : code edge / fog / cloud
- `SEI2027_Equipe-03/03_Simulation` : projet Wokwi et preuves
- `SEI2027_Equipe-03/05_Planification` : diagramme de Gantt
