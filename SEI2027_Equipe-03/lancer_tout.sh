#!/usr/bin/env bash
# =============================================================================
# lancer_tout.sh : installe et lance le Cloud et le Fog en une seule commande
# Usage (dans Ubuntu/WSL) :  cd ~/SEI2027_Equipe-03 && bash lancer_tout.sh
# Pour tout arrêter :         bash arreter_tout.sh
# =============================================================================
set -e
RACINE="$(cd "$(dirname "$0")" && pwd)"
CLE_API="cle-pompe-2026"
ok()  { echo -e "\e[32m[OK]\e[0m $*"; }
etp() { echo; echo -e "\e[1;34m=== $* ===\e[0m"; }
err() { echo -e "\e[31m[ERREUR]\e[0m $*"; exit 1; }

etp "1/5 Vérification des outils"
command -v docker >/dev/null || err "Docker introuvable : ouvrez Docker Desktop et activez Settings > Resources > WSL Integration > Ubuntu."
docker ps >/dev/null 2>&1   || err "Docker ne répond pas : ouvrez Docker Desktop et attendez « Engine running »."
if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1 || ! command -v unzip >/dev/null; then
  echo "Installation de python3-venv (mot de passe Ubuntu demandé)..."
  sudo apt update -qq && sudo apt install -y -qq python3-venv python3-pip unzip
fi
ok "Docker et Python sont prêts"

etp "2/5 Cloud : installation et démarrage (port 8000)"
cd "$RACINE/02_Code_Source/cloud"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
pkill -f "uvicorn app:app" 2>/dev/null || true
CLOUD_API_KEY="$CLE_API" nohup .venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000 > "$RACINE/cloud.log" 2>&1 &
for i in $(seq 1 20); do curl -s http://localhost:8000/api/sante >/dev/null 2>&1 && break; sleep 1; done
curl -s http://localhost:8000/api/sante >/dev/null || err "Le Cloud ne démarre pas : voir $RACINE/cloud.log"
ok "Cloud lancé : http://localhost:8000/docs (journal : cloud.log)"
ok "Tableau de bord : http://localhost:8000/dashboard"

etp "3/5 Fog : fichier .env et mots de passe Mosquitto"
cd "$RACINE/02_Code_Source/fog"
if [ ! -f .env ]; then
  cp .env.example .env
  sed -i -e 's/change-moi-fog/FogEq03pass/' -e 's/change-moi-nodered/NoderedEq03pass/' \
         -e 's/change-moi-edge/EdgeEq03pass/' -e 's/change-moi-admin/AdminEq03pass/' \
         -e "s/change-moi-cle-api/$CLE_API/" .env
fi
chmod +x init_mosquitto.sh
./init_mosquitto.sh
ok "Comptes MQTT créés"

etp "4/5 Fog : démarrage des 3 conteneurs (plusieurs minutes la première fois)"
docker compose up -d --build
sleep 8
docker compose ps

etp "5/5 Vérification"
docker compose logs fog-service | tail -4
echo
ok "Tout est lancé."
echo "Il reste à ouvrir le projet Wokwi, cliquer sur le bouton vert, et mettre le potentiomètre au milieu :"
echo "   https://wokwi.com/projects/481856460956575745"
echo "Puis, pour suivre le Fog en direct :"
echo "   cd $RACINE/02_Code_Source/fog && docker compose logs -f --tail 5 fog-service"
