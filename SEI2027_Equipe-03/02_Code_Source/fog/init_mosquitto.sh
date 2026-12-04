#!/usr/bin/env bash
# =============================================================================
# 02_Code_Source/fog/init_mosquitto.sh
# Crée le fichier de mots de passe haché (passwd) et le fichier ACL de Mosquitto
# à partir du fichier .env et du modèle mosquitto/config/acl.template.
# À lancer UNE fois avant "docker compose up" (et après chaque changement de
# mot de passe). Le fichier passwd produit est ignoré par Git.
# Usage : cd 02_Code_Source/fog && ./init_mosquitto.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .env ]; then
  echo "ERREUR : fichier .env absent. Faites d'abord : cp .env.example .env (puis éditez-le)."
  exit 1
fi

# Chargement des variables du .env
set -a
# shellcheck disable=SC1091
source .env
set +a

for v in MQTT_FOG_USER MQTT_FOG_PASSWORD MQTT_NODERED_USER MQTT_NODERED_PASSWORD \
         MQTT_EDGE_USER MQTT_EDGE_PASSWORD MQTT_ADMIN_USER MQTT_ADMIN_PASSWORD; do
  if [ -z "${!v:-}" ]; then echo "ERREUR : variable $v vide dans .env"; exit 1; fi
done

CONF_DIR="$(pwd)/mosquitto/config"
TEAM_ID="${TEAM_ID:-equipe03}"
rm -f "$CONF_DIR/passwd" "$CONF_DIR/acl"

# Fichier ACL généré depuis le modèle, avec le numéro d'équipe du .env
sed "s/equipe03/${TEAM_ID}/g" "$CONF_DIR/acl.template" > "$CONF_DIR/acl"

# mosquitto_passwd est exécuté dans l'image officielle : rien à installer sur le PC.
# -c : crée le fichier ; -b : mot de passe passé en argument (mode script).
docker run --rm -v "$CONF_DIR:/mosquitto/config" eclipse-mosquitto:2 sh -c "
  mosquitto_passwd -c -b /mosquitto/config/passwd '$MQTT_FOG_USER' '$MQTT_FOG_PASSWORD' &&
  mosquitto_passwd -b /mosquitto/config/passwd '$MQTT_NODERED_USER' '$MQTT_NODERED_PASSWORD' &&
  mosquitto_passwd -b /mosquitto/config/passwd '$MQTT_EDGE_USER' '$MQTT_EDGE_PASSWORD' &&
  mosquitto_passwd -b /mosquitto/config/passwd '$MQTT_ADMIN_USER' '$MQTT_ADMIN_PASSWORD' &&
  chown mosquitto:mosquitto /mosquitto/config/passwd /mosquitto/config/acl &&
  chmod 0700 /mosquitto/config/passwd /mosquitto/config/acl
"
# passwd et acl appartiennent à l'utilisateur mosquitto (uid 1883) avec les droits 0700 :
# sinon Mosquitto refuse de lire le passwd (« Unable to open pwfile ») ou signale un ACL
# lisible par tous. Ces deux fichiers générés sont ignorés par Git (voir .gitignore).

echo "OK : passwd et acl (topics m2i2a/${TEAM_ID}/...) créés dans $CONF_DIR (4 comptes : $MQTT_FOG_USER, $MQTT_NODERED_USER, $MQTT_EDGE_USER, $MQTT_ADMIN_USER)."
echo "Vérification (les mots de passe doivent apparaître hachés, jamais en clair) :"
sudo cut -c1-40 "$CONF_DIR/passwd" || true
