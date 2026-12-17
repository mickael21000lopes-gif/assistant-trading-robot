# Mes Robots – voir les trades de tes 3 robots sur ton téléphone

Un petit serveur tourne sur le PC (là où il y a MetaTrader 5 et les robots).
Le téléphone ouvre une page web qu'on installe sur l'écran d'accueil comme une appli.

L'appli affiche :
- le gain/perte total et par robot (aujourd'hui, 7 jours, 30 jours, tout) ;
- le nombre de trades et le % de trades gagnants ;
- une courbe des gains cumulés de chaque robot (touche la courbe pour voir les valeurs) ;
- les positions ouvertes en direct ;
- la liste des trades clôturés, jour par jour (touche « Détails » pour les prix, la durée, le ticket).

Elle se met à jour toute seule toutes les 30 secondes.

## 1. Essayer tout de suite (fausses données)

Double-clique sur `lancer_serveur_mobile.bat`… ou dans un terminal :

```
python serveur_mobile.py --demo
```

La fenêtre affiche une adresse (ex. `http://192.168.1.20:8765`) et un **code d'accès**.
Sur le téléphone, connecté au **même Wi-Fi**, ouvre cette adresse et tape le code.

Si la page ne s'ouvre pas : autorise Python dans le pare-feu Windows (« réseau privé ») la première fois.

## 2. Brancher tes 3 robots

Au premier lancement, le fichier `robots_config.json` est créé à côté du script. Ouvre-le avec le Bloc-notes :

```json
{
  "port": 8765,
  "code_acces": "123456",
  "jours_historique": 90,
  "source": "mt5",
  "robots": [
    { "nom": "Robot EURUSD", "magic": 52754804, "symboles": [], "commentaire": "", "csv": "" },
    { "nom": "Robot Or",     "magic": 52754805, "symboles": [], "commentaire": "", "csv": "" },
    { "nom": "Robot GBP",    "magic": 52754806, "symboles": [], "commentaire": "", "csv": "" }
  ]
}
```

Le serveur lit l'historique **directement dans MetaTrader 5** et range chaque trade dans le bon robot avec :

| champ | sert à |
|---|---|
| `magic` | le numéro magic des ordres du robot (`MT5_MAGIC` dans le script du robot) |
| `symboles` | sinon, les symboles que trade ce robot, ex. `["XAUUSD"]` |
| `commentaire` | sinon, un texte présent dans le commentaire des ordres |

⚠️ **Important** : dans le script actuel, `MT5_MAGIC = 52754804` est le même pour tous.
Si tes 3 robots sont des copies du même script sur le même compte, donne à chacun un `MT5_MAGIC` différent
(ligne ~220 du script), sinon le serveur ne peut pas savoir quel robot a pris quel trade —
ou utilise le filtre `symboles` si chaque robot trade une paire différente.

Le gain affiché inclut commission et swap.

### Robots sur des comptes MT5 différents ?

Mets `"source": "csv"` et indique pour chaque robot le chemin de son fichier `mt5_trades_live.csv`
(ex. `"csv": "C:\\Users\\toi\\Documents\\assistant_trading_robot\\mt5_trades_live.csv"`).
Si MT5 n'est pas joignable, le serveur bascule aussi automatiquement sur les CSV.

## 3. Installer l'appli sur le téléphone

- **iPhone (Safari)** : bouton Partager → « Sur l'écran d'accueil ».
- **Android (Chrome)** : menu ⋮ → « Ajouter à l'écran d'accueil ».

## 4. Voir les trades hors de chez toi (4G)

Le plus simple et sûr : installe **Tailscale** (gratuit) sur le PC et sur le téléphone, avec le même compte.
Ouvre ensuite `http://<adresse Tailscale du PC>:8765` (adresse en 100.x.x.x affichée dans Tailscale).
N'ouvre pas le port sur ta box internet.

## Sécurité

- L'appli est en **lecture seule** : elle ne peut ni passer ni fermer d'ordre.
- Le code d'accès est dans `robots_config.json` ; change-le quand tu veux (relance le serveur ensuite).
- Ce fichier n'est pas envoyé sur GitHub (`.gitignore`).
