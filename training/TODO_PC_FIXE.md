# À faire plus tard sur le PC fixe (Windows, RTX 5060 Ti)

Coche les cases au fur et à mesure.

## 1. Vérifications avant de commencer

- [ ] Vérifier la VRAM réelle : `nvidia-smi` (dans PowerShell). La 5060 Ti existe en 8 ou 16 Go.
- [ ] Si la carte a moins de 16 Go : dans `configs/machines/win32.yaml`, passer `vision_model` à `"qwen2.5vl:3b"`
      (le 7b + le 8B + la voix ne tiennent pas ensemble en 12 Go), et corriger le commentaire « 16 GB ».
- [ ] Vérifier que les modèles de base existent encore sur huggingface.co :
  - `huihui-ai/Qwen3-4B-Instruct-2507-abliterated`
  - `huihui-ai/Qwen3-8B-abliterated`
  - Sinon, en prendre un autre et le passer avec `--base <repo>`.

## 2. Synchronisation (si pas encore fait)

- [ ] Appairer Syncthing côté Windows : accepter le dossier `glados` envoyé par le laptop.
- [ ] Récupérer le code : `git pull` sur la branche `myGLaDOS`.
- [ ] Récupérer les nouveaux exemples générés par le Raspberry Pi (branche `dataset-auto`, fichiers `training/parts/claude_*.jsonl`),
      puis refaire `merge_dataset.py` -> `eval_dataset.py` -> `refine_dataset.py` pour obtenir un `glados_dataset_final.jsonl` à jour.

## 3. Installer l'environnement d'entraînement (une seule fois)

Dans PowerShell (admin) :

```powershell
wsl --install -d Ubuntu
```

Redémarrer, puis dans Ubuntu (WSL) :

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip git build-essential cmake
python3 -m venv ~/glados-train && source ~/glados-train/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx : CUDA >= 12.8 obligatoire
pip install unsloth
python -c "import torch; print(torch.cuda.get_device_name(0))"          # doit afficher la 5060 Ti
```

Le repo Windows est visible dans WSL sous `/mnt/c/...` (ex : `cd /mnt/c/Users/<toi>/GLaDOS`).

## 4. Modèle 4B (le même que sur le laptop)

```bash
source ~/glados-train/bin/activate
python training/train_local.py
```

Puis dans PowerShell, à la racine du repo :

```powershell
ollama create glados-ft -f training/Modelfile
```

- [ ] Tester GLaDOS avec ce modèle. Le GGUF part sur le laptop au prochain `glados sync`.

## 5. Modèle 8B (PC fixe seulement, plus de culture)

```bash
python training/train_local.py --size 8b
```

```powershell
ollama create glados-ft-8b -f training/Modelfile.8b
```

- [ ] Dans `configs/machines/win32.yaml`, décommenter `llm_model: "glados-ft-8b"`.
- [ ] Comparer 4B et 8B sur les mêmes ~20 questions (culture, persona, tool calls, latence vocale).
- [ ] Garder le 8B seulement si la différence se sent. Sinon, recommenter la ligne.

## En cas de problème

- `no kernel image is available` : torch installé sans `cu128`. Le réinstaller avec la commande de l'étape 3.
- Manque de VRAM (`CUDA out of memory`) : ajouter `--seq 1024`, ou `--batch 1`.
- Le modèle 8B affiche `<think>` ou réfléchit à voix haute : vérifier qu'il a bien été créé avec `Modelfile.8b`, pas `Modelfile`.
- Si le modèle fine-tuné est moins bon : remettre `llm_model: "qwen3:4b-instruct"` dans `configs/my_glados.yaml`.
