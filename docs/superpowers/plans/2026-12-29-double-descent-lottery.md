# Double descente et élagage : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mesurer si le pic de double descente, le long d'un chemin d'élagage (lottery ticket), tombe au même nombre de poids que pour des CNN denses ou au seuil d'interpolation du réseau élagué.

**Architecture:** Un paquet `src/` (données, modèle, entraînement, élagage) utilisé par deux scripts qui écrivent un CSV par run dans `results/`. Un module `analysis/` lit ces CSV, trouve le seuil d'interpolation et trace les 3 figures, montrées dans `notebooks/results.ipynb`. Chaque personne travaille sur ses fichiers et s'appuie sur les interfaces fixées ici.

**Tech Stack:** Python ≥ 3.10, PyTorch, torchvision, numpy, pandas, matplotlib, pyyaml, pytest. Runs sur Kaggle (GPU T4/P100).

**Spec:** `docs/superpowers/specs/2026-12-29-double-descent-lottery-design.md`

## Global Constraints

- Toutes les valeurs (n = 10 000, bruit 0,2, Adam lr 1e-3, batch 128, 200 epochs, largeurs, 20 % par tour, 20 tours, seuil 0,01) viennent de la spec et ne sont écrites que dans `configs/*.yaml` ou comme valeurs par défaut, jamais en dur ailleurs.
- `data_seed` (quelles images, quels labels faux) est toujours 0 et indépendant de la graine d'entraînement `seed`.
- Erreur d'entraînement : sur les labels **bruités**. Erreur de test : sur le jeu de test **propre**.
- Seuls les poids des `nn.Conv2d` et `nn.Linear` sont élagables et comptés dans `n_weights`.
- Code, noms de fichiers et README en anglais (dépôt public). Commentaires libres.
- Les CSV vont dans git. Les fichiers `.pt` (poids, masques) n'y vont jamais (`.gitignore`).
- Schéma CSV unique pour tous les runs : `experiment,width,seed,round,n_weights,epoch,train_loss,train_error,test_loss,test_error`.

## Review Focus

1. Une session Kaggle coupée au milieu d'un balayage : relancer la même commande doit sauter les runs déjà finis (CSV présent) et reprendre l'élagage au tour suivant. Testé en Task 5.
2. Adam fait « repousser » des poids élagués : les masques sont réappliqués après chaque pas d'optimisation, et les poids élagués valent exactement 0 en fin d'entraînement. Testé en Task 3.
3. Changer `seed` ne doit pas changer quels labels sont faux. Testé en Task 1.
4. La largeur 64 n'atteint pas ~0 erreur d'entraînement en 200 epochs : on n'aurait alors pas de seuil d'interpolation. Vérifié par le run de calibration en Task 6 avant tout balayage.
5. Aucun run n'atteint le seuil (ou tous l'atteignent) : `interpolation_threshold` renvoie `nan` au lieu de planter, et la figure 3 l'indique. Testé en Task 7.

## Répartition

| Task | Qui | Peut commencer |
|---|---|---|
| 0 Repo | Yacine | jour 1 |
| 1 Données | tests : Toma, code : Yacine | jour 1 |
| 2 Modèle + utils | Davy | jour 1 |
| 3 Entraînement | Davy | après 2 |
| 4 Élagage | tests : Toma, code : Davy | tests jour 2, code après 3 |
| 5 Configs + scripts | Yacine | après 1 et 3 |
| 6 Expériences | Yacine (principal), Yani (témoin, graine 1) | après 5 (dense), après 4 (élagage) |
| 7 Seuil | Toma | jour 3 (données synthétiques) |
| 8 Figures + notebook | Yacine | après 7 |
| 9 Notebook jouet | Yani | jour 1, indépendant |
| 10 README | Yacine + tous | fin |

Règle : chaque Task se fait sur une branche `taskN-nom` et passe par une pull request relue par une autre personne (Davy relit Yacine, Toma relit Davy).

---

### Task 0 : Dépôt

**Files:**
- Create: `README.md` (titre + une ligne), `requirements.txt`, `.gitignore`, `pyproject.toml` (config pytest : `pythonpath = ["."]`), `src/__init__.py`, `analysis/__init__.py`, `tests/__init__.py`

- [ ] **Step 1:** Créer le dépôt GitHub public `double-descent-lottery`, ajouter les 3 autres comme collaborateurs, protéger `main` (pull request obligatoire).
- [ ] **Step 2:** `requirements.txt` : `torch torchvision numpy pandas matplotlib pyyaml pytest jupyter`. `.gitignore` : `data/`, `*.pt`, `__pycache__/`, `.ipynb_checkpoints/`, `figures/*.png` exclus **sauf** les figures finales (ajoutées à la main en Task 8).
- [ ] **Step 3:** Vérifier : `pip install -r requirements.txt && pytest` → `no tests ran`, code de sortie 5.
- [ ] **Step 4:** Commit `chore: repo skeleton` sur `main`.

---

### Task 1 : Données

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py` (écrit par Toma en premier)

**Interfaces:**
- Produces:
  - `subsample_indices(n_total: int, n: int, seed: int) -> np.ndarray` (indices uniques, longueur n)
  - `add_label_noise(labels: np.ndarray, noise: float, num_classes: int, seed: int) -> np.ndarray`
  - `get_dataloaders(n_train: int = 10_000, noise: float = 0.2, data_seed: int = 0, shuffle_seed: int = 0, batch_size: int = 128, root: str = "data") -> tuple[DataLoader, DataLoader, DataLoader]` qui renvoie `(train_loader, train_eval_loader, test_loader)`. `train_loader` mélange avec un `torch.Generator` initialisé à `shuffle_seed`, et `train_eval_loader` contient les mêmes images et labels bruités, sans mélange.

- [ ] **Step 1: Tests (Toma)**

```python
def test_noise_fraction_exact():
    y = np.random.default_rng(0).integers(0, 10, 10_000)
    y2 = add_label_noise(y, 0.2, 10, seed=0)
    assert (y2 != y).sum() == 2_000          # chaque label choisi change vraiment

def test_noise_zero_is_identity():
    y = np.arange(100) % 10
    assert np.array_equal(add_label_noise(y, 0.0, 10, seed=0), y)

def test_noise_deterministic():
    y = np.arange(1000) % 10
    assert np.array_equal(add_label_noise(y, 0.2, 10, 0), add_label_noise(y, 0.2, 10, 0))
    assert not np.array_equal(add_label_noise(y, 0.2, 10, 0), add_label_noise(y, 0.2, 10, 1))

def test_noisy_labels_in_range():
    y2 = add_label_noise(np.arange(1000) % 10, 0.5, 10, 0)
    assert y2.min() >= 0 and y2.max() <= 9

def test_subsample_unique_and_sized():
    idx = subsample_indices(50_000, 10_000, seed=0)
    assert len(idx) == 10_000 and len(np.unique(idx)) == 10_000 and idx.max() < 50_000

@pytest.mark.slow   # télécharge CIFAR-10
def test_shuffle_seed_does_not_change_noisy_labels():   # Review Focus 3
    _, ev_a, _ = get_dataloaders(n_train=500, shuffle_seed=0)
    _, ev_b, _ = get_dataloaders(n_train=500, shuffle_seed=1)
    ya = torch.cat([y for _, y in ev_a]); yb = torch.cat([y for _, y in ev_b])
    assert torch.equal(ya, yb)
```

Déclarer le marqueur `slow` dans `pyproject.toml`.

- [ ] **Step 2:** `pytest tests/test_data.py -v` → FAIL (`ImportError`).
- [ ] **Step 3 (Yacine):** Implémenter les trois fonctions. Bruit : tirer exactement `round(noise * len(labels))` indices sans remise, puis pour chacun une classe tirée uniformément parmi les 9 autres (`(y + rng.integers(1, num_classes)) % num_classes`). Normalisation CIFAR-10 standard (moyenne `(0.4914, 0.4822, 0.4465)`, écart-type `(0.2470, 0.2435, 0.2616)`), aucune augmentation. Test : `torchvision.datasets.CIFAR10(train=False)` complet, labels propres.
- [ ] **Step 4:** `pytest tests/test_data.py -v` → 6 passed.
- [ ] **Step 5:** PR `task1-data`, relue par Toma.

---

### Task 2 : Modèle et utilitaires

**Files:**
- Create: `src/models.py`, `src/utils.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `make_cnn(width: int, num_classes: int = 10) -> nn.Module` (architecture de la spec)
  - `set_seed(seed: int) -> None` (random, numpy, torch, cuda)
  - `load_config(path: str) -> dict`
  - `prunable_params(model: nn.Module) -> dict[str, nn.Parameter]` : nom → `.weight` de chaque `Conv2d` et `Linear`
  - `count_nonzero_weights(model: nn.Module) -> int` sur `prunable_params`

- [ ] **Step 1: Tests**

```python
@pytest.mark.parametrize("w", [1, 8, 64])
def test_output_shape(w):
    assert make_cnn(w)(torch.zeros(2, 3, 32, 32)).shape == (2, 10)

def test_prunable_count_width1():
    # conv: 3*1*9 + 1*2*9 + 2*4*9 + 4*8*9 = 405, linear: 8*10 = 80
    assert count_nonzero_weights(make_cnn(1)) == 485

def test_prunable_excludes_bn_and_bias():
    names = prunable_params(make_cnn(4)).keys()
    assert all(n.endswith("weight") for n in names) and len(names) == 5

def test_set_seed_reproducible():
    set_seed(0); a = make_cnn(4).state_dict()
    set_seed(0); b = make_cnn(4).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
```

- [ ] **Step 2:** `pytest tests/test_models.py -v` → FAIL.
- [ ] **Step 3:** Implémenter. Conv sans biais, `nn.MaxPool2d` de tailles 1, 2, 2, 8 (taille 1 = identité), puis `Flatten` et `Linear(8*width, 10)`.
- [ ] **Step 4:** `pytest tests/test_models.py -v` → 6 passed.
- [ ] **Step 5:** PR `task2-model`, relue par Toma.

---

### Task 3 : Entraînement

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `make_cnn`, `prunable_params`, `count_nonzero_weights` (Task 2).
- Produces:
  - `evaluate(model, loader, device: str) -> tuple[float, float]` : `(loss moyenne, erreur entre 0 et 1)`
  - `train_model(model, train_loader, train_eval_loader, test_loader, epochs: int, lr: float, device: str, masks: dict[str, torch.Tensor] | None = None, log_every: int = 1) -> list[dict]` : une ligne par epoch loggée (et toujours la dernière), avec les clés `epoch, train_loss, train_error, test_loss, test_error, n_weights`
  - `write_rows(rows: list[dict], path: str, extra: dict) -> None` : ajoute les colonnes `extra` (`experiment, width, seed, round`) et écrit le CSV dans l'ordre du schéma (Global Constraints), en créant les dossiers

- [ ] **Step 1: Tests** (données synthétiques, pas de téléchargement)

```python
def tiny_loaders():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, 32, 32, generator=g); y = torch.randint(0, 10, (64,), generator=g)
    dl = DataLoader(TensorDataset(x, y), batch_size=16)
    return dl, dl, dl

def test_memorizes_tiny_set():
    rows = train_model(make_cnn(8), *tiny_loaders(), epochs=60, lr=1e-2, device="cpu")
    assert rows[-1]["train_error"] <= 0.05

def test_masks_stay_zero():                     # Review Focus 2
    m = make_cnn(4); masks = {n: (torch.rand_like(p) > 0.5).float() for n, p in prunable_params(m).items()}
    train_model(m, *tiny_loaders(), epochs=5, lr=1e-2, device="cpu", masks=masks)
    for n, p in prunable_params(m).items():
        assert torch.all(p[masks[n] == 0] == 0)

def test_last_epoch_always_logged():
    rows = train_model(make_cnn(2), *tiny_loaders(), epochs=7, lr=1e-3, device="cpu", log_every=5)
    assert [r["epoch"] for r in rows] == [5, 7]

def test_write_rows_schema(tmp_path):
    p = tmp_path / "a" / "r.csv"
    write_rows([{"epoch": 1, "train_loss": 1., "train_error": .5, "test_loss": 1., "test_error": .5, "n_weights": 10}],
               str(p), {"experiment": "dense", "width": 4, "seed": 0, "round": 0})
    assert list(pd.read_csv(p).columns) == ["experiment","width","seed","round","n_weights","epoch",
                                            "train_loss","train_error","test_loss","test_error"]
```

- [ ] **Step 2:** `pytest tests/test_train.py -v` → FAIL.
- [ ] **Step 3:** Implémenter. Adam lr constant, cross-entropy. Si `masks` est donné : l'appliquer avant la première epoch, puis `p.data.mul_(mask)` après **chaque** `optimizer.step()`.
- [ ] **Step 4:** `pytest tests/test_train.py -v` → 4 passed.
- [ ] **Step 5:** PR `task3-train`, relue par Toma. **Annoncer au groupe dès le merge** : Yacine et Yani en dépendent.

---

### Task 4 : Élagage

**Files:**
- Create: `src/prune.py`
- Test: `tests/test_prune.py` (écrit par Toma à partir du papier de Frankle, dès le jour 2, avec les signatures ci-dessous)

**Interfaces:**
- Consumes: Tasks 1 à 3.
- Produces:
  - `global_magnitude_mask(model, current_masks: dict[str, Tensor] | None, fraction: float = 0.2) -> dict[str, Tensor]` : retire `fraction` des poids **encore présents**, classés tous ensemble (toutes couches) par |w|. Le nouveau masque est inclus dans l'ancien.
  - `apply_masks(model, masks) -> None`
  - `rewind(model, init_state: dict, masks) -> None` : recharge les poids de départ, puis applique les masques
  - `run_imp(cfg: dict, seed: int, out_dir: str) -> None` : tour 0 = réseau dense de largeur `cfg["width"]`, puis tours 1 à `cfg["rounds"]`. Écrit `out_dir/round{r:02d}_seed{seed}.csv` (`experiment="imp"`) et sauvegarde `init.pt`, `mask_round{r:02d}.pt`, `final_round{r:02d}.pt` dans `out_dir/ckpt_seed{seed}/`
  - `run_random_reinit(cfg: dict, seed: int, masks_dir: str, out_dir: str) -> None` : pour chaque `mask_round{r}.pt` du dossier, nouveau modèle initialisé avec `set_seed(100 + seed)`, masque appliqué, entraîné. Écrit `round{r:02d}_seed{seed}.csv` (`experiment="imp_random"`)

- [ ] **Step 1: Tests (Toma)**

```python
def test_first_round_keeps_80_percent():
    m = make_cnn(8); total = count_nonzero_weights(m)
    masks = global_magnitude_mask(m, None, 0.2)
    kept = sum(int(v.sum()) for v in masks.values())
    assert abs(kept - round(0.8 * total)) <= 1

def test_second_round_nested_and_64_percent():
    m = make_cnn(8); total = count_nonzero_weights(m)
    m1 = global_magnitude_mask(m, None, 0.2); apply_masks(m, m1)
    m2 = global_magnitude_mask(m, m1, 0.2)
    assert all(torch.all(m2[k] <= m1[k]) for k in m1)
    assert abs(sum(int(v.sum()) for v in m2.values()) - round(0.64 * total)) <= 2

def test_prunes_smallest_globally():
    m = make_cnn(8); masks = global_magnitude_mask(m, None, 0.2)
    p = prunable_params(m)
    kept = torch.cat([p[k].detach().abs()[masks[k] == 1] for k in p])
    gone = torch.cat([p[k].detach().abs()[masks[k] == 0] for k in p])
    assert kept.min() >= gone.max()

def test_rewind_exact():
    set_seed(0); m = make_cnn(4); init = copy.deepcopy(m.state_dict())
    with torch.no_grad():
        for p in m.parameters(): p.add_(1.0)
    masks = global_magnitude_mask(m, None, 0.5); rewind(m, init, masks)
    for k, p in prunable_params(m).items():
        assert torch.equal(p[masks[k] == 1], init[k][masks[k] == 1])
        assert torch.all(p[masks[k] == 0] == 0)

def test_masks_only_prunable():
    assert set(global_magnitude_mask(make_cnn(4), None).keys()) == set(prunable_params(make_cnn(4)).keys())
```

- [ ] **Step 2:** `pytest tests/test_prune.py -v` → FAIL.
- [ ] **Step 3 (Davy):** Implémenter. Dans `run_imp` : `set_seed(seed)`, créer le modèle, sauver `init.pt` **avant** tout entraînement. Au tour r ≥ 1 : charger `final_round{r-1}.pt`, calculer le masque à partir de ces poids entraînés, `rewind` vers `init.pt`, entraîner avec les masques. Reprise : sauter tout tour dont le CSV et `final_round` existent déjà.
- [ ] **Step 4:** `pytest tests/test_prune.py -v` → 5 passed. Toma relit `prune.py` en comparant avec la section 2 (« Identifying winning tickets ») de Frankle & Carbin.
- [ ] **Step 5:** PR `task4-prune`, relue par Toma.

---

### Task 5 : Configs et scripts

**Files:**
- Create: `configs/dense.yaml`, `configs/imp.yaml`, `scripts/run_dense.py`, `scripts/run_imp.py`
- Test: `tests/test_scripts.py`

**Interfaces:**
- Consumes: `get_dataloaders`, `make_cnn`, `train_model`, `write_rows`, `run_imp`, `run_random_reinit`.
- Produces (les commandes utilisées sur Kaggle) :
  - `python scripts/run_dense.py --config configs/dense.yaml --seed 0 [--widths 1 2 4] [--epochs E]` → `results/dense/width{k:02d}_seed{s}.csv`, avec `round = 0`
  - `python scripts/run_imp.py --config configs/imp.yaml --seed 0 [--mode rewind|random] [--epochs E] [--rounds R]` → `results/imp/…` (rewind) ou `results/imp_random/…` (random, lit les masques de `results/imp/ckpt_seed{s}/`)
  - `--epochs` et `--rounds` écrasent la config (pour les tests et la calibration)

Contenu de `dense.yaml` : `experiment: dense, widths: [1,2,4,6,8,10,12,16,24,32,48,64], n_train: 10000, noise: 0.2, data_seed: 0, batch_size: 128, epochs: 200, lr: 0.001, log_every: 5`. `imp.yaml` : les mêmes clés, avec `width: 64, rounds: 20, fraction: 0.2` à la place de `widths`.

- [ ] **Step 1: Tests**

```python
def test_dense_resume_skips_done(tmp_path, monkeypatch):     # Review Focus 1
    # lancer run_dense sur widths [1] avec n_train=200, epochs=1 et results/ dans tmp_path,
    # noter le mtime du CSV, relancer : le fichier n'est pas réécrit
    ...
    assert mtime_after == mtime_before

def test_imp_resume_continues(tmp_path):                      # Review Focus 1
    # run_imp avec width=2, rounds=2, epochs=1, n_train=200 ; supprimer round02 ; relancer
    # → round02 recréé, round00 et round01 non réécrits
    ...
```

Ajouter un champ `results_root` dans la config, et des fonctions `main(argv: list[str] | None = None)` dans les scripts pour pouvoir les tester sans sous-processus. Marquer ces tests `slow`.

- [ ] **Step 2:** `pytest tests/test_scripts.py -v -m slow` → FAIL.
- [ ] **Step 3:** Implémenter. `run_dense` : pour chaque largeur, sauter si le CSV existe, sinon `set_seed(seed)`, puis modèle, `train_model` et `write_rows`. Device = `"cuda"` si disponible.
- [ ] **Step 4:** `pytest -v -m slow` → tout passe. Puis `pytest` (rapide) → tout passe.
- [ ] **Step 5:** PR `task5-scripts`, relue par Davy.

---

### Task 6 : Expériences (runs, pas de code)

Sur Kaggle : un notebook qui fait `git clone`, `pip install -r requirements.txt`, puis lance les commandes. Le dossier `results/` est recopié dans le dépôt à la fin de chaque session (PR `results-…`, CSV seulement).

- [ ] **Step 1 (Yacine), calibration, Review Focus 4 :** `run_dense.py --seed 0 --widths 64`. Vérifier dans le CSV : `train_error` final ≤ 0,01. Sinon refaire avec `--epochs 300` et mettre à jour `epochs` dans **les deux** configs. Noter le temps du run dans le README.
- [ ] **Step 2 (Yacine) :** `run_dense.py --seed 0` (balayage complet). Vérifier : 12 CSV, et le test error final des largeurs autour du seuil plus haut que ses voisins (pic visible).
- [ ] **Step 3 (Yacine) :** `run_imp.py --seed 0 --mode rewind` → 21 CSV (tours 0 à 20).
- [ ] **Step 4 (Yani) :** `run_imp.py --seed 0 --mode random` (après Step 3, besoin des masques : les télécharger depuis la sortie Kaggle de Yacine).
- [ ] **Step 5 (Yani) :** `run_dense.py --seed 1` puis `run_imp.py --seed 1 --mode rewind`.

Les Steps 4 et 5 sont optionnels pour répondre à la question. Si au jour 10 ils ne sont pas faits, la figure 2 est tracée sans témoin et le README le dit.

---

### Task 7 : Seuil d'interpolation et pic

**Files:**
- Create: `analysis/threshold.py`
- Test: `tests/test_threshold.py`

**Interfaces:**
- Produces:
  - `load_results(pattern: str) -> pd.DataFrame` (concatène les CSV, par exemple `"results/dense/*.csv"`)
  - `final_rows(df: pd.DataFrame) -> pd.DataFrame` : la dernière epoch de chaque `(experiment, width, seed, round)`
  - `interpolation_threshold(df_final: pd.DataFrame, x_col: str = "n_weights", tol: float = 0.01) -> float` : le plus petit `x_col` dont `train_error ≤ tol`, ou `nan` si aucun
  - `peak_location(df_final: pd.DataFrame, x_col: str = "n_weights") -> float` : la valeur de `x_col` où `test_error` est maximal
  - Avec plusieurs graines : moyenne par `x_col` avant le calcul (les deux fonctions)

- [ ] **Step 1: Tests** (DataFrames construits à la main)

```python
def df(xs, tr, te):
    return pd.DataFrame({"n_weights": xs, "train_error": tr, "test_error": te})

def test_threshold_basic():
    assert interpolation_threshold(df([10, 20, 40, 80], [.5, .2, .005, 0.], [.4, .5, .6, .3])) == 40

def test_threshold_none_reached():                   # Review Focus 5
    assert math.isnan(interpolation_threshold(df([10, 20], [.5, .3], [.4, .5])))

def test_threshold_all_reached():
    assert interpolation_threshold(df([10, 20], [0., 0.], [.4, .5])) == 10

def test_peak():
    assert peak_location(df([10, 20, 40, 80], [.5, .2, .0, .0], [.4, .5, .6, .3])) == 40

def test_seed_average():
    d = pd.concat([df([10, 20], [.0, .0], [.2, .6]), df([10, 20], [.0, .0], [.8, .4])])
    assert peak_location(d) == 10                    # moyennes 0.5 contre 0.5 → départager par le premier
```

Rendre `peak_location` déterministe en cas d'égalité : le plus petit `x_col`.

- [ ] **Step 2:** `pytest tests/test_threshold.py -v` → FAIL.
- [ ] **Step 3 (Toma):** Implémenter.
- [ ] **Step 4:** `pytest tests/test_threshold.py -v` → 5 passed.
- [ ] **Step 5:** PR `task7-threshold`, relue par Yacine.

---

### Task 8 : Figures et notebook de résultats

**Files:**
- Create: `analysis/plots.py`, `notebooks/results.ipynb`, `figures/fig1_dense.png`, `figures/fig2_pruning.png`, `figures/fig3_compare.png`
- Test: `tests/test_plots.py`

**Interfaces:**
- Consumes: `load_results`, `final_rows`, `interpolation_threshold`, `peak_location`.
- Produces:
  - `fig_dense(df_final) -> Figure` : erreurs train et test en fonction de `n_weights` (axe x en log), ligne verticale au seuil
  - `fig_pruning(df_rewind_final, df_random_final: pd.DataFrame | None = None) -> Figure` : erreurs en fonction des poids restants. Le témoin est en pointillés s'il est fourni
  - `fig_compare(df_dense_final, df_rewind_final) -> Figure` : 2 panneaux, (a) test error en fonction de `n_weights` pour les deux chemins, (b) la même chose avec `n_weights / interpolation_threshold(...)` en x, et une ligne verticale à x = 1. Si un seuil vaut `nan`, le panneau (b) affiche le texte « no interpolation threshold »

- [ ] **Step 1: Tests** : pour chaque fonction, un DataFrame synthétique de 4 lignes → renvoie une `matplotlib.figure.Figure` ; `fig_compare` avec un seuil `nan` ne lève pas d'exception.
- [ ] **Step 2:** `pytest tests/test_plots.py -v` → FAIL.
- [ ] **Step 3 (Yacine):** Implémenter. Puis `results.ipynb`, dans cet ordre : (1) le phénomène en 3 phrases, (2) figure 1, (3) figure 2, (4) figure 3, (5) un tableau `peak_location` et `interpolation_threshold` pour chaque chemin, (6) la conclusion, (7) les limites (une seule architecture, un seul niveau de bruit, peu de graines). Les cellules sauvent les PNG dans `figures/`.
- [ ] **Step 4:** `pytest -v` → tout passe. `jupyter nbconvert --execute --to notebook notebooks/results.ipynb` se termine sans erreur.
- [ ] **Step 5:** PR `task8-figures`, relue par Toma (qui vérifie que les conclusions ne disent rien que les figures ne montrent pas).

---

### Task 9 : Notebook jouet (optionnel, Yani)

**Files:**
- Create: `notebooks/toy_double_descent.ipynb`

Double descente en régression avec des features aléatoires, numpy seulement, sur CPU, en moins de 30 secondes.

- [ ] **Step 1:** Données : `n = 100` points, x ∈ R^5 gaussien, y = ⟨w*, x⟩ + bruit (σ = 0,5), 1 000 points de test.
- [ ] **Step 2:** Features : `relu(x @ W)` avec W gaussien de taille 5 × p, pour p de 10 à 1 000 (une trentaine de valeurs, plus serrées autour de 100).
- [ ] **Step 3:** Ajustement par moindres carrés de norme minimale (`np.linalg.pinv`), erreur de test moyennée sur 10 tirages de W.
- [ ] **Step 4:** Tracer l'erreur de test en fonction de p, avec une ligne verticale à p = n. Vérifier : pic visible autour de p = 100.
- [ ] **Step 5:** 3 à 4 phrases d'explication dans le notebook, puis PR `task9-toy`, relue par Toma.

Ce notebook ne bloque rien. S'il n'est pas fait, la présentation utilise la figure 1.

---

### Task 10 : README

- [ ] **Step 1:** En haut, la figure 3 et la conclusion en 2 phrases.
- [ ] **Step 2:** La question, puis les deux papiers en une ligne chacun.
- [ ] **Step 3:** « Reproduce » : `pip install`, `pytest`, les commandes de la Task 6, l'exécution du notebook, et les temps mesurés.
- [ ] **Step 4:** « Findings » et « Limitations », copiés depuis `results.ipynb`.
- [ ] **Step 5:** Auteurs (les quatre noms), références (Nakkiran et al. 2019, Frankle & Carbin 2019, He et al. 2022).
