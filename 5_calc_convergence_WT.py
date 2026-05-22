import pandas as pd
import numpy as np
import MDAnalysis as mda
import matplotlib.pyplot as plt
from MDAnalysis.analysis import encore
from MDAnalysis.analysis import align
from scipy.spatial.distance import jensenshannon

# ==============================================================================
# 1. PRE-PROCESSING: Estrazione degli ultimi 800 frame (40ns)
# ==============================================================================
topology = "WT_J08.gro"
original_trajectories = [f"WT_J08_run{i}.xtc" for i in range(5)]
frames_to_keep = 800
sliced_trajectories = []

print("--- FASE 1: Estrazione degli ultimi 40ns ---")
for traj in original_trajectories:
    u_temp = mda.Universe(topology, traj)
    n_frames = len(u_temp.trajectory)
    start = max(0, n_frames - frames_to_keep) # Calcolo dinamico degli ultimi 800 frame

    sliced_filename = traj.replace(".xtc", "_last40ns.xtc")
    print(f"Salvataggio {frames_to_keep} frames da {traj} a {sliced_filename} (Da frame {start} a {n_frames})...")

    # Creiamo una nuova traiettoria fisica sul disco
    with mda.Writer(sliced_filename, u_temp.atoms.n_atoms) as W:
        for ts in u_temp.trajectory[start:]:
            W.write(u_temp.atoms)

    sliced_trajectories.append(sliced_filename)

# ==============================================================================
# 2. CARICAMENTO DELLE NUOVE TRAIETTORIE E TOPOLOGIA
# ==============================================================================
print("\n--- FASE 2: Caricamento e Topologia ---")
replicas = []
for traj in sliced_trajectories:
    u = mda.Universe(topology, traj)
    replicas.append(u)

n_replicas = len(replicas)
print(f"Lavorando su {n_replicas} repliche (ognuna da {len(replicas[0].trajectory)} frames).")

for i, u in enumerate(replicas):
    # Inizializzazione dell'attributo chainIDs
    u.add_TopologyAttr('chainIDs')

    # Assegnazione catene tramite SLICING
    u.residues[0:1133].atoms.chainIDs = 'A'
    u.residues[1133:2266].atoms.chainIDs = 'B'
    u.residues[2266:3399].atoms.chainIDs = 'C'
    u.residues[3399:3521].atoms.chainIDs = 'H'
    u.residues[3521:3640].atoms.chainIDs = 'L'

    # Rinumerazione globale coordinata
    n_residues = len(u.residues)
    nuovi_numeri = np.arange(15, 15 + n_residues)
    u.residues.resids = nuovi_numeri
    u.residues.resnums = nuovi_numeri

selection = "name CA and (chainID A or chainID H or chainID L)"

# ==============================================================================
# 3. PCA E OVERLAP CONFORMAZIONALE (Tra le repliche)
# ==============================================================================
if n_replicas > 1:
    print("\n--- FASE 3: Calcolo dell'Overlap Conformazionale (PCA) ---")

    ref = replicas[0]
    for i, u in enumerate(replicas):
        aligner = align.AlignTraj(u, ref, select=selection, in_memory=True)
        aligner.run()

    all_coords = []
    replica_indices = []

    for r_idx, u in enumerate(replicas):
        sel_atoms = u.select_atoms(selection)

        coords = []
        # Ora possiamo semplicemente iterare su tutta la traiettoria, perché abbiamo già tagliato il file!
        for ts in u.trajectory:
            coords.append(sel_atoms.positions.copy())
        coords = np.array(coords)

        coords_flat = coords.reshape(coords.shape[0], -1)
        all_coords.append(coords_flat)
        replica_indices.append(np.full(coords.shape[0], r_idx))

    all_coords = np.vstack(all_coords)
    replica_indices = np.concatenate(replica_indices)

    mean_coords = np.mean(all_coords, axis=0)
    centered_coords = all_coords - mean_coords
    cov_matrix = np.cov(centered_coords, rowvar=False)
    evals, evecs = np.linalg.eigh(cov_matrix)

    idx = np.argsort(evals)[::-1]
    evecs = evecs[:, idx]
    evals = evals[idx]

    projection = np.dot(centered_coords, evecs[:, :2])
    dres_matrix = np.zeros((n_replicas, n_replicas))

    x_min, x_max = projection[:, 0].min(), projection[:, 0].max()
    y_min, y_max = projection[:, 1].min(), projection[:, 1].max()

    grid_bins = 30
    histograms = []
    for r_idx in range(n_replicas):
        proj_r = projection[replica_indices == r_idx]
        hist, _, _ = np.histogram2d(proj_r[:, 0], proj_r[:, 1], bins=grid_bins,
                                    range=[[x_min, x_max], [y_min, y_max]], density=True)
        prob = (hist + 1e-10) / np.sum(hist + 1e-10)
        histograms.append(prob.flatten())

    for i in range(n_replicas):
        for j in range(i, n_replicas):
            if i == j:
                dres_matrix[i, j] = 0.0
            else:
                js_dist = jensenshannon(histograms[i], histograms[j])
                overlap = 1.0 - js_dist
                dres_matrix[i, j] = overlap
                dres_matrix[j, i] = overlap

    run_names = [f"Run_{i}" for i in range(n_replicas)]
    dres_df = pd.DataFrame(dres_matrix, columns=run_names, index=run_names)
    dres_df.to_csv("Ensemble_Overlap_DRES_Matrix_last40ns.csv")

    triu_idx = np.triu_indices(n_replicas, k=1)
    mean_overlap = np.mean(dres_matrix[triu_idx])
    print(f"Valore medio DRES Overlap (ultimi 40ns): {mean_overlap:.3f}")

    if mean_overlap >= 0.8:
        print("VERDETTO: Le repliche convergono sullo stesso spazio. Non è necessario aggiungere repliche.")
    else:
        print("VERDETTO: Overlap < 0.8. Le repliche stanno visitando spazi diversi negli ultimi 40ns.")

# ==============================================================================
# FASE 4: CONVERGENZA INTERNA (Corretta)
# ==============================================================================

ref_u = replicas[0]
sel_atoms_for_encore = ref_u.select_atoms(selection) # Usa la variabile 'selection' definita in precedenza
atom_indices = sel_atoms_for_encore.indices  
encore_selection = "index " + " ".join(map(str, atom_indices))

convergence_results = []
# Finestra più piccola per avere una curva (es. 20 step su 800 frame)
window_size = 40 

for i, u in enumerate(replicas):
    print(f"\nCalcolo convergenza interna per replica {i}...")

    # Ora encore_selection esiste ed è formattata correttamente!
    conv_data = encore.dres_convergence(u, window_size=window_size, select=encore_selection)
    convergence_results.append(conv_data)

    df = pd.DataFrame(conv_data)
    df.to_csv(f"DRES_convergence_run{i}_last40ns.csv")

    # --- LOGICA DEL VERDETTO REVISIONATA ---
    flat_data = np.ravel(conv_data)
    
    # Guardiamo se la divergenza stessa (non la std) ha toccato il fondo
    if len(flat_data) >= 3:
        # Controlliamo il penultimo valore (l'ultimo è matematicamente 0.0)
        penultimo_valore = flat_data[-2]
        print(f"  -> Valore JSD penultimo blocco: {penultimo_valore:.4f}")

        # Soglia rigorosa: se la divergenza prima dell'ultimo step è quasi nulla
        if penultimo_valore < 0.02: 
            print(f"  -> VERDETTO RUN {i}: POSSIBILE CONVERGENZA \u2705")
        else:
            print(f"  -> VERDETTO RUN {i}: NON STABILE \u274C (Curva ancora in discesa)")
    else:
        print(f"  -> ERRORE: Pochi punti per calcolare un trend. Riduci window_size.")

print("\n[FINISH] Analisi della convergenza interna completata.")

# ==============================================================================
# FASE 4.1: PLOT DEL GRAFICO DI CONVERGENZA
# ==============================================================================
print("\nGenerazione del grafico di convergenza...")
plt.figure(figsize=(10, 6))

for i, conv_data in enumerate(convergence_results):
    # Appiattiamo l'array nel caso in cui encore restituisca una matrice 2D
    y_values = np.ravel(conv_data)
    x_values = np.arange(1, len(y_values) + 1)

    # Tracciamo la curva per ogni replica
    plt.plot(x_values, y_values, marker='o', linewidth=2, label=f'Run {i}')

plt.xlabel('Finestre Temporali Cumulative')
plt.ylabel('Jensen-Shannon Divergence (JSD)')
plt.title('DRES Convergence - Analisi Ultimi 40ns')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

plt.tight_layout()
plt.savefig('DRES_Convergence_Plot.png', dpi=300)
print("-> Grafico salvato con successo in 'DRES_Convergence_Plot.png'.")
print("-> Ispeziona l'immagine: se le curve formano un plateau prima della fine, le MD sono convergenti.")


# ==============================================================================
# FASE 5: BLOCK BOOTSTRAP OVERLAP (Bug corretto)
# ==============================================================================
def block_bootstrap_overlap(projection, replica_indices, n_replicas, grid_bins, x_range, y_range, n_bootstraps=100, block_size=40):
    all_bootstrap_means = []
    
    frames_per_replica = 400
    n_blocks = frames_per_replica // block_size
    
    print(f"\nAvvio Bootstrap ({n_bootstraps} ricampionamenti con blocchi di {block_size} frame)...")
    
    for b in range(n_bootstraps):
        bootstrap_histograms = []
        
        for r_idx in range(n_replicas):
            proj_r = projection[replica_indices == r_idx]
            
            sampled_indices = []
            for _ in range(n_blocks):
                block_start = np.random.randint(0, n_blocks) * block_size
                sampled_indices.extend(range(block_start, block_start + block_size))
            
            proj_sampled = proj_r[sampled_indices]
            
            # CORREZIONE 3: Uso corretto degli argomenti interni alla funzione
            hist, _, _ = np.histogram2d(proj_sampled[:, 0], proj_sampled[:, 1], bins=grid_bins,
                                        range=[x_range, y_range], density=True)
            prob = (hist + 1e-10) / np.sum(hist + 1e-10)
            bootstrap_histograms.append(prob.flatten())
        
        overlaps = []
        for i in range(n_replicas):
            for j in range(i + 1, n_replicas):
                js_dist = jensenshannon(bootstrap_histograms[i], bootstrap_histograms[j])
                overlaps.append(1.0 - js_dist)
                
        all_bootstrap_means.append(np.mean(overlaps))
        
    mean_overlap = np.mean(all_bootstrap_means)
    std_err = np.std(all_bootstrap_means)
    ci_lower = np.percentile(all_bootstrap_means, 2.5)
    ci_upper = np.percentile(all_bootstrap_means, 97.5)
    
    return mean_overlap, std_err, (ci_lower, ci_upper)

# Esecuzione del Bootstrap
mean_b, std_b, ci_b = block_bootstrap_overlap(
    projection, replica_indices, n_replicas, grid_bins=30, 
    x_range=[x_min, x_max], y_range=[y_min, y_max], n_bootstraps=200, block_size=40
)

print(f"--- RISULTATI BOOTSTRAP SULL'OVERLAP ---")
print(f"Overlap Medio: {mean_b:.3f} \u00b1 {std_b:.3f}")
print(f"Intervallo di Confidenza 95%: [{ci_b[0]:.3f} - {ci_b[1]:.3f}]")