# IBM Training Wheels Official

Questa repo permette di produrre da 0 il nostro modello finale, tramite `model_training.ipynb`:
1. Registra i giri effettuati con il bot Ahoora (avendo calcolato i veri limiti solo in un secondo momento, usa valori di `trackPos` tra `+-1.0` invece che `+-1.21`);
2. Addestra `ahoora_bc` tramite `bc.train_bc(...)` e le impostazioni nel notebook;
3. Addestra/usa il teacher Ahoora TD3 con Aggiustamenti, registra giri completi veloci, e mantiene i risultati sotto `96.5s` e `trackPos` sotto `+-1.21`;
4. Addestra la BC per i giri veloci, la copia in un attore td3 autonomo, addestra TD3 su questo attore, applica il "trim" alla fine della gara, dopodiché testa il risultato con `test_driver.py`.

File: `capture_ahoora.py`, `ahoora_java.py`, `torcs_collect.py`, `bc.py`, `gearbox.py`, `fast_laps.py`, `td3.py`, `test_driver.py`, e `model_training.ipynb`.

La pool di giri registrati con ahoora include quasi `4000` giri totali, metre quella per giri veloci comprende `550`, ottenuti tramite più modelli intermedi.
È possibile aumentare questa pool utilizzando `fast_laps.record_model_laps(...)`, e poi
`select_fast_laps(...)` ricostruisce una pool pulita, solo con giri sufficientemente veloci.

I file dei modelli sono in `models/`. L'insegnante e i modelli mix sono usati per ottenere la pool di giri veloci.

I dati usati per il training sono in `data/`. Se scaricato da drive, la cartella va estratta.

Sono stati inclusi giri a diverse impostazioni di velocità di Ahoora, per permettere di offrire più variazione di dati, anche se Ahoora diventa molto instabile intorno ai 2.4/2.5 km avvicinandosi a una velocità codificata dall'autore come `0.8`.

L'ambiente di conda è ottenuto partendo da miniconda, e installando i pacchetti in `requirements.txt`.

Si deve impostare `TORCS_RUNTIME_ROOT=/path/to/pyTORCS-docker` se si usa TORCS su un nuovo computer. Gli helper in python accettano anche `runtime_root=...`;

Per registrare nuovi giri con Ahoora bisogna impostare `ahoora_source_root=...` e `ahoora_build_root=...`.
