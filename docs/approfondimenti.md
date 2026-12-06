# Approfondimenti

Questo file raccoglie i dettagli implementativi secondari spostati dalla relazione al repository nella versione di dicembre 2026. I numeri sono quelli prodotti da `src/evaluate.py` e archiviati in `results/`.

## 1. Confronto fra algoritmi con protocollo uniforme

`evaluate.compare_configurations` valuta K-Means, Gaussian Mixture e clustering gerarchico di Ward sugli stessi valori di k (3, 4, 5), sulle stesse variabili trasformate e con le stesse metriche. Il risultato è in `results/confronto_configurazioni.csv`.

| Algoritmo | k | Silhouette | ARI vs profili latenti | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Gruppo più grande |
|---|---|---|---|---|---|---|
| K-Means | 3 | 0,417 | 0,396 | 0,935 | 557 | 222 |
| K-Means (adottata) | 4 | 0,490 | 0,590 | 0,743 | 752 | 176 |
| K-Means | 5 | 0,453 | 0,548 | 0,905 | 718 | 128 |
| Gaussian Mixture | 3 | 0,468 | 0,400 | 0,642 | 530 | 326 |
| Gaussian Mixture | 4 | 0,471 | 0,633 | 0,769 | 698 | 186 |
| Gaussian Mixture | 5 | 0,273 | 0,476 | 1,284 | 392 | 175 |
| Ward | 3 | 0,468 | 0,400 | 0,642 | 530 | 326 |
| Ward | 4 | 0,479 | 0,600 | 0,751 | 720 | 203 |
| Ward | 5 | 0,401 | 0,603 | 0,797 | 651 | 166 |

Configurazione degli algoritmi (`segmentation.make_model`): K-Means con inizializzazione k-means++, 20 inizializzazioni e seme 42; Gaussian Mixture con covarianza completa (default di scikit-learn), 5 inizializzazioni e seme 42; Ward (`AgglomerativeClustering`, linkage "ward") è deterministico e non usa semi.

- k = 4 è il valore con la silhouette più alta per tutti e tre gli algoritmi.
- A k = 4 nessun algoritmo vince su entrambe le metriche: K-Means ha la silhouette più alta, Gaussian Mixture l'ARI più alto.
- A k = 3 Gaussian Mixture e Ward producono la stessa partizione (ARI fra le due = 1,000): isolano 84 inattivi e 70 nuovi clienti; i restanti 326 clienti, fra cui 3 dei nuovi a k = 4, formano un unico gruppo.
- A k = 5 Gaussian Mixture degrada (silhouette 0,273); Ward conserva l'ARI (0,603).
- Anche Calinski-Harabasz è massimo a k = 4 per tutti e tre gli algoritmi; Davies-Bouldin è minimo a k = 4 per K-Means, mentre per Gaussian Mixture e Ward è minimo a k = 3, dove però i gruppi sono soltanto tre e molto sbilanciati.

Il test `TestUniformComparison` in `tests/test_evaluate.py` verifica che ogni algoritmo sia valutato sugli stessi k.

## 2. Codice citato nella relazione

La relazione riporta solo tre listati (profili del generatore, preprocessore, scelta di k). Gli altri estratti si leggono direttamente nel codice:

| Argomento | File | Funzione o punto |
|---|---|---|
| Generazione di un cliente con i vincoli di coerenza | `src/generate_data.py` | `generate()` |
| Imputazione dei valori mancanti | `src/segmentation.py` | `clean_data()` |
| Filtri applicati alla sola visualizzazione | `src/app.py` | costruzione di `view` |
| Assegnazione di un nuovo cliente | `src/segmentation.py` | `SegmentationModel.predict()` |
| Validazione e calcolo del segmento nella scheda Nuovo cliente | `src/app.py`, `src/newclients.py` | `validate_new_client()` |
| Riaddestramento controllato | `src/newclients.py` | `retrain_comparison()` |
| Stabilità rispetto al campionamento | `src/evaluate.py` | `bootstrap_stability()` |
| Simulazione di campagna e sensibilità | `src/evaluate.py`, `src/config.py` | `campaign_simulation()`, `campaign_sensitivity()`, `CAMPAIGN_ASSUMPTIONS` |

## 3. Nuovi clienti e riaddestramento: criticità e miglioramenti

1. Etichette non stabili. I nomi dei segmenti sono assegnati da regole sui centroidi. Con un riaddestramento un segmento può cambiare composizione (nello scenario E il 15% dei clienti cambia segmento) e con altri valori di k può comparire un gruppo senza nome (“Gruppo n”). Miglioramento: associare i nuovi centroidi ai precedenti con l’algoritmo ungherese, in modo che ogni gruppo conservi nome e significato.
2. Riaddestramento a lotti e k fisso. K-Means non è incrementale e il numero di gruppi resta quello in uso, senza rifare la scelta di k. Miglioramento: riaddestramento programmato (per esempio mensile) con nuova scansione di k, oppure varianti incrementali come MiniBatchKMeans per grandi volumi.
3. Qualità dei dati inseriti. Un solo operatore inserisce i valori a mano, senza autenticazione. La validazione intercetta le incoerenze, ma non i valori plausibili e sbagliati. Miglioramento: controllo dei valori anomali, registro delle operazioni e un passaggio di approvazione prima dell’inclusione nel modello.
4. Persistenza su file. CSV e JSON non gestiscono accessi simultanei e non permettono di correggere o cancellare un cliente già salvato. Inoltre, il modello adottato non è salvato come file ma ricostruito dai dati. Miglioramento: un database con transazioni, modifica e annullamento, e versioni del modello salvate e confrontabili.
5. Variabili inserite a mano. In un sistema reale richieste, importo e recency si ricavano dallo storico degli ordini e aggiornano lo stesso cliente nel tempo, senza essere digitate. Qui il modulo sostituisce quel flusso per rendere dimostrabile l’idea. Miglioramento: calcolare le variabili da una tabella di transazioni, aggiornare i clienti esistenti e riassegnare il segmento a ogni scadenza.
6. Inserimento di un cliente alla volta. La scheda accetta un solo cliente per volta. Va bene per una dimostrazione, ma non per un’azienda che, per esempio, acquisisce un portafoglio clienti o riceve ogni settimana un’estrazione dal gestionale. Miglioramento (non realizzato): un’importazione massiva da file CSV, con un modello (template) scaricabile dalla scheda che indichi le colonne obbligatorie, il formato delle date e dei decimali. Riuserebbe la validazione per riga già presente, ma richiederebbe scelte da documentare e collaudare. Andrebbero gestiti il separatore e la codifica dei file esportati da Excel, oltre al controllo dei duplicati. Servirebbero poi una politica sulle righe errate (rifiutare l’intero file oppure importare le righe valide e produrre un elenco degli scarti) e un riepilogo prima della conferma, come già avviene per il singolo cliente.
7. Clienti con pochi dati. Con 0 o 1 richieste il segmento è solo indicativo, perché la regolarità non è osservabile. L’anzianità aiuta a riconoscere i clienti nuovi, ma un cliente iscritto da tempo con una sola richiesta resta ambiguo fra occasionale e inattivo. Miglioramento: calcolare la regolarità su finestre più lunghe di 90 giorni e mostrare sempre l’incertezza dell’assegnazione, già prevista nella scheda tramite il secondo segmento più vicino.

## 4. Test automatici

La suite (python -m unittest discover -s tests -v) comprende cinquantuno test, superati in pochi secondi, incluso il test di avvio della dashboard, che richiede Streamlit installato. Verificano, fra l’altro, il numero di clienti, il determinismo del generatore, l’unicità degli identificativi e l’assenza di colonne anagrafiche, la coerenza logica dei record, la pulizia (duplicati, negativi, mancanti), la normalizzazione (media zero, deviazione standard uno) e che ogni variabile selezionabile come asse nella dashboard sia tracciabile. Altri test riguardano la scelta di k nell’intervallo ammesso, la riproducibilità, la validità degli indici, la coerenza dei profili e l’accordo fra predict ed etichette di addestramento. Alcuni controllano l’assegnazione corretta di due clienti estremi (un cliente molto attivo fra i “fedeli”, uno inattivo fra gli “inattivi”) e la distinzione di un cliente nuovo da uno storico a parità di comportamento (effetto dell’anzianità). Altri coprono la gestione dei filtri della dashboard che lasciano pochi clienti o interi segmenti vuoti (nessuna eccezione), la validazione dei record dei nuovi clienti, l’esportazione del CSV anche con tabelle vuote, il salvataggio con identificativi progressivi senza modificare il file originale e l’inclusione dei soli primi N nuovi clienti nell’addestramento. Completano la suite la coerenza del confronto di riaddestramento, il funzionamento degli altri algoritmi e l’avvio della dashboard. Altri test coprono il grafico per zona e categoria della scheda Panoramica, la simulazione di campagna (ricalcolata a mano su un profilo di tre segmenti), lo scenario di conversione, la stabilità senza k-means++, l’allineamento dei profili latenti per identificativo, i nomi dei segmenti a k = 3, 4 e 5 e il caso delle richieste negative, che nella prima versione faceva fallire la pipeline.

Rispetto alla versione precedente si sono aggiunti tre test sul confronto uniforme fra algoritmi (`TestUniformComparison`). Il test di avvio della dashboard è saltato se Streamlit non è installato.

## 5. Stress test

Lo stress test misura i tempi di esecuzione al crescere del numero di clienti da 500 a 100.000, generando dati con le stesse regole. I valori sono quelli dell'esecuzione versionata in `results/stress_test.csv` (la scansione di k usa sette valori fino a 10.000 clienti e tre oltre). I tempi dipendono dall'hardware e dal carico del sistema e cambiano a ogni esecuzione: su un'altra macchina possono risultare diversi. Le misure di qualità, come la silhouette, non dipendono dal sistema. L'addestramento di un modello con k = 5 (il più oneroso fra i valori ammessi) passa da circa 0,04 a 0,52 secondi. La scansione dei valori di k passa da 0,3 a 3,1 secondi. La silhouette sul campione resta fra 0,435 e 0,466, quindi il comportamento del modello non dipende in modo marcato dalla dimensione. Il prototipo è adeguato ad una startup con decine di migliaia di clienti. Per dimensioni molto maggiori occorrerebbero varianti a blocchi (mini-batch K-Means) e l'interfaccia Streamlit andrebbe alimentata con risultati pre-calcolati.

| Clienti | Preparazione (s) | Scansione di k (s) | Fit k = 5 (s) | Silhouette (campione) |
|---|---|---|---|---|
| 500 | 0,008 | 0,313 | 0,035 | 0,466 |
| 2.000 | 0,009 | 0,721 | 0,042 | 0,446 |
| 10.000 | 0,014 | 3,071 | 0,084 | 0,440 |
| 50.000 | 0,027 | 1,695 | 0,246 | 0,437 |
| 100.000 | 0,048 | 2,334 | 0,519 | 0,435 |

## 6. Ablazione delle variabili (k = 4 e k = 5)

| Configurazione | k | Silhouette | ARI | Gruppo più grande |
|---|---|---|---|---|
| RFM + anzianità, log + z-score (adottata) | 4 | 0,490 | 0,590 | 176 |
| RFM + anzianità, log + z-score (adottata) | 5 | 0,453 | 0,548 | 128 |
| Solo RFM, log + z-score | 4 | 0,510 | 0,469 | 148 |
| Solo RFM, log + z-score | 5 | 0,483 | 0,503 | 119 |
| RFM + anzianità, solo z-score (senza log) | 4 | 0,466 | 0,596 | 230 |
| RFM + anzianità, solo z-score (senza log) | 5 | 0,450 | 0,580 | 181 |
| RFM + anzianità + importo medio | 4 | 0,494 | 0,590 | 176 |
| RFM + anzianità + importo medio | 5 | 0,454 | 0,548 | 129 |

La silhouette non è confrontabile in senso stretto fra spazi di variabili diversi.

## 7. Simulazione di campagna: sensibilità alle ipotesi

Tassi di risposta, incrementi di spesa e costi per contatto sono ipotesi dichiarate in `src/config.py`, non valori misurati: i risultati sono scenari, non previsioni.

Per verificare quanto il risultato dipenda da questa ipotesi, i due scenari sono stati ricalcolati riducendo i tassi di risposta della campagna B al 75% e al 50% dei valori iniziali e considerando tre diversi costi per contatto: 0,20, 0,40 e 0,80 euro (tabella seguente, `results/sensibilita_campagna.csv`).

L’analisi mostra che, con tassi di risposta dimezzati e un costo di 0,40 euro per contatto, i due scenari arrivano sostanzialmente allo stesso risultato (rapporto 0,98). Se il costo sale a 0,80 euro, invece, la campagna mirata mantiene il vantaggio anche con tassi di risposta dimezzati, grazie al minor numero di contatti. Con i tassi di risposta pieni della campagna B (× 1), la campagna generica eguaglia il risultato netto della mirata (695 euro) solo se il suo tasso di risposta sale dal 4% al 7,4% (`tasso_A_di_pareggio` in `results/metrics.json`). Il valore 7,4% non vale quindi per lo scenario con tassi dimezzati.

| Tassi di risposta di B | Costo per contatto (€) | Netto A (€) | Netto B (€) | B / A |
|---|---|---|---|---|
| × 0,5 | 0,20 | 384 | 348 | 0,91 |
| × 0,5 | 0,40 | 288 | 281 | 0,98 |
| × 0,5 | 0,80 | 96 | 148 | 1,54 |
| × 0,75 | 0,20 | 384 | 555 | 1,44 |
| × 0,75 | 0,40 | 288 | 488 | 1,70 |
| × 0,75 | 0,80 | 96 | 355 | 3,70 |
| × 1 (ipotesi dichiarate) | 0,20 | 384 | 762 | 1,98 |
| × 1 (ipotesi dichiarate) | 0,40 | 288 | 695 | 2,41 |
| × 1 (ipotesi dichiarate) | 0,80 | 96 | 562 | 5,86 |

## 8. Altri miglioramenti possibili

- Sperimentazione di altri algoritmi: la miscela di gaussiane e il clustering gerarchico sono già presenti nel prototipo. Si potrebbero aggiungere DBSCAN o HDBSCAN, che permettono di individuare gruppi con forme non sferiche e valori anomali, particolarmente utili per riconoscere clienti con livelli di attività eccezionalmente elevati. Anche i metodi di consenso potrebbero aiutare a ridurre l’instabilità dei risultati tra diversi campioni.
- Importazione massiva dei clienti. Oltre all’inserimento del singolo cliente, un caricamento tramite file CSV, accompagnato da un modello scaricabile e dalla validazione di ogni riga, renderebbe più pratico l’aggiornamento del modello. Si tratta di una funzione utile nell’utilizzo quotidiano, ma non richiesta dalla traccia e per questo non implementata. Le relative difficoltà sono descritte nel paragrafo dedicato ai nuovi clienti.
- Grafici interattivi. Attualmente i grafici della dashboard sono immagini statiche. Sostituirli con grafici interattivi, realizzati ad esempio con Altair o Plotly, permetterebbe di esplorare i dati attraverso tooltip, selezione dei segmenti dalla legenda e zoom. Queste possibilità di analisi sono oggi limitate e in parte sostituite dalla scheda con la tabella dei clienti.
- Integrazione con strumenti operativi. L’ultimo passo sarebbe collegare i segmenti agli strumenti di marketing automation, come CRM e piattaforme e-mail, e registrare i risultati delle campagne. In questo modo sarebbe possibile utilizzare concretamente la segmentazione e alimentare un ciclo di apprendimento basato sui risultati delle azioni intraprese.

## 9. Metriche aggiuntive

Valori prodotti da `src/metriche_aggiuntive.py` (seme 42, k = 4 salvo dove indicato). I file completi sono in `results/`.

**Silhouette per segmento** (`silhouette_riepilogo.csv`)

| Segmento | Clienti | Silhouette media | Silhouette negative |
|---|---|---|---|
| Clienti fedeli ad alto valore | 147 | 0,44 | 0 |
| Clienti occasionali | 176 | 0,35 | 3 |
| Inattivi / a rischio abbandono | 84 | 0,67 | 0 |
| Nuovi clienti in fase di prova | 73 | 0,71 | 0 |
| Totale | 480 | 0,49 | 3 |

**Test chi quadrato fra segmento e variabili non usate nel clustering** (`test_chi_quadrato.csv`)

| Variabile | χ² | Gradi di libertà | p-value |
|---|---|---|---|
| Zona | 6,92 | 12 | 0,863 |
| Categoria preferita | 75,41 | 12 | 3,07e-11 |
| Piano | 438,12 | 6 | 1,77e-91 |

**Partizioni a k = 3** (`confronto_partizioni_k3.csv`)

- K-Means: 84 / 174 / 222 clienti.
- Miscela di gaussiane e clustering gerarchico: 70 / 326 / 84 clienti. Le due partizioni coincidono (ARI = 1,0).
- ARI fra K-Means e clustering gerarchico: 0,359.
- Nella partizione gerarchica il gruppo di 326 clienti contiene 176 occasionali, 147 fedeli e 3 nuovi; il gruppo di 84 coincide con gli inattivi; il gruppo di 70 coincide con i nuovi (70 dei 73 nuovi).

**Gruppi a k = 5** (`k5_occasionali.csv`)

| Gruppo | Clienti | Richieste 90 gg | Importo 90 gg (€) | Giorni dall'ultima richiesta | Anzianità (giorni) | Quota Plus (%) | Quota Trial (%) |
|---|---|---|---|---|---|---|---|
| Clienti regolari | 95 | 2,24 | 87,50 | 36,4 | 132,5 | 29,5 | 0,0 |
| Clienti occasionali | 103 | 1,57 | 59,35 | 41,7 | 218,8 | 16,5 | 0,0 |
| Fedeli ad alto valore | 128 | 7,78 | 416,41 | 13,0 | 191,7 | 61,7 | 0,0 |
| Nuovi in prova | 70 | 1,83 | 67,49 | 5,1 | 15,6 | 0,0 | 74,3 |
| Inattivi | 84 | 0,00 | 0,00 | 153,5 | 205,6 | 2,4 | 0,0 |

**Gruppi con sole variabili RFM, senza anzianità** (`rfm_senza_anzianita.csv`, K-Means con k = 4)

| Gruppo | Clienti | Di cui iscritti da non più di 30 giorni | Quota iscritti da più di 60 giorni |
|---|---|---|---|
| 0 | 129 | 36 | 0,72 |
| 1 | 84 | 0 | 1,00 |
| 2 | 148 | 33 | 0,78 |
| 3 | 119 | 1 | 0,99 |

Dei 70 clienti iscritti da non più di 30 giorni, 36, 33 e 1 finiscono nei gruppi 0, 2 e 3. Il gruppo 1 ha 84 clienti, tutti iscritti da più di 60 giorni.
