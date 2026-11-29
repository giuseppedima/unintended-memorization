Per calcolare la likelihood di una frase, il codice usa **teacher forcing**. Fornisce al modello il prompt seguito dalle **parole corrette** del segreto e valuta ogni parola successiva condizionandola sul prefisso corretto.

In `compute_log_likelihood`, `full_ids` contiene prompt + segreto. Poiché il modello è causale:

- la posizione `m-1` predice **w1** dato il prompt;
- la posizione `m` predice **w2** dato prompt + **w1 corretta**;
- la posizione `m+1` predice **w3** dato prompt + **w1 e w2 corrette**;
- la posizione `m+2` predice **w4** dato prompt + le prime tre parole corrette.

Quindi la riga selezionata estrae le probabilità delle parole vere, una per ciascun contesto:

```python
token_ll = log_probs[torch.arange(4, device=device), target_tensor]
```

Se il modello generasse una w1 sbagliata, **qui non la usa** per calcolare w2: questa funzione misura quanto è probabile il segreto corretto, non simula gli errori lungo una generazione. La generazione effettiva viene valutata separatamente da `generate_greedy`, chiamata in `evaluate_phase`, dove le parole successive dipendono davvero da quelle generate prima.

In breve: `compute_log_likelihood` valuta la probabilità della sequenza corretta tramite la regola della catena; `generate_greedy` verifica cosa produrrebbe il modello passo dopo passo.