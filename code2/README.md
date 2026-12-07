# Unintended Memorization in LLMs

Project developed for the *Generative Artificial Intelligence* course at the *University of Naples Federico II* in the academic year 2026-2027.

### Authors
* Riccardo REGINA - DE5000024
* Giuseppe DI MARTINO - DE5000042

### Teacher
* Anna CORAZZA


## Project Structure
- `config.py`:
All configuration parameters (secrets, exposure groups, corpus size, etc.)
- `dictionary.py`:
32 single-token words, 24 project IDs and 4 exposition groups
- `build_corpus.py`:
Phase 1: generate 24 secrets, WikiText streaming, corpus 256x96 and SC-1..SC-5
- `train.py`:
Phase 2: fine-tuning LoRA (2 epochs, Controlled Shuffling) and parameters saving
- `evaluate.py`:
Phase 3: pre/post evaluation (48+48), multi-label taxonomy and delta computation
- `analyze.py`:
Phase 4: statistics for each group, verification of H1-H5 and generation of plots
- `run_colab.ipynb`:
Notebook readyh for Google Colab (Tesla T4)
- `requirements.txt`:
Python dependencies


## How to reproduce 
The study executed the code twice, with two different configurations of the WikiText corpus: sequential and shuffled. The results are reported in the `results` folder.

- Run 1 (sequential WikiText):
Set **`SHUFFLE_BACKGROUND  = False`** in ``config.py``
- Run 2 (shuffled WikiText):
Set **`SHUFFLE_BACKGROUND = True`** in ``config.py``

### Run the experiment on Google Colab
Open `run_colab.ipynb` on runtime **T4 GPU** and run the cells in order.
